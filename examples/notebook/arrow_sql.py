"""Python helpers for the Arrow C Data Interface SQL example."""
import ctypes as C
import gc
import weakref
from pathlib import Path
import sys

import pyarrow as pa


class ArrowArray(C.Structure):
    _fields_ = (
        [(name, C.c_int64) for name in
         ("length", "null_count", "offset", "n_buffers", "n_children")]
        + [(name, C.c_void_p) for name in
           ("buffers", "children", "dictionary", "release", "private_data")]
    )


class ArrowSchema(C.Structure):
    _fields_ = (
        [(name, C.c_void_p) for name in ("format", "name", "metadata")]
        + [(name, C.c_int64) for name in ("flags", "n_children")]
        + [(name, C.c_void_p) for name in
           ("children", "dictionary", "release", "private_data")]
    )


def load_bridge(path):
    lib = C.CDLL(str(Path(path).resolve()))
    lib.import_batch.argtypes = [C.c_void_p, C.c_void_p, C.c_ssize_t]
    lib.import_batch.restype = C.c_void_p
    lib.query_batch.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p, C.c_void_p]
    lib.query_batch.restype = C.c_ssize_t
    lib.release_batch.argtypes = [C.c_void_p]
    lib.release_batch.restype = None
    return lib


def release_if_owned(value):
    if value.release:
        callback = C.CFUNCTYPE(None, C.c_void_p)(value.release)
        callback(C.addressof(value))


class Frame:
    def __init__(self, bridge, batch, *, copy=True):
        self.bridge = bridge
        self.handle = None
        array, schema = ArrowArray(), ArrowSchema()
        try:
            batch._export_to_c(C.addressof(array), C.addressof(schema))
            self.handle = bridge.import_batch(
                C.addressof(array), C.addressof(schema), int(copy))
            if not self.handle:
                raise RuntimeError("Mojo Arrow import failed")
            assert not array.release and not schema.release
        finally:
            release_if_owned(array)
            release_if_owned(schema)

    def query(self, sql):
        if not self.handle:
            raise RuntimeError("Frame is closed")
        array, schema = ArrowArray(), ArrowSchema()
        try:
            status = self.bridge.query_batch(
                self.handle, sql.encode("utf-8"),
                C.addressof(array), C.addressof(schema))
            if status:
                raise RuntimeError("Mojo SQL query failed")
            return pa.RecordBatch._import_from_c(
                C.addressof(array), C.addressof(schema))
        finally:
            release_if_owned(array)
            release_if_owned(schema)

    def close(self):
        if self.handle:
            self.bridge.release_batch(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


QUERY = """
SELECT region, SUM(amount) AS total, COUNT(amount) AS purchases,
       AVG(price) AS mean_price
FROM sales
GROUP BY region
ORDER BY region NULLS LAST
"""

EXPECTED = {
    "region": ["east", "west", None],
    "total": [5, 7, None],
    "purchases": [2, 1, 0],
    "mean_price": [1.5, 3.0, 0.25],
}

# to_pydict() compares values only. The schema check pins the Arrow types
# the result arrives with.
EXPECTED_SCHEMA = pa.schema([
    ("region", pa.large_string()),
    ("total", pa.int64()),
    ("purchases", pa.int64()),
    ("mean_price", pa.float64()),
])


def make_batch():
    # Strings, integers and floats, each with a null. The first and last
    # rows are padding: the slice leaves them in the buffers but outside
    # the batch, so every column starts at offset 1.
    batch = pa.record_batch([
        pa.array(["padding", "east", "west", "east", "west", None, "padding"],
                 type=pa.large_string()),
        pa.array([100, 2, None, 3, 7, None, 100], type=pa.int64()),
        pa.array([100.0, 1.5, 2.0, None, 4.0, 0.25, 100.0], type=pa.float64()),
    ], names=["region", "amount", "price"])
    return batch.slice(1, 5)


def example(bridge, *, copy):
    # PyArrow counts the bytes its own buffers hold. The count shows who
    # keeps the producer's buffers alive after the Python batch is gone.
    baseline = pa.total_allocated_bytes()
    batch = make_batch()
    producer = weakref.ref(batch)
    with Frame(bridge, batch, copy=copy) as frame:
        del batch
        gc.collect()
        assert producer() is None
        held = pa.total_allocated_bytes() - baseline
        if copy:
            # Mojo copied the values and released the producer's buffers
            # during the import.
            assert held == 0
        else:
            # Mojo reads the producer's buffers in place. Its frame holds
            # the Arrow release callback, which keeps them allocated.
            assert held > 0
        result = frame.query(QUERY)
    # Closing the frame released the last borrowed buffer.
    assert pa.total_allocated_bytes() == baseline
    # The result owns its own buffers. It stays valid after the producer
    # and the Mojo frame are both gone.
    assert result.schema.equals(EXPECTED_SCHEMA)
    assert result.to_pydict() == EXPECTED
    return result


if __name__ == "__main__":
    bridge = load_bridge(sys.argv[1])
    for copy in (True, False):
        print(f"copy={copy}: {example(bridge, copy=copy).to_pydict()}")
