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
SELECT region, SUM(amount) AS total, COUNT(amount) AS purchases
FROM sales
GROUP BY region
ORDER BY region NULLS LAST
"""

EXPECTED = {
    "region": ["east", "west", None],
    "total": [5, 7, None],
    "purchases": [2, 1, 0],
}


def make_batch():
    batch = pa.record_batch([
        pa.array(["padding", "east", "west", "east", "west", None, "padding"],
                 type=pa.large_string()),
        pa.array([100, 2, None, 3, 7, None, 100], type=pa.int64()),
    ], names=["region", "amount"])
    return batch.slice(1, 5)


def example(bridge, *, copy):
    # The producer's Python RecordBatch is temporary. Compatible borrowed
    # buffers remain valid through the transferred Arrow release callback.
    batch = make_batch()
    producer = weakref.ref(batch)
    with Frame(bridge, batch, copy=copy) as frame:
        del batch
        gc.collect()
        assert producer() is None
        result = frame.query(QUERY)
    # The exported Arrow result must remain valid after destroying the Mojo frame.
    assert result.to_pydict() == EXPECTED
    return result


if __name__ == "__main__":
    bridge = load_bridge(sys.argv[1])
    for copy in (True, False):
        print(f"copy={copy}: {example(bridge, copy=copy).to_pydict()}")
