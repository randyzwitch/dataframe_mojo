"""Check examples/dlpack.mojo with a NumPy 2.x DLPack consumer."""

import ctypes as c
import gc
import sys

import numpy as np


class Header(c.Structure):
    _fields_ = [
        ("major", c.c_uint32),
        ("minor", c.c_uint32),
        ("manager_ctx", c.c_void_p),
        ("deleter", c.c_void_p),
        ("flags", c.c_uint64),
        ("data", c.c_void_p),
        ("device_type", c.c_int32),
        ("device_id", c.c_int32),
        ("ndim", c.c_int32),
        ("code", c.c_uint8),
        ("bits", c.c_uint8),
        ("lanes", c.c_uint16),
        ("shape", c.POINTER(c.c_int64)),
        ("strides", c.POINTER(c.c_int64)),
        ("byte_offset", c.c_uint64),
    ]


lib = c.CDLL(sys.argv[1])
lib.example_tensor.argtypes = [c.c_ssize_t, c.POINTER(c.c_void_p)]
lib.example_tensor.restype = c.c_void_p
capsule = c.pythonapi.PyCapsule_New
capsule.argtypes = [c.c_void_p, c.c_char_p, c.c_void_p]
capsule.restype = c.py_object
delete = c.CFUNCTYPE(None, c.c_void_p)
name = b"dltensor_versioned"


valid = c.pythonapi.PyCapsule_IsValid
valid.argtypes = [c.c_void_p, c.c_char_p]
valid.restype = c.c_int
get_pointer = c.pythonapi.PyCapsule_GetPointer
get_pointer.argtypes = [c.c_void_p, c.c_char_p]
get_pointer.restype = c.c_void_p


@delete
def release_unused(obj):
    # NumPy renames consumed capsules. An unclaimed tensor is still ours.
    if valid(obj, name):
        address = get_pointer(obj, name)
        delete(Header.from_address(address).deleter)(address)


# Retain the original deleter per export, independently of the producer.
outstanding = {}


@delete
def counted(handle):
    releases, original = outstanding.pop(handle)
    releases.append(handle)
    Header.from_address(handle).deleter = original
    delete(original)(handle)


class Tensor:
    def __init__(self, mode):
        self.mode = mode
        self.source = c.c_void_p()
        self.releases = []

    def __dlpack_device__(self):
        return (1, 0)

    def __dlpack__(self, *, max_version=None, **kwargs):
        assert max_version and max_version >= (1, 0)
        address = lib.example_tensor(self.mode, c.byref(self.source))
        assert address
        header = Header.from_address(address)
        assert (header.major, header.minor, header.flags) == (1, 0, 1)
        assert (header.device_type, header.device_id, header.ndim) == (1, 0, 2)
        assert (header.code, header.bits, header.lanes) == (2, 64 if self.mode == 2 else 32, 1)
        assert header.byte_offset == 0
        if self.mode == 7:
            assert header.data is None
            assert header.shape[:2] == [0, 2]
            assert header.strides[:2] == [2, 1]
        assert address not in outstanding and header.deleter
        outstanding[address] = self.releases, header.deleter
        header.deleter = c.cast(counted, c.c_void_p)
        return capsule(address, name, release_unused)


class UnsupportedType(Tensor):
    def __dlpack__(self, **kwargs):
        # Inject an unknown dtype in this test capsule to force consumer rejection.
        result = super().__dlpack__(**kwargs)
        Header.from_address(get_pointer(id(result), name)).code = 255
        # Keep the unclaimed capsule alive until NumPy's exception has
        # cleared. A ctypes destructor cannot safely re-enter Python while
        # the C API has a pending exception.
        self.pending = result
        return result


def check(mode):
    producer = Tensor(mode)
    data = np.from_dlpack(producer, copy=False)
    assert producer.source.value
    assert not data.flags.writeable
    assert data.dtype == (np.float64 if mode == 2 else np.float32)
    if mode in (0, 8):
        assert (data.ctypes.data == producer.source.value) == (mode == 0)
        assert data.strides == (4, 4)
        np.testing.assert_array_equal(data, [[1], [2]])
    else:
        assert data.ctypes.data != producer.source.value
        assert data.strides == ((8, 16) if mode == 2 else (8, 4))
        np.testing.assert_array_equal(data, [[1, 3], [2, 4]])
    view = data[:, 0]
    del data
    gc.collect()
    assert not producer.releases
    np.testing.assert_array_equal(view, [1, 2])
    del view
    gc.collect()
    assert len(producer.releases) == 1


def check_lifetimes():
    producer = Tensor(6)
    releases = producer.releases
    first = np.from_dlpack(producer, copy=False)[:, 0]
    assert first.ctypes.data != producer.source.value
    second = np.from_dlpack(producer, copy=False)
    assert second.ctypes.data != producer.source.value
    assert second.strides == (4, 4) and not second.flags.writeable
    del producer
    gc.collect()
    assert not releases
    np.testing.assert_array_equal(first, [np.nan, np.nan, 4])
    del first
    gc.collect()
    assert len(releases) == 1
    np.testing.assert_array_equal(second, [[np.nan], [np.nan], [4]])
    del second
    gc.collect()
    assert len(set(releases)) == 2


def check_empty_and_rejection():
    producer = Tensor(7)
    empty = np.from_dlpack(producer, copy=False)
    assert empty.shape == (0, 2) and empty.dtype == np.float32
    del empty
    gc.collect()
    assert len(producer.releases) == 1
    rejected = UnsupportedType(0)
    with np.testing.assert_raises(BufferError):
        np.from_dlpack(rejected, copy=False)
    assert not rejected.releases
    del rejected.pending
    gc.collect()
    assert len(rejected.releases) == 1


if __name__ == "__main__":
    for mode in (0, 1, 2, 8):
        check(mode)
    check_lifetimes()
    check_empty_and_rejection()
    declined = Tensor(0)
    unclaimed = declined.__dlpack__(max_version=(1, 0))
    del unclaimed
    gc.collect()
    assert len(declined.releases) == 1
    assert not outstanding
    for mode in (3, 4, 5):
        assert not lib.example_tensor(mode, None)
    print("NumPy", np.__version__, "verified DLPack values, sharing, strides and release")
