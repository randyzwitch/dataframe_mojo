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


class Tensor:
    def __init__(self, mode):
        self.mode = mode
        self.source = c.c_void_p()
        self.releases = 0

    def __dlpack_device__(self):
        return (1, 0)

    def __dlpack__(self, *, max_version=None, **kwargs):
        assert max_version and max_version >= (1, 0)
        address = lib.example_tensor(self.mode, c.byref(self.source))
        assert address
        header = Header.from_address(address)
        assert (header.major, header.minor, header.flags) == (1, 0, 1)
        original = delete(header.deleter)

        @delete
        def counted(handle):
            self.releases += 1
            original(handle)

        # Keep the observer alive until after the array and all views die.
        self.observer = counted
        header.deleter = c.cast(counted, c.c_void_p)
        return capsule(address, name, release_unused)


def check(mode):
    producer = Tensor(mode)
    data = np.from_dlpack(producer, copy=False)
    assert producer.source.value
    assert not data.flags.writeable
    assert data.dtype == (np.float64 if mode == 2 else np.float32)
    if mode == 0:
        assert data.ctypes.data == producer.source.value
        assert data.strides == (4, 4)
        np.testing.assert_array_equal(data, [[1], [2]])
    else:
        assert data.ctypes.data != producer.source.value
        assert data.strides == ((8, 16) if mode == 2 else (8, 4))
        np.testing.assert_array_equal(data, [[1, 3], [2, 4]])
    view = data[:, 0]
    del data
    gc.collect()
    assert producer.releases == 0
    np.testing.assert_array_equal(view, [1, 2])
    del view
    gc.collect()
    assert producer.releases == 1


if __name__ == "__main__":
    for mode in range(3):
        check(mode)
    declined = Tensor(0)
    unclaimed = declined.__dlpack__(max_version=(1, 0))
    del unclaimed
    gc.collect()
    assert declined.releases == 1
    for mode in (3, 4):
        assert not lib.example_tensor(mode, None)
    print("NumPy", np.__version__, "verified DLPack values, sharing, strides and release")
