"""The versioned C descriptor retains its own data, shape and strides."""
# contract-group: io.arrow
from std.memory import Pointer
from std.testing import assert_equal, assert_raises
from dataframe import Column, DataFrame, Series, FeatureMatrix, export_dlpack
from dataframe.io.dlpack import _Managed, _Delete
from dataframe.io.arrow import _at


def _empty_tensor() raises -> Int:
    var frame = DataFrame([Series("x", Column[Float64](List[Float64]()))])
    var matrix = FeatureMatrix[DType.float64](frame)
    with assert_raises(contains="CPU"):
        _ = export_dlpack(matrix, device="metal")
    return export_dlpack(matrix)


def test_dlpack_empty_cpu_tensor_and_device_contract() raises:
    var tensor = _at[_Managed](_empty_tensor())
    assert_equal(tensor[].major, UInt32(1))
    assert_equal(tensor[].flags, UInt64(1))
    assert_equal(tensor[].data, 0)
    assert_equal(tensor[].device_type, Int32(1))
    assert_equal(tensor[].ndim, Int32(2))
    assert_equal(tensor[].bits, UInt8(64))
    assert_equal(_at[Int64](tensor[].shape)[], Int64(0))
    assert_equal(_at[Int64](tensor[].shape)[unsafe_offset=1], Int64(1))
    assert_equal(_at[Int64](tensor[].strides)[], Int64(1))
    var release = tensor[].deleter
    Pointer(to=release).unsafe_bitcast[_Delete]()[](tensor)
