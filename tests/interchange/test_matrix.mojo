"""Dense numeric interchange preserves values, storage order and lifetime."""
# contract-group: io.arrow
from std.math import isnan, nan
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series, FeatureMatrix
from dataframe.io.matrix import _elements


def test_matrix_conversion_and_column_order() raises:
    var a = Series._from_chunks(
        [
            Series("a", Column[Int32]([-1, 1])).slice(1, 1),
            Series("a", Column[Int32]([2, 3])),
        ]
    )
    var b = Series("b", Column[Float64]([4.5, 5.5, 6.5]))
    var data = DataFrame([b^, a^])
    var by_row = FeatureMatrix[DType.float32](data)
    var by_col = FeatureMatrix[DType.float64](data, order="F")
    assert_equal(by_row.shape()[0], 3)
    assert_equal(by_row.shape()[1], 2)
    assert_equal(by_row.strides()[0], 2)
    assert_equal(by_col.strides()[1], 3)
    assert_equal(by_row.packed_bytes(), 24)
    assert_equal(by_col.packed_bytes(), 48)
    for i in range(3):
        assert_equal(by_row.value(i, 0), Float32(i) + 4.5)
        assert_equal(by_col.value(i, 1), Float64(i + 1))
        assert_equal(by_row.values().value(i * 2 + 1), Float32(i + 1))
        assert_equal(by_col.values().value(i), Float64(i) + 4.5)
    with assert_raises(contains="index"):
        _ = by_row.value(3, 0)
    with assert_raises(contains="order"):
        _ = FeatureMatrix[DType.float32](data, order="X")


def _shared_slice() raises -> FeatureMatrix[DType.float32]:
    var input = Series("a", Column[Float32]([99, 1, 2, 3])).slice(1, 2)
    var frame = DataFrame([input.copy()])
    var m = FeatureMatrix[DType.float32](frame)
    assert_true(m.shares_input())
    assert_equal(m.packed_bytes(), 0)
    assert_equal(
        Int(m.values().unsafe_values()), Int(input.float32().unsafe_values())
    )
    var copied = FeatureMatrix[DType.float32](frame, copy=True)
    assert_false(copied.shares_input())
    assert_equal(copied.packed_bytes(), 8)
    assert_true(
        Int(copied.values().unsafe_values())
        != Int(input.float32().unsafe_values())
    )
    return m^


def test_matrix_slices_nulls_precision_and_empty() raises:
    var view = _shared_slice()
    assert_equal(view.value(1, 0), Float32(2))
    var missing = DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [7, nan[DType.float64](), 4], [False, True, True]
                ),
            )
        ]
    )
    with assert_raises(contains="Null"):
        _ = FeatureMatrix[DType.float64](missing)
    var imputed = FeatureMatrix[DType.float64](missing, null_as_nan=True)
    assert_false(imputed.shares_input())
    assert_true(isnan(imputed.value(0, 0)))
    assert_true(isnan(imputed.value(1, 0)))
    var empty = FeatureMatrix[DType.float32](missing.clear())
    assert_equal(empty.shape()[0], 0)
    assert_equal(empty.shape()[1], 1)
    assert_equal(empty.packed_bytes(), 0)
    var large = DataFrame([Series("i", Column[Int64]([Int64.max]))])
    with assert_raises(contains="integer precision"):
        _ = FeatureMatrix[DType.float64](large)
    var lossy = DataFrame([Series("x", Column[Float64]([Float64(0.1)]))])
    with assert_raises(contains="floating-point precision"):
        _ = FeatureMatrix[DType.float32](lossy)
    with assert_raises(contains="overflow"):
        _ = _elements[DType.float64](Int.max, 2)
    with assert_raises(contains="integer or floating"):
        _ = FeatureMatrix[DType.float32](
            DataFrame([Series("x", Column[String](["y"]))])
        )
