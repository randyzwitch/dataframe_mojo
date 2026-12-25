"""Direct Metal fixed Float32 array metric parity."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe import array_inner_product, array_distance, array_cosine_similarity
from dataframe_metal.array_metrics_plan import plan_array_metrics
from dataframe_metal.array_metrics import execute_array_metrics


def _fixed(name: String, values: List[Float32], valid: List[Bool]) raises -> Series:
    var offsets = List[Int64]()
    var bits = List[UInt8](length=(len(valid) + 7) // 8, fill=0)
    for row in range(len(valid) + 1):
        offsets.append(Int64(row * 3))
    for row in range(len(valid)):
        if valid[row]:
            bits[row // 8] |= UInt8(1) << UInt8(row % 8)
    var child = Series("item", Column[Float32](values^))
    return Series(name.copy(), ListColumn(offsets^, child^, bits^)).cast(
        DataType.array(DataType.FLOAT32, 3)
    )


# requires: metal
def test_metal_array_metrics_fixed_float32_null_rows_and_slice() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var valid: List[Bool] = [True, True, False, True, True]
    var frame = DataFrame(
        [
            _fixed("a", [1, 2, 3, 1, 0, 0, 5, 6, 7, -1, 0, 1, 3, 4, 5], valid.copy()),
            _fixed("b", [4, 5, 6, 1, 2, 3, 9, 8, 7, 1, 0, -1, 3, 4, 5], valid.copy()),
        ]
    )
    for sliced in [False, True]:
        var source = frame.copy() if not sliced else frame.slice(1, 4)
        for kind in [0, 1, 2]:
            var expression = (
                array_inner_product(col("a"), col("b")) if kind == 0 else
                array_distance(col("a"), col("b")) if kind == 1 else
                array_cosine_similarity(col("a"), col("b"))
            ).alias("m")
            var query = source.lazy().select(expression)
            assert_true(Bool(plan_array_metrics(query)))
            var expected = query.collect(engine="cpu")
            var actual, _ = execute_array_metrics(query, False)
            assert_true(actual.equals(expected))


# requires: metal
def test_metal_array_metrics_declines_float64_and_nullable_children() raises:
    var values = List[Float32]([1, 2, 3, 4, 5, 6])
    var offsets: List[Int64] = [0, 3, 6]
    var child = Series("item", Column[Float32](values, [True, False, True, True, True, True]))
    var nullable = Series("a", ListColumn(offsets.copy(), child.copy())).cast(
        DataType.array(DataType.FLOAT32, 3)
    )
    var other = Series("b", ListColumn(offsets^, child^)).cast(
        DataType.array(DataType.FLOAT32, 3)
    )
    var q = DataFrame([nullable, other]).lazy().select(
        array_inner_product(col("a"), col("b"))
    )
    assert_false(Bool(plan_array_metrics(q)))
    var wide = DataFrame(
        [
            Series("a", Column[Float64]([1, 2, 3])).cast(DataType.array(DataType.FLOAT64, 3)),
            Series("b", Column[Float64]([1, 2, 3])).cast(DataType.array(DataType.FLOAT64, 3)),
        ]
    )
    assert_false(
        Bool(plan_array_metrics(wide.lazy().select(array_distance(col("a"), col("b")))))
    )
