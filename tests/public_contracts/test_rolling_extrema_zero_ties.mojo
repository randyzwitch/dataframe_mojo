"""Rolling extrema preserve source-order zero ties and propagate NaNs."""
# contract-group: expr.order_windows
from std.memory import bitcast
from std.testing import assert_equal, assert_true
from std.utils.numerics import nan

from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.aggregation.function import ReducerSpec
from dataframe.expr import MAX, MIN
from dataframe.window_segment_tree import window_segment_tree


def test_rolling_extrema_merge_original_leaf_positions() raises:
    var n = 40
    # Both frames contain the tree node [16, 32) and ragged leaf ranges.
    # Only the second frame contains the NaN at row 36.
    var begins = List[Int](length=n, fill=0)
    var ends = List[Int](length=n, fill=0)
    begins[0] = 5
    begins[1] = 5
    ends[0] = 35
    ends[1] = 37
    for earlier in [5, 17]:
        var later = 17 if earlier == 5 else 33
        for negative in [False, True]:
            var first = Float64(-0.0 if negative else 0.0)
            var second = Float64(0.0 if negative else -0.0)
            var values = List[Float64](length=n, fill=0)
            var valid = List[Bool](length=n, fill=False)
            values[earlier] = first
            values[later] = second
            values[36] = nan[DType.float64]()
            valid[earlier] = True
            valid[later] = True
            valid[36] = True
            var input = Series("x", Column[Float64](values^, valid))
            var expected = bitcast[DType.uint64](first)
            for op in [MIN, MAX]:
                var spec = ReducerSpec(
                    op, DataType.FLOAT64, 0, 0, 0, "", DataType.FLOAT64, None
                )
                var result = window_segment_tree(
                    spec, input, begins, ends, [0, n], 1
                )
                assert_equal(
                    bitcast[DType.uint64](result.values.get(0).float64()),
                    expected,
                )
                assert_equal(result.counts[0], Int64(2))
                assert_equal(result.counts[1], Int64(3))
                assert_true(not result.nan[0])
                assert_true(result.nan[1])
            var rolling = DataFrame([input^]).select_exprs(
                [
                    col("x").rolling_min(30, min_samples=1).alias("lo"),
                    col("x").rolling_max(30, min_samples=1).alias("hi"),
                ]
            )
            for name in ["lo", "hi"]:
                assert_equal(
                    bitcast[DType.uint64](rolling.item(34, name).float64()),
                    expected,
                )
                var value = rolling.item(36, name).float64()
                assert_true(value != value)
