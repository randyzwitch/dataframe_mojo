"""Direct Metal fixed rolling extrema contract tests."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.rolling_extrema_plan import plan_rolling_extrema
from dataframe_metal.rolling_extrema_reduce import execute_rolling_extrema


# requires: metal
def test_metal_rolling_extrema_explicit_min_samples_center_and_slice() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [9, 3, 0, 8, 2, 7, 1, 0, 5],
                    [True, True, False, True, True, True, True, False, True],
                ),
            )
        ]
    )
    for sliced in [False, True]:
        var source = frame.copy() if not sliced else frame.slice(1, 7)
        for center in [False, True]:
            for maximum in [False, True]:
                var expression = (
                    col("x")
                    .rolling_max(4, 2, center=center) if maximum else col("x")
                    .rolling_min(4, 2, center=center)
                )
                var query = source.lazy().select(expression.alias("out"))
                assert_true(Bool(plan_rolling_extrema(query)))
                var expected = query.collect(engine="cpu")
                for mapped in [False, True]:
                    var actual = execute_rolling_extrema(query, mapped)
                    assert_true(actual[0].equals(expected))


# requires: metal
def test_metal_rolling_extrema_declines_weights_and_oversize_windows() raises:
    var frame = DataFrame([Series("x", Column[Int64]([1, 2, 3]))])
    assert_false(
        Bool(
            plan_rolling_extrema(frame.lazy().select(col("x").rolling_min(129)))
        )
    )
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(
                    col("x").rolling_max(3, weights=[1.0, 1.0, 1.0])
                )
            )
        )
    )


# requires: metal
def test_metal_rolling_extrema_int64_trailing_and_empty_windows() raises:
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int64](
                    [9, 2, 6, 1, 0], [False, True, True, True, False]
                ),
            )
        ]
    )
    var q = frame.lazy().select(col("x").rolling_max(2, 0).alias("r"))
    var expected = DataFrame(
        [
            Series(
                "r",
                Column[Int64]([0, 2, 6, 6, 1], [False, True, True, True, True]),
            )
        ]
    )
    assert_true(execute_rolling_extrema(q)[0].equals(expected))
    var centered = frame.lazy().select(
        col("x").rolling_min(2, center=True).alias("r")
    )
    var want = DataFrame(
        [
            Series(
                "r",
                Column[Int64](
                    [0, 0, 2, 1, 0], [False, False, True, True, False]
                ),
            )
        ]
    )
    assert_true(execute_rolling_extrema(centered, False)[0].equals(want))
