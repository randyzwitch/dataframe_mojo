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


# requires: metal
def test_metal_rolling_order_nullable_ties_and_median() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [88, 3, 0, 1, 1, 5, -1, 7],
                    [True, True, False, True, True, True, True, True],
                ),
            )
        ]
    ).slice(1, 6)
    var q = frame.lazy().select(col("x").rolling_median(4, 1).alias("m"))
    var want = DataFrame([Series("m", Column[Float64]([3, 3, 2, 1, 1, 1]))])
    assert_true(execute_rolling_extrema(q)[0].equals(want))
    var r = frame.lazy().select(
        col("x").rolling_rank(4, "average", min_samples=1).alias("r")
    )
    var expected = DataFrame(
        [
            Series(
                "r",
                Column[Float64](
                    [1, 0, 1, 1.5, 3, 1], [True, False, True, True, True, True]
                ),
            )
        ]
    )
    assert_true(execute_rolling_extrema(r, False)[0].equals(expected))
    var dense = frame.lazy().select(
        col("x").rolling_rank(4, "dense", min_samples=1).alias("d")
    )
    var ranks = DataFrame(
        [
            Series(
                "d",
                Column[UInt32](
                    [1, 0, 1, 1, 2, 1], [True, False, True, True, True, True]
                ),
            )
        ]
    )
    assert_true(execute_rolling_extrema(dense)[0].equals(ranks))
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(col("x").rolling_median(17))
            )
        )
    )
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(col("x").rolling_rank(2, "random"))
            )
        )
    )
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(
                    col("x").rolling_median(2, weights=[1.0, 2.0])
                )
            )
        )
    )


# requires: metal
def test_metal_rolling_order_matches_cpu_interpolation_and_ranks() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Int32]()
    var valid = List[Bool]()
    for i in range(302):
        values.append(Int32((i * 13) % 11 - 6))
        valid.append(i % 7 != 1 and (i < 31 or i > 56))
    values[21] = Int32.min
    values[23] = Int32.max
    var source = DataFrame([Series("x", Column[Int32](values^, valid))]).slice(
        3, 293
    )
    for center in [False, True]:
        for interpolation in [
            "nearest",
            "lower",
            "higher",
            "midpoint",
            "linear",
            "equiprobable",
        ]:
            for q in [0.0, 0.35, 1.0]:
                var query = source.lazy().select(
                    col("x")
                    .rolling_quantile(q, interpolation, 16, 2, center=center)
                    .alias("value")
                )
                assert_true(
                    execute_rolling_extrema(query, center)[0].equals(
                        query.collect(engine="cpu")
                    )
                )
        for method in ["min", "max", "average", "dense"]:
            var query = source.lazy().select(
                col("x").rolling_rank(7, method, min_samples=0, center=center)
            )
            assert_true(
                execute_rolling_extrema(query, center)[0].equals(
                    query.collect(engine="cpu")
                )
            )
    var empty = source.slice(0, 0)
    for expression in [
        col("x").rolling_rank(2, "max"),
        col("x").rolling_median(3),
    ]:
        var query = empty.lazy().select(expression.alias("empty"))
        assert_true(
            execute_rolling_extrema(query)[0].equals(
                query.collect(engine="cpu")
            )
        )
