"""Direct Metal rolling reductions over sorted date keys."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.rolling_by_plan import plan_rolling_by
from dataframe_metal.rolling_by import execute_rolling_by


# requires: metal
def test_metal_rolling_by_int32_duplicates_closed_edges_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([-2, -1, -1, 0, 0, 3])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int32](
                    [1, 2, 3, 4, 5, 6], [True, False, True, True, True, True]
                ),
            ),
        ]
    )
    for closed in ["right", "left", "both", "none"]:
        for minimum in [0, 2]:
            var sum_query = frame.lazy().select(
                col("x").rolling_sum_by("t", "1d", closed, minimum).alias("sum")
            )
            var mean_query = frame.lazy().select(
                col("x")
                .rolling_mean_by("t", "1d", closed, minimum)
                .alias("mean")
            )
            assert_true(Bool(plan_rolling_by(sum_query)))
            assert_true(Bool(plan_rolling_by(mean_query)))
            var sums = execute_rolling_by(sum_query)[0].copy()
            var means = execute_rolling_by(mean_query)[0].copy()
            assert_true(sums.equals(sum_query.collect(engine="cpu")))
            assert_true(means.equals(mean_query.collect(engine="cpu")))
            assert_true(sum_query.collect(accelerator=runtime).equals(sums))
            assert_true(mean_query.collect(accelerator=runtime).equals(means))


# requires: metal
def test_metal_rolling_by_declines_unsorted_and_calendar_month_windows() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 2, 1])).with_dtype(DataType.DATE),
            Series("x", Column[Int32]([1, 2, 3])),
        ]
    )
    var unsorted = frame.lazy().select(
        col("x").rolling_sum_by("t", "1d").alias("sum")
    )
    assert_false(Bool(plan_rolling_by(unsorted)))
    assert_true(
        unsorted.collect(accelerator=runtime).equals(
            unsorted.collect(engine="cpu")
        )
    )
    var sorted = DataFrame(
        [
            Series("t", Column[Int64]([0, 1, 2])).with_dtype(DataType.DATE),
            Series("x", Column[Int32]([1, 2, 3])),
        ]
    )
    var calendar = sorted.lazy().select(
        col("x").rolling_sum_by("t", "1mo").alias("sum")
    )
    assert_false(Bool(plan_rolling_by(calendar)))
    assert_true(
        calendar.collect(accelerator=runtime).equals(
            calendar.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_rolling_by_naive_datetime_and_key_limits() raises:
    from tests.support.metal_outcomes import require_metal
    from std.testing import assert_raises

    _ = require_metal()
    var time = Series("t", Column[Int64]([-1, 0, 999, 1000])).with_dtype(
        DataType.datetime("ms")
    )
    var values = Series("x", Column[Int32]([1, 2, 4, 8]))
    var frame = DataFrame([time.copy(), values.copy()])
    var expr = col("x").rolling_sum_by(col("t"), "1s").alias("sum")
    var query = frame.lazy().select(expr)
    var answer = execute_rolling_by(query, False)
    assert_true(
        answer[0]
        .column("sum")
        .equals(Series("sum", Column[Int64]([1, 3, 6, 12])))
    )
    query._plan._device_memory_limit = 8
    with assert_raises(contains="budget"):
        _ = execute_rolling_by(query, False)
    var zoned = DataFrame(
        [time.with_dtype(DataType.datetime("ms", "UTC")), values.copy()]
    )
    assert_false(Bool(plan_rolling_by(zoned.lazy().select(expr))))
    var missing = DataFrame(
        [
            Series(
                "t", Column[Int64]([0, 1, 2, 3], [True, True, False, True])
            ).with_dtype(DataType.datetime("ms")),
            values.copy(),
        ]
    )
    assert_false(Bool(plan_rolling_by(missing.lazy().select(expr))))


# requires: metal
def test_metal_rolling_by_int32_min_max_duplicate_edges_and_empty_windows() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([-2, -1, -1, 0, 0, 3])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int32](
                    [5, 8, 3, 7, 2, 9], [True, False, True, True, True, True]
                ),
            ),
        ]
    )
    for closed in ["right", "left", "both", "none"]:
        for minimum in [0, 1, 2]:
            var min_query = frame.lazy().select(
                col("x").rolling_min_by("t", "1d", closed, minimum).alias("min")
            )
            var max_query = frame.lazy().select(
                col("x").rolling_max_by("t", "1d", closed, minimum).alias("max")
            )
            assert_true(Bool(plan_rolling_by(min_query)))
            assert_true(Bool(plan_rolling_by(max_query)))
            var minimums = execute_rolling_by(min_query)[0].copy()
            var maximums = execute_rolling_by(max_query)[0].copy()
            assert_true(minimums.column("min").dtype() == DataType.INT32)
            assert_true(maximums.column("max").dtype() == DataType.INT32)
            assert_true(minimums.equals(min_query.collect(engine="cpu")))
            assert_true(maximums.equals(max_query.collect(engine="cpu")))
            assert_true(min_query.collect(accelerator=runtime).equals(minimums))
            assert_true(max_query.collect(accelerator=runtime).equals(maximums))
    var null_frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 1])).with_dtype(DataType.DATE),
            Series("x", Column[Int32]([0, 0], [False, False])),
        ]
    )
    for expression in [
        col("x").rolling_min_by("t", "1d", "left", 0).alias("min"),
        col("x").rolling_max_by("t", "1d", "left", 0).alias("max"),
    ]:
        var query = null_frame.lazy().select(expression)
        assert_true(Bool(plan_rolling_by(query)))
        var actual = execute_rolling_by(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual._columns[0].null_count() == 2)
