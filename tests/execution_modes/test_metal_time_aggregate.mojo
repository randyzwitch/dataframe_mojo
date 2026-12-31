"""Ungrouped temporal aggregations route as one frame operation."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series, DataType, col, Expr
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.time_aggregate import (
    plan_time_aggregate,
    execute_time_aggregate,
)


def _clock_frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("t", Column[Int64]([0, 1, 1, 2, 6, 10])).with_dtype(
                DataType.datetime("ms")
            ),
            Series(
                "v",
                Column[Int32](
                    [1, 3, 4, 8, 0, 2], [True, True, True, True, False, True]
                ),
            ),
        ]
    )


# requires: metal
def test_metal_time_aggregate_closed_bounds_ties_and_placement() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = _clock_frame()
    var v = col("v")
    var aggregates: List[Expr] = [
        v.sum().alias("sum"),
        v.min().alias("low"),
        v.max().alias("high"),
        v.mean().alias("avg"),
        v.sum(min_count=2).alias("two"),
    ]
    for closed in [String("right"), "left", "both", "none"]:
        var query = (
            frame.lazy().rolling("t", "2ms", closed=closed).agg(aggregates)
        )
        var stats = ArcPointer(DeviceObservation())
        query._plan._device_observation = stats
        assert_true(Bool(plan_time_aggregate(query)))
        var result = execute_time_aggregate(query, False)[0].copy()
        assert_true(result.column("t").equals(frame.column("t")))
        assert_equal(stats[].completed_launches.load(), Int64(5))
        if closed == "right":
            var expected: List[Int64] = [1, 8, 8, 15, 0, 2]
            assert_true(
                result.column("sum").equals(
                    Series("sum", Column[Int64](expected^))
                )
            )
            assert_true(result.item(4, "avg").is_null())
            assert_true(result.item(5, "two").is_null())
            assert_equal(result.item(3, "low").int32(), Int32(3))
            assert_equal(result.item(3, "high").int32(), Int32(8))
        var cpu = query.collect(engine="cpu")
        assert_true(result.equals(cpu))
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(cpu))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 5)


# requires: metal
def test_metal_time_aggregate_limits_and_declines() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = _clock_frame()
    var v = col("v")
    var limited = frame.lazy().rolling("t", "2ms").agg(v.sum())
    limited._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_time_aggregate(limited)
    var empty = frame.slice(0, 0)
    var q = empty.lazy().rolling("t", "2ms").agg(v.sum())
    assert_true(Bool(plan_time_aggregate(q)))
    assert_equal(execute_time_aggregate(q)[0].height(), 0)
    assert_false(
        Bool(
            plan_time_aggregate(
                frame.lazy().rolling("t", "2ms", offset="0ms").agg(v.sum())
            )
        )
    )
    assert_false(
        Bool(
            plan_time_aggregate(
                frame.lazy()
                .rolling("t", "2ms", group_by="v")
                .agg(v.sum().alias("total"))
            )
        )
    )
    assert_false(
        Bool(
            plan_time_aggregate(
                frame.lazy().rolling("t", "2ms").agg(v.median())
            )
        )
    )


# requires: metal
def test_metal_rolling_expr_single_projection_alias_and_declines() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = _clock_frame()
    var x = col("v")
    var reductions: List[Expr] = [x.sum(), x.mean(), x.min(), x.max()]
    for agg in reductions:
        var expr = agg.rolling("t", "2ms").alias("value")
        var query = frame.lazy().select(expr)
        assert_true(Bool(plan_time_aggregate(query)))
        var value = execute_time_aggregate(query)[0].copy()
        assert_equal(value.width(), 1)
        assert_equal(value.height(), frame.height())
        assert_true(value.columns()[0] == "value")
        var expected = query.collect(engine="cpu")
        assert_true(value.equals(expected))
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var other = frame.lazy().select(
        x.sum().rolling(col("t"), "2ms", offset="0ms")
    )
    assert_false(Bool(plan_time_aggregate(other)))
    var computed = frame.lazy().select((x + 1).sum().rolling(col("t"), "2ms"))
    assert_false(Bool(plan_time_aggregate(computed)))


# requires: metal
def test_metal_dynamic_tumbling_placement() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = _clock_frame()
    var v = col("v")
    var aggregates: List[Expr] = [
        v.sum().alias("total"),
        v.min().alias("low"),
        v.max().alias("high"),
        v.mean().alias("avg"),
    ]
    var query = frame.lazy().group_by_dynamic("t", "2ms").agg(aggregates)
    assert_true(Bool(plan_time_aggregate(query)))
    assert_true(query._plan._frames[0].equals(frame))
    var cpu = query.collect(engine="cpu")
    var direct = execute_time_aggregate(query, False)[0].copy()
    assert_true(query._plan._frames[0].equals(frame))
    assert_equal(direct.height(), 4)
    assert_true(
        direct.column("total").equals(
            Series("total", Column[Int64]([8, 8, 0, 2]))
        )
    )
    assert_equal(direct.item(2, "t").to_physical(), Int64(6))
    assert_true(direct.item(2, "avg").is_null())
    assert_true(direct.equals(cpu))
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(cpu))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() >= 4)
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().group_by_dynamic("t", "2ms").agg(aggregates)
    var no_rows = execute_time_aggregate(empty)[0].copy()
    assert_equal(no_rows.height(), 0)
    assert_true(no_rows.equals(empty.collect(engine="cpu")))
    var overlap = (
        frame.lazy().group_by_dynamic("t", "2ms", period="4ms").agg(v.sum())
    )
    assert_false(Bool(plan_time_aggregate(overlap)))
    var right = (
        frame.lazy().group_by_dynamic("t", "2ms", closed="right").agg(v.sum())
    )
    assert_false(Bool(plan_time_aggregate(right)))


# requires: metal
def test_metal_partitioned_time() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var base = _clock_frame()
    var frame = DataFrame(
        [
            base.column("t"),
            Series("g", Column[Int32]([9, -1, 9, -1, 9, -1])),
            base.column("v"),
        ]
    )
    var reductions: List[Expr] = [
        col("v").sum(min_count=1).alias("total"),
        col("v").mean().alias("average"),
    ]
    var rolling = frame.lazy().rolling("t", "2ms", group_by="g").agg(reductions)
    var dynamic = (
        frame.lazy().group_by_dynamic("t", "2ms", group_by="g").agg(reductions)
    )
    for query in [rolling^, dynamic^]:
        assert_true(Bool(plan_time_aggregate(query)))
        assert_true(query._plan._frames[0].equals(frame))
        var cpu = query.collect(engine="cpu")
        assert_true(execute_time_aggregate(query, False)[0].equals(cpu))
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(cpu))
        ref report = routed[1]
        var last = report.height() - 1
        assert_equal(
            report.item(last, "result_device").string(), String("metal")
        )
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 4)
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().rolling("t", "2ms", group_by="g").agg(reductions)
    assert_true(Bool(plan_time_aggregate(empty)))
    assert_true(
        execute_time_aggregate(empty)[0].equals(empty.collect(engine="cpu"))
    )
    var collision = (
        frame.lazy()
        .rolling("t", "2ms", group_by="g")
        .agg(col("v").sum().alias("g"))
    )
    assert_false(Bool(plan_time_aggregate(collision)))


# requires: metal
def test_metal_calendar_dynamic_daylight_and_month_groups() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var v = col("v")
    var measures: List[Expr] = [
        v.sum().alias("total"),
        v.min().alias("low"),
        v.max().alias("high"),
        v.mean().alias("average"),
    ]
    # Consecutive local midnights span 23 or 25 elapsed hours.
    for autumn in [False, True]:
        var start = Int64(1730606400 if autumn else 1710046800)
        var stop = start + Int64(25 if autumn else 23) * 3600
        for unit in ["ms", "us", "ns"]:
            var dtype = DataType.datetime(unit, "America/New_York")
            var rate = dtype.per_second()
            var begin = start * rate
            var end = stop * rate
            var clock = (
                Series(
                    "t",
                    Column[Int64](
                        [
                            0,
                            begin,
                            begin + 5400 * rate,
                            begin + 9000 * rate,
                            end - 1,
                            end,
                            end,
                            end + 1,
                        ]
                    ),
                )
                .with_dtype(dtype)
                .slice(1, 7)
            )
            var frame = DataFrame(
                [
                    clock^,
                    Series(
                        "v",
                        Column[Int32](
                            [1, 2, 4, 8, 16, 32, 64],
                            [True, True, True, True, True, False, True],
                        ),
                    ),
                    Series("g", Column[Int32]([9, 1, 9, 1, 9, 1, 1])),
                ]
            )
            var daily = frame.lazy().group_by_dynamic("t", "1d").agg(measures)
            assert_true(Bool(plan_time_aggregate(daily)))
            var expected = daily.collect(engine="cpu")
            var actual = execute_time_aggregate(daily, False)[0].copy()
            assert_true(actual.equals(expected))
            assert_equal(actual.height(), 2)
            assert_equal(actual.column("t").dtype(), dtype)
            assert_equal(actual.item(0, "t").to_physical(), begin)
            assert_equal(actual.item(1, "t").to_physical(), end)
            assert_equal(actual.item(0, "total").int64(), Int64(15))
            assert_equal(actual.item(1, "total").int64(), Int64(80))
            var grouped = (
                frame.lazy()
                .group_by_dynamic("t", "1d", group_by="g")
                .agg(measures)
            )
            for query in [daily^, grouped^]:
                var profile = query.profile(accelerator=runtime)
                assert_true(profile[0].equals(query.collect(engine="cpu")))
                var last = profile[1].height() - 1
                assert_equal(
                    profile[1].item(last, "result_device").string(), "metal"
                )
                assert_true(
                    profile[1].item(last, "gpu_completed_launches").int64() >= 4
                )
            # An elapsed 24 hours has a different meaning around DST.
            var fixed = frame.lazy().group_by_dynamic("t", "24h").agg(v.sum())
            assert_false(Bool(plan_time_aggregate(fixed)))
            var blank = (
                frame.clear().lazy().group_by_dynamic("t", "1d").agg(measures)
            )
            assert_true(
                execute_time_aggregate(blank)[0].equals(
                    blank.collect(engine="cpu")
                )
            )
    for dtype in [
        DataType.DATE,
        DataType.datetime("us"),
        DataType.datetime("ms", "Europe/Berlin"),
    ]:
        var day = Int64(1) if dtype.is_date() else dtype.per_second() * 86400
        var frame = DataFrame(
            [
                Series(
                    "t",
                    Column[Int64](
                        [-day, 0, 31 * day, 59 * day, 11016 * day, 11017 * day]
                    ),
                ).with_dtype(dtype),
                Series("v", Column[Int32]([1, 2, 4, 8, 16, 32])),
            ]
        )
        for period in ["1mo", "1q", "1y"]:
            var q = frame.lazy().group_by_dynamic("t", period).agg(measures)
            assert_true(Bool(plan_time_aggregate(q)))
            assert_true(
                execute_time_aggregate(q)[0].equals(q.collect(engine="cpu"))
            )
        var unsorted = (
            frame.take([1, 0]).lazy().group_by_dynamic("t", "1mo").agg(v.sum())
        )
        assert_false(Bool(plan_time_aggregate(unsorted)))
