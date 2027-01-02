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
    var forward = frame.lazy().rolling("t", "2ms", offset="0ms").agg(v.sum())
    assert_true(
        execute_time_aggregate(forward)[0].equals(forward.collect(engine="cpu"))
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
    assert_true(
        execute_time_aggregate(other)[0].equals(other.collect(engine="cpu"))
    )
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
    assert_true(Bool(plan_time_aggregate(overlap)))
    var right = (
        frame.lazy().group_by_dynamic("t", "2ms", closed="right").agg(v.sum())
    )
    assert_true(Bool(plan_time_aggregate(right)))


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
            assert_true(Bool(plan_time_aggregate(fixed)))
            var elapsed = execute_time_aggregate(fixed)[0].copy()
            assert_true(elapsed.equals(fixed.collect(engine="cpu")))
            # Spring's next local midnight still belongs to the first
            # 24-hour bucket. In autumn the last tick of the first day
            # is already in the second 24-hour bucket.
            assert_equal(elapsed.height(), 2 if autumn else 1)
            assert_equal(
                elapsed.item(0, "v").int64(), Int64(7 if autumn else 95)
            )
            if autumn:
                assert_equal(
                    elapsed.item(1, "t").to_physical(), begin + 86400 * rate
                )
                assert_equal(elapsed.item(1, "v").int64(), Int64(88))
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


# requires: metal
def test_metal_dynamic_elapsed_sparse_and_repeated_hours() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var x = col("v")
    for zone in ["America/New_York", "Australia/Lord_Howe", "+05:45"]:
        var dtype = DataType.datetime("ms", zone)
        var frame = DataFrame(
            [
                Series(
                    "t",
                    Column[Int64](
                        [
                            -1,
                            0,
                            1,
                            1710053999999,
                            1710054000000,
                            1730611800000,
                            1730615400000,
                            1730615400000,
                        ]
                    ),
                ).with_dtype(dtype),
                Series("v", Column[Int32]([1, 2, 4, 8, 16, 32, 64, 128])),
            ]
        )
        for period in ["1ms", "15m", "1h", "24h", "168h"]:
            var query = frame.lazy().group_by_dynamic("t", period).agg(x.sum())
            assert_true(Bool(plan_time_aggregate(query)))
            var expected = query.collect(engine="cpu")
            var profile = query.profile(accelerator=runtime)
            assert_true(profile[0].equals(expected), zone + " " + period)
            assert_equal(profile[0].column("t").dtype(), dtype)
            var last = profile[1].height() - 1
            assert_equal(
                profile[1].item(last, "result_device").string(), "metal"
            )
            assert_true(
                profile[1].item(last, "gpu_completed_launches").int64() > 0
            )
            if zone == "America/New_York" and period == "1h":
                var final = profile[0].height() - 1
                assert_equal(profile[0].item(final - 1, "v").int64(), Int64(32))
                assert_equal(profile[0].item(final, "v").int64(), Int64(192))
                assert_equal(
                    profile[0].item(final - 1, "t").to_physical(),
                    Int64(1730610000000),
                )
                assert_equal(
                    profile[0].item(final, "t").to_physical(),
                    Int64(1730613600000),
                )
        var mixed = frame.lazy().group_by_dynamic("t", "1d1h").agg(x.sum())
        assert_false(Bool(plan_time_aggregate(mixed)))


# requires: metal
def test_metal_dynamic_overlapping_ranges_and_boundary_rules() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    var frame = _clock_frame()
    var v = col("v")
    var measures: List[Expr] = [
        v.sum().alias("total"),
        v.sum(min_count=2).alias("two"),
        v.mean().alias("average"),
        v.min().alias("low"),
        v.max().alias("high"),
    ]
    for closed in ["left", "right", "both", "none"]:
        for label in ["left", "right", "datapoint"]:
            for period in ["1ms", "4ms"]:
                var query = (
                    frame.lazy()
                    .group_by_dynamic(
                        "t",
                        "2ms",
                        period=period,
                        offset="-1ms",
                        closed=closed,
                        label=label,
                    )
                    .agg(measures)
                )
                assert_true(Bool(plan_time_aggregate(query)))
                var expected = query.collect(engine="cpu")
                for mapped in [False, True]:
                    var actual = execute_time_aggregate(query, mapped)[0].copy()
                    assert_true(
                        actual.equals(expected),
                        closed + " " + label + " " + period,
                    )
    var overlap = (
        frame.lazy().group_by_dynamic("t", "2ms", period="4ms").agg(measures)
    )
    var routed = overlap.profile(
        accelerator=MetalRuntime(memory_limit_bytes=96)
    )
    assert_true(routed[0].equals(overlap.collect(engine="cpu")))
    var last = routed[1].height() - 1
    assert_equal(routed[1].item(last, "result_device").string(), "metal")
    assert_true(routed[1].item(last, "peak_reserved_bytes").int64() <= 96)
    assert_true(routed[1].item(last, "gpu_completed_launches").int64() >= 10)
    assert_equal(routed[0].item(0, "total").int64(), Int64(16))
    assert_equal(routed[0].item(1, "total").int64(), Int64(8))
    assert_true(routed[0].item(1, "two").is_null())
    overlap._plan._device_memory_limit = 48
    with assert_raises(contains="budget"):
        _ = execute_time_aggregate(overlap)
    var partitioned = DataFrame(
        [
            frame.column("t"),
            frame.column("v"),
            Series("g", Column[Int32]([7, 8, 7, 8, 7, 8])),
        ]
    )
    var grouped = (
        partitioned.lazy()
        .group_by_dynamic(
            "t", "2ms", period="4ms", closed="both", group_by="g", label="right"
        )
        .agg(measures)
    )
    assert_true(
        execute_time_aggregate(grouped)[0].equals(grouped.collect(engine="cpu"))
    )
    var blank = (
        frame.clear()
        .lazy()
        .group_by_dynamic("t", "2ms", period="4ms")
        .agg(measures)
    )
    assert_true(
        execute_time_aggregate(blank)[0].equals(blank.collect(engine="cpu"))
    )
    var sparse = DataFrame(
        [
            Series(
                "t",
                Column[Int64](
                    [-80000000000, -2, 0, 0, 80000000000, 80000000001]
                ),
            ).with_dtype(DataType.datetime("ms", "America/New_York")),
            frame.column("v"),
        ]
    )
    var gaps = (
        sparse.lazy()
        .group_by_dynamic(
            "t", "2ms", period="5ms", offset="1ms", label="datapoint"
        )
        .agg(measures)
    )
    assert_true(
        execute_time_aggregate(gaps)[0].equals(gaps.collect(engine="cpu"))
    )
    var calendar = (
        frame.lazy().group_by_dynamic("t", "1mo", period="2mo").agg(v.sum())
    )
    assert_true(Bool(plan_time_aggregate(calendar)))
    var invalid = (
        frame.lazy().group_by_dynamic("t", "2ms", closed="bad").agg(v.sum())
    )
    assert_false(Bool(plan_time_aggregate(invalid)))


# requires: metal
def test_metal_calendar_ranges_variable_days_and_clamped_offsets() raises:
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var v = col("v")
    var measures: List[Expr] = [
        v.sum().alias("total"),
        v.mean().alias("average"),
        v.min().alias("low"),
        v.max().alias("high"),
    ]
    for dtype in [DataType.DATE, DataType.datetime("us")]:
        var day = Int64(1) if dtype.is_date() else dtype.per_second() * 86400
        var clock = Series(
            "t",
            Column[Int64](
                [
                    19751 * day,
                    19753 * day,
                    19782 * day,
                    19811 * day,
                    19812 * day,
                    19813 * day,
                    19843 * day,
                ]
            ),
        ).with_dtype(dtype)
        var frame = DataFrame(
            [clock^, Series("v", Column[Int32]([1, 2, 4, 8, 16, 32, 64]))]
        )
        for closed in ["left", "right", "both", "none"]:
            for label in ["left", "right", "datapoint"]:
                var query = (
                    frame.lazy()
                    .group_by_dynamic(
                        "t",
                        "1mo",
                        period="2mo",
                        offset="30d",
                        closed=closed,
                        label=label,
                    )
                    .agg(measures)
                )
                assert_true(Bool(plan_time_aggregate(query)))
                var output = execute_time_aggregate(query)[0].copy()
                assert_true(
                    output.equals(query.collect(engine="cpu")),
                    closed + " " + label,
                )
                if closed == "left" and label == "left":
                    # January 31 advances to leap day, then to March 31.
                    # Stepping from the clamped February start loses two days.
                    assert_equal(output.item(1, "t").to_physical(), 19753 * day)
                    assert_equal(output.item(2, "t").to_physical(), 19782 * day)
                    assert_equal(output.item(3, "t").to_physical(), 19813 * day)
                    assert_equal(output.item(1, "total").int64(), Int64(30))
        var backward = (
            frame.lazy()
            .group_by_dynamic(
                "t", "1mo", period="10d", offset="-5d", label="right"
            )
            .agg(measures)
        )
        assert_true(
            execute_time_aggregate(backward)[0].equals(
                backward.collect(engine="cpu")
            )
        )
    for autumn in [False, True]:
        var start = Int64(1730606400 if autumn else 1710046800)
        var stop = start + Int64(25 if autumn else 23) * 3600
        var dtype = DataType.datetime("ms", "America/New_York")
        var stamps = Series(
            "t",
            Column[Int64](
                [
                    start * 1000,
                    stop * 1000 - 1,
                    stop * 1000,
                    (stop + 86400) * 1000,
                    (stop + 172800) * 1000,
                ]
            ),
        ).with_dtype(dtype)
        var frame = DataFrame(
            [
                stamps^,
                Series(
                    "v",
                    Column[Int32](
                        [1, 2, 4, 8, 16], [True, True, True, False, True]
                    ),
                ),
            ]
        )
        var q = (
            frame.lazy()
            .group_by_dynamic("t", "1d", period="2d", label="right")
            .agg(measures)
        )
        var got = q.profile(accelerator=MetalRuntime(memory_limit_bytes=96))
        assert_true(got[0].equals(q.collect(engine="cpu")))
        assert_equal(got[0].item(0, "t").to_physical(), (stop + 86400) * 1000)
        assert_equal(got[0].item(0, "total").int64(), Int64(7))
        var last = got[1].height() - 1
        assert_equal(got[1].item(last, "result_device").string(), "metal")
        assert_true(got[1].item(last, "gpu_completed_launches").int64() >= 8)
        assert_true(got[1].item(last, "peak_reserved_bytes").int64() <= 96)
        var mixed = (
            frame.lazy()
            .group_by_dynamic("t", "24h", period="2d", closed="both")
            .agg(v.sum())
        )
        assert_true(
            execute_time_aggregate(mixed)[0].equals(mixed.collect(engine="cpu"))
        )


# requires: metal
def test_metal_dynamic_temporal_extrema() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    var base = _clock_frame()
    var v = col("event")
    var fields: List[Expr] = [
        v.min().alias("earliest"),
        v.max().alias("latest"),
        col("v").sum().alias("total"),
    ]
    for dtype in [
        DataType.DATE,
        DataType.duration("us"),
        DataType.datetime("ns", "America/New_York"),
        DataType.TIME,
        DataType.INT64,
    ]:
        var early = Int64(1) if dtype.is_time() else Int64(-17)
        var late = Int64(123) if dtype.is_date() else Int64(9000000001)
        if dtype == DataType.INT64:
            early = Int64.min
            late = Int64.max
        var event = (
            Series(
                "event",
                Column[Int64](
                    [0, late, early, 12, 0, 7, early],
                    [True, True, True, False, True, False, True],
                ),
            )
            .slice(1, 6)
            .with_dtype(dtype)
        )
        var frame = DataFrame(
            [
                base.column("t"),
                base.column("v"),
                event^,
                Series("g", Column[Int32]([2, 1, 2, 2, 1, 2])),
            ]
        )
        for period in ["2ms", "4ms"]:
            var query = (
                frame.lazy()
                .group_by_dynamic("t", "2ms", period=period)
                .agg(fields)
            )
            assert_true(Bool(plan_time_aggregate(query)), dtype.name())
            var expected = query.collect(engine="cpu")
            for mapped in [False, True]:
                var got = execute_time_aggregate(query, mapped)[0].copy()
                assert_true(got.equals(expected), dtype.name())
                assert_true(got.column("earliest").dtype() == dtype)
                assert_true(got.column("latest").dtype() == dtype)
            var result, report = query.profile(
                accelerator=MetalRuntime(memory_limit_bytes=96)
            )
            assert_true(result.equals(expected))
            var last = report.height() - 1
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(
                report.item(last, "gpu_completed_launches").int64() >= 3
            )
            assert_true(report.item(last, "peak_reserved_bytes").int64() <= 96)
        var grouped = (
            frame.lazy()
            .group_by_dynamic("t", "2ms", period="4ms", group_by="g")
            .agg(fields)
        )
        assert_true(
            execute_time_aggregate(grouped)[0].equals(
                grouped.collect(engine="cpu")
            )
        )
        var empty = (
            frame.clear().lazy().group_by_dynamic("t", "2ms").agg(fields)
        )
        assert_true(
            execute_time_aggregate(empty)[0].equals(empty.collect(engine="cpu"))
        )
        var summed = (
            frame.lazy().group_by_dynamic("t", "2ms", period="4ms").agg(v.sum())
        )
        assert_equal(Bool(plan_time_aggregate(summed)), dtype == DataType.INT64)

    var grid = (
        base.lazy()
        .group_by_dynamic("t", "1mo", period="2mo")
        .agg(col("t").max().alias("last_seen"))
    )
    assert_true(
        execute_time_aggregate(grid)[0].equals(grid.collect(engine="cpu"))
    )


# requires: metal
def test_metal_dynamic_window_pages() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    var ticks = List[Int64]()
    var values = List[Int32]()
    var times = List[Int64]()
    var valid = List[Bool]()
    for row in range(65536):
        ticks.append(Int64(row // 2048))
        values.append(Int32.max if row % 3 else Int32.min)
        times.append(Int64(row) * 1000000000 - 5000000000000)
        valid.append((row < 2048 or row >= 6144) and row % 7 != 0)
    var frame = DataFrame(
        [
            Series("t", Column[Int64](ticks^)).with_dtype(DataType.DATE),
            Series("v", Column[Int32](values^, valid)),
            Series("event", Column[Int64](times^, valid)).with_dtype(
                DataType.duration("ns")
            ),
        ]
    )
    var v = col("v")
    var e = col("event")
    var fields: List[Expr] = [
        v.sum().alias("total"),
        v.sum(min_count=3000).alias("threshold"),
        v.mean().alias("average"),
        v.min().alias("low"),
        v.max().alias("high"),
        e.min().alias("first"),
        e.max().alias("last"),
    ]
    var full = frame.lazy().group_by_dynamic("t", "32d").agg(fields)
    assert_true(Bool(plan_time_aggregate(full)))
    var expected = full.collect(engine="cpu")
    assert_equal(expected.height(), 1)
    for mapped in [True, False]:
        assert_true(execute_time_aggregate(full, mapped)[0].equals(expected))
    # A single window spans several 4,096-row partials and the next
    # overlapping window can start before the previous partial.
    var data = frame.slice(3, 12287)
    var overlap = (
        data.lazy().group_by_dynamic("t", "1d", period="4d").agg(fields)
    )
    var oracle = overlap.collect(engine="cpu")
    assert_true(execute_time_aggregate(overlap)[0].equals(oracle))
    for budget in [8192, 30000]:
        var result, report = overlap.profile(
            accelerator=MetalRuntime(memory_limit_bytes=budget)
        )
        assert_true(result.equals(oracle))
        var last = report.height() - 1
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_true(
            report.item(last, "peak_reserved_bytes").int64() <= Int64(budget)
        )
        assert_true(
            report.item(last, "gpu_completed_launches").int64()
            > Int64(len(fields))
        )
    var small = (
        frame.slice(2049, 19)
        .lazy()
        .group_by_dynamic("t", "1d", period="2d")
        .agg(fields)
    )
    var limited, stats = small.profile(
        accelerator=MetalRuntime(memory_limit_bytes=58)
    )
    assert_true(limited.equals(small.collect(engine="cpu")))
    assert_true(limited.item(0, "first").is_null())
    assert_true(limited.item(0, "average").is_null())
    assert_true(
        stats.item(stats.height() - 1, "peak_reserved_bytes").int64() <= 58
    )
    small._plan._device_memory_limit = 48
    with assert_raises(contains="budget"):
        _ = execute_time_aggregate(small)


# requires: metal
def test_metal_rolling_window_ranges() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var base = _clock_frame()
    var frame = DataFrame(
        [
            base.column("t"),
            base.column("v"),
            Series("g", Column[Int32]([2, 1, 1, 2, 2, 1])),
            Series(
                "event",
                Column[Int64](
                    [70, -5000000000, 10000000000, -8, 0, 3],
                    [True, True, True, False, False, True],
                ),
            ).with_dtype(DataType.duration("ns")),
        ]
    )
    var v = col("v")
    var fields: List[Expr] = [
        v.sum().alias("total"),
        v.sum(min_count=2).alias("two"),
        v.mean().alias("avg"),
        v.min().alias("low"),
        v.max().alias("high"),
        col("event").max().alias("latest"),
    ]
    var shuffled = frame.take([4, 2, 5, 1, 3, 0])
    for closed in ["left", "right", "none", "both"]:
        for offset in ["0ms", "-1ms", "2ms", "-20ms"]:
            var q = (
                frame.lazy()
                .rolling("t", "2ms", offset=offset, closed=closed)
                .agg(fields)
            )
            assert_true(Bool(plan_time_aggregate(q)))
            var expected = q.collect(engine="cpu")
            for mapped in [False, True]:
                assert_true(
                    execute_time_aggregate(q, mapped)[0].equals(expected),
                    closed + offset,
                )
            var reverse = (
                shuffled.lazy()
                .rolling("t", "2ms", offset=offset, closed=closed)
                .agg(fields)
            )
            var got = execute_time_aggregate(reverse)[0].copy()
            assert_true(got.column("t").equals(shuffled.column("t")))
            assert_true(
                got.equals(reverse.collect(engine="cpu")), closed + offset
            )
            var expr = (
                v.mean()
                .rolling("t", "2ms", offset=offset, closed=closed)
                .alias("m")
            )
            var projection = frame.lazy().select(expr)
            var actual, stats = projection.profile(accelerator=runtime)
            assert_true(actual.equals(projection.collect(engine="cpu")))
            assert_equal(
                stats.item(stats.height() - 1, "result_device").string(),
                "metal",
            )
            assert_false(
                Bool(plan_time_aggregate(shuffled.lazy().select(expr)))
            )
    var grouped = (
        shuffled.lazy()
        .rolling("t", "2ms", offset="-1ms", group_by="g")
        .agg(fields)
    )
    assert_true(
        execute_time_aggregate(grouped)[0].equals(grouped.collect(engine="cpu"))
    )
    var empty = (
        frame.clear().lazy().rolling("t", "2ms", offset="0ms").agg(fields)
    )
    assert_true(
        execute_time_aggregate(empty)[0].equals(empty.collect(engine="cpu"))
    )
    var limited = shuffled.lazy().rolling("t", "4ms", offset="-1ms").agg(fields)
    var result, report = limited.profile(
        accelerator=MetalRuntime(memory_limit_bytes=80)
    )
    assert_true(result.equals(limited.collect(engine="cpu")))
    var last = report.height() - 1
    assert_equal(report.item(last, "result_device").string(), "metal")
    assert_true(
        report.item(last, "gpu_completed_launches").int64() > Int64(len(fields))
    )
    assert_true(report.item(last, "peak_reserved_bytes").int64() <= 80)
    for autumn in [True, False]:
        var day = Int64(1730606400 if autumn else 1710046800)
        var ticks = List[Int64]()
        for seconds in [-86400, 0, 5400, 9000, 86400, 172800]:
            ticks.append((day + Int64(seconds)) * 1000)
        var local = DataFrame(
            [
                Series("t", Column[Int64](ticks^)).with_dtype(
                    DataType.datetime("ms", "America/New_York")
                ),
                base.column("v"),
                frame.column("event"),
            ]
        )
        for offset in ["0d", "-1d", "-1mo"]:
            var q = (
                local.lazy()
                .rolling("t", "2d", offset=offset, closed="both")
                .agg(fields)
            )
            assert_true(
                execute_time_aggregate(q)[0].equals(q.collect(engine="cpu"))
            )
    var month = DataFrame(
        [
            Series(
                "t", Column[Int64]([19751, 19752, 19753, 19781, 19782, 19812])
            ).with_dtype(DataType.DATE),
            base.column("v"),
            frame.column("event"),
        ]
    )
    for offset in ["-1mo", "-2mo", "1d"]:
        var q = (
            month.lazy()
            .rolling("t", "1mo", offset=offset, closed="both")
            .agg(fields)
        )
        assert_true(
            execute_time_aggregate(q)[0].equals(q.collect(engine="cpu"))
        )


# requires: metal
def test_metal_boolean_time_ranges() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var ticks = List[Int64]()
    var flags = List[Bool]()
    var valid = List[Bool]()
    var keys = List[Int32]()
    for i in range(111):
        ticks.append(Int64(i // 3))
        flags.append(i % 7 in [1, 2, 3])
        valid.append(i % 5 != 0 and (i < 12 or i >= 21))
        keys.append(Int32(i % 2))
    var data = DataFrame(
        [
            Series("t", Column[Int64](ticks^)).with_dtype(DataType.DATE),
            Series("ok", Column[Bool](flags^, valid)),
            Series("g", Column[Int32](keys^)),
        ]
    ).slice(3, 103)
    var b = col("ok")
    var measures: List[Expr] = [
        b.any().alias("some"),
        b.all().alias("every"),
        b.any(False).alias("kleene_any"),
        b.all(False).alias("kleene_all"),
        b.min().alias("low"),
        b.max().alias("high"),
        b.sum().alias("yes"),
        b.sum(min_count=4).alias("enough"),
        b.mean().alias("rate"),
        b.count().alias("valid"),
        b.null_count().alias("nulls"),
        b.len().alias("rows"),
    ]
    var daily = data.lazy().group_by_dynamic("t", "1d").agg(measures)
    var overlap = (
        data.lazy().group_by_dynamic("t", "2d", period="5d").agg(measures)
    )
    var trailing = data.lazy().rolling("t", "2d").agg(measures)
    var forward = (
        data.lazy().rolling("t", "1d", offset="0d", closed="none").agg(measures)
    )
    for q in [daily^, overlap^, trailing^, forward^]:
        var expected = q.collect(engine="cpu")
        for mapped in [True, False]:
            var result = execute_time_aggregate(q, mapped)[0].copy()
            assert_true(result.equals(expected))
        var got, stats = q.profile(accelerator=runtime)
        assert_true(got.equals(expected))
        var end = stats.height() - 1
        assert_equal(stats.item(end, "result_device").string(), "metal")
        # Even all twelve reductions need just one count pair per range.
        assert_equal(
            stats.item(end, "gpu_completed_launches").int64(), Int64(1)
        )
        var limited, report = q.profile(
            accelerator=MetalRuntime(memory_limit_bytes=57)
        )
        assert_true(limited.equals(expected))
        var last = report.height() - 1
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_true(report.item(last, "peak_reserved_bytes").int64() <= 57)
        assert_true(report.item(last, "gpu_completed_launches").int64() > 1)
    var grouped = (
        data.lazy().rolling("t", "3d", offset="-1d", group_by="g").agg(measures)
    )
    assert_true(
        execute_time_aggregate(grouped)[0].equals(grouped.collect(engine="cpu"))
    )
    var projected = data.lazy().select(
        b.any(False).rolling("t", "4d", offset="-2d").alias("hit")
    )
    assert_true(
        execute_time_aggregate(projected)[0].equals(
            projected.collect(engine="cpu")
        )
    )
    var blank = data.clear().lazy().group_by_dynamic("t", "1d").agg(measures)
    assert_true(
        execute_time_aggregate(blank)[0].equals(blank.collect(engine="cpu"))
    )
    var q = data.lazy().group_by_dynamic("t", "40d").agg(measures)
    q._plan._device_memory_limit = 52
    with assert_raises(contains="budget"):
        _ = execute_time_aggregate(q)
    var mixed = (
        data.lazy()
        .rolling("t", "1d", offset="0d")
        .agg(
            [
                b.any(False).alias("ok"),
                col("g").sum().alias("n"),
                b.mean().alias("rate"),
                col("t").max().alias("day"),
            ]
        )
    )
    assert_true(
        execute_time_aggregate(mixed)[0].equals(mixed.collect(engine="cpu"))
    )


# requires: metal
def test_metal_int64_time_windows() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var a = col("amount")
    var fields: List[Expr] = [
        a.sum().alias("total"),
        a.sum(min_count=8193).alias("threshold"),
        a.mean().alias("avg"),
        a.max().alias("largest"),
    ]
    # The first tile sums far above Int64.max. The next tile cancels it.
    for negative_first in [False, True]:
        var clock = List[Int64]()
        var amounts = List[Int64]()
        for i in range(8192):
            clock.append(Int64(i // 4096))
            amounts.append(
                Int64.min if (i < 4096) == negative_first else Int64.max
            )
        var frame = DataFrame(
            [
                Series("t", Column[Int64](clock^)).with_dtype(DataType.DATE),
                Series("amount", Column[Int64](amounts^)),
            ]
        )
        var q = frame.lazy().group_by_dynamic("t", "2d").agg(fields)
        var expected = q.collect(engine="cpu")
        assert_equal(expected.item(0, "total").int64(), Int64(-4096))
        assert_true(expected.item(0, "threshold").is_null())
        for mapped in [True, False]:
            assert_true(execute_time_aggregate(q, mapped)[0].equals(expected))
        var actual, report = q.profile(
            accelerator=MetalRuntime(memory_limit_bytes=8192)
        )
        assert_true(actual.equals(expected))
        var last = report.height() - 1
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_true(report.item(last, "peak_reserved_bytes").int64() <= 8192)
        assert_true(
            report.item(last, "gpu_completed_launches").int64()
            > Int64(len(fields))
        )
        var overflow = frame.lazy().group_by_dynamic("t", "1d").agg(a.sum())
        with assert_raises(contains="expression sum overflow"):
            _ = overflow.collect(engine="cpu")
        with assert_raises(contains="expression sum overflow"):
            _ = execute_time_aggregate(overflow)
        var masked = (
            frame.lazy()
            .group_by_dynamic("t", "1d")
            .agg([a.sum(min_count=4097).alias("skip"), a.mean().alias("avg")])
        )
        with assert_raises(contains="expression sum overflow"):
            _ = overflow.collect(accelerator=runtime)
        # The CPU gathers the two disjoint ranges. A gathered sum
        # checks overflow before masking a short group.
        with assert_raises(contains="expression sum overflow"):
            _ = masked.collect(engine="cpu")
        with assert_raises(contains="expression sum overflow"):
            _ = masked.collect(accelerator=runtime)
        # With overlapping windows the CPU can use prefix sums and
        # skip checking invalid results. Only the second range overflows.
        var overlap = (
            frame.lazy()
            .group_by_dynamic("t", "1d", period="2d")
            .agg(a.sum(min_count=8193).alias("skip"))
        )
        var reference = overlap.collect(engine="cpu")
        assert_equal(reference.height(), 2)
        assert_true(reference.item(1, "skip").is_null())
        var checked, trace = overlap.profile(accelerator=runtime)
        assert_true(checked.equals(reference))
        var reasons = trace.column("fallback_reason").string()
        var adjudicated = False
        for i in range(trace.height()):
            adjudicated = adjudicated or (
                reasons.is_valid(i)
                and reasons.value(i) == "data_fault_adjudication"
            )
        assert_true(adjudicated)
    var base = _clock_frame()
    var data = DataFrame(
        [
            base.column("t"),
            Series(
                "amount",
                Column[Int64](
                    [
                        0,
                        Int64.max,
                        Int64.max,
                        Int64.min,
                        Int64.min,
                        -4294967297,
                        31,
                    ],
                    [True, True, False, True, False, True, True],
                ),
            ).slice(1, 6),
            Series("g", Column[Int32]([2, 1, 2, 1, 2, 1])),
        ]
    )
    var expr = data.lazy().select(a.mean().rolling("t", "3ms", offset="-1ms"))
    var output, report = expr.profile(accelerator=runtime)
    assert_true(output.equals(expr.collect(engine="cpu")))
    assert_equal(
        report.item(report.height() - 1, "result_device").string(), "metal"
    )
    var groups = data.lazy().rolling("t", "2ms", group_by="g").agg(fields)
    assert_true(
        execute_time_aggregate(groups)[0].equals(groups.collect(engine="cpu"))
    )
    var empty = data.clear().lazy().group_by_dynamic("t", "2ms").agg(fields)
    assert_true(
        execute_time_aggregate(empty)[0].equals(empty.collect(engine="cpu"))
    )


# requires: metal
def test_metal_time_window_arg_extrema() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var clock = List[Int64]()
    var values = List[Int64]()
    var valid = List[Bool]()
    for i in range(8200):
        clock.append(Int64(0 if i < 4 else 1))
        # Slice away three rows. One all-null day precedes the long day.
        # The tied minimum straddles a tile boundary, the maximum
        # comes after two full tiles and an earlier invalid maximum.
        values.append(
            Int64.min if i
            in [4099, 4100] else Int64.max if i
            in [4, 8197, 8198] else Int64(i)
        )
        valid.append(i > 7)
    var frame = DataFrame(
        [
            Series("t", Column[Int64](clock^)).with_dtype(DataType.DATE),
            Series("n", Column[Int64](values^, valid)),
        ]
    ).slice(3, 8197)
    var n = col("n")
    var fields: List[Expr] = [
        n.arg_min().alias("lo"),
        n.arg_max().alias("hi"),
        n.min().alias("minimum"),
        n.max().alias("maximum"),
    ]
    var q = frame.lazy().group_by_dynamic("t", "1d").agg(fields)
    var expected = q.collect(engine="cpu")
    assert_true(expected.item(0, "lo").is_null())
    assert_true(expected.item(0, "hi").is_null())
    assert_equal(expected.item(1, "lo").uint32(), UInt32(4095))
    assert_equal(expected.item(1, "hi").uint32(), UInt32(8193))
    for mapped in [True, False]:
        assert_true(execute_time_aggregate(q, mapped)[0].equals(expected))
    var actual, report = q.profile(
        accelerator=MetalRuntime(memory_limit_bytes=8192)
    )
    assert_true(actual.equals(expected))
    var last = report.height() - 1
    assert_equal(report.item(last, "result_device").string(), "metal")
    assert_true(report.item(last, "peak_reserved_bytes").int64() <= 8192)
    assert_true(
        report.item(last, "gpu_completed_launches").int64() > Int64(len(fields))
    )
    var base = _clock_frame()
    var data = DataFrame(
        [
            base.column("t"),
            base.column("v"),
            Series("g", Column[Int32]([1, 1, 1, 2, 2, 2])),
            Series("time", Column[Int64]([8, 9, 9, -8, 4, 2])).with_dtype(
                DataType.duration("ns")
            ),
        ]
    )
    var v = col("v")
    var mixed: List[Expr] = [
        v.arg_max().alias("best"),
        col("time").arg_min().alias("first"),
        col("time").arg_max().alias("last"),
    ]
    var shuffled = data.take([4, 2, 5, 1, 3, 0])
    for closed in ["left", "right", "both", "none"]:
        var grouped = (
            shuffled.lazy()
            .rolling("t", "3ms", offset="-1ms", closed=closed, group_by="g")
            .agg(mixed)
        )
        assert_true(
            execute_time_aggregate(grouped)[0].equals(
                grouped.collect(engine="cpu")
            )
        )
        var overlap = (
            data.lazy()
            .group_by_dynamic("t", "2ms", period="4ms", closed=closed)
            .agg(mixed)
        )
        assert_true(
            execute_time_aggregate(overlap)[0].equals(
                overlap.collect(engine="cpu")
            )
        )
    var expr = data.lazy().select(v.arg_min().rolling("t", "2ms", offset="0ms"))
    var projected, trace = expr.profile(accelerator=runtime)
    assert_true(projected.equals(expr.collect(engine="cpu")))
    assert_equal(
        trace.item(trace.height() - 1, "result_device").string(), "metal"
    )
    var empty = data.clear().lazy().rolling("t", "2ms").agg(mixed)
    assert_true(
        execute_time_aggregate(empty)[0].equals(empty.collect(engine="cpu"))
    )


# requires: metal
def test_metal_time_window_valid_counts() raises:
    from dataframe import StringColumn
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var frame = _clock_frame()
    var valid: List[Bool] = [True, False, True, False, False, False]
    var nan = bitcast[DType.float64](UInt64(0x7FF8_0000_0000_00B1))
    var text = Series(
        "label", StringColumn(["a", "b", "", "δ", "e", "f"], valid)
    )
    var chunks = text.slice(0, 3).append(text.slice(3, 3))
    assert_true(chunks.is_chunked())
    var data = DataFrame(
        [
            frame.column("t"),
            frame.column("v"),
            Series("g", Column[Int32]([1, 1, 1, 2, 2, 2])),
            Series("x", Column[Float64]([nan, 1, 0, 3, 4, 5], valid)),
            Series(
                "event",
                Column[Int64](
                    [77, 3, 9, 0, -2, 7, 4],
                    [True, True, False, True, False, False, False],
                ),
            )
            .slice(1, 6)
            .with_dtype(DataType.duration("ns")),
            chunks^,
            Series.binary("bytes", [[255], [1], [], [0], [1], [2]], valid),
        ]
    )
    for name in ["v", "x", "event", "label", "bytes"]:
        var x = col(name)
        var fields: List[Expr] = [
            x.null_count().alias("missing"),
            x.len().alias("rows"),
            x.count().alias("observed"),
        ]
        var groups = data.lazy().group_by_dynamic("t", "2ms").agg(fields)
        var expected = groups.collect(engine="cpu")
        if name != "v":
            assert_equal(expected.item(0, "observed").int64(), Int64(2))
            assert_equal(expected.item(0, "missing").int64(), Int64(1))
            assert_equal(expected.item(1, "observed").int64(), Int64(0))
        var actual, report = groups.profile(accelerator=runtime)
        assert_true(actual.equals(expected), name)
        var last = report.height() - 1
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_equal(
            report.item(last, "gpu_completed_launches").int64(), Int64(1)
        )
        var shuffled = data.take([4, 2, 5, 1, 3, 0])
        var forward = (
            shuffled.lazy()
            .rolling("t", "2ms", offset="0ms", closed="none")
            .agg(fields)
        )
        var limited, trace = forward.profile(
            accelerator=MetalRuntime(memory_limit_bytes=57)
        )
        assert_true(limited.equals(forward.collect(engine="cpu")), name)
        var end = trace.height() - 1
        assert_equal(trace.item(end, "result_device").string(), "metal")
        assert_true(trace.item(end, "peak_reserved_bytes").int64() <= 57)
        assert_true(trace.item(end, "gpu_completed_launches").int64() > 1)
        var empty = data.clear().lazy().rolling("t", "2ms").agg(fields)
        assert_true(
            execute_time_aggregate(empty)[0].equals(empty.collect(engine="cpu"))
        )
    var v = col("v")
    var mixed: List[Expr] = [
        v.count().alias("observed"),
        v.sum().alias("total"),
        v.null_count().alias("missing"),
        col("event").len().alias("n"),
        col("x").count().alias("float_count"),
    ]
    var roll = data.lazy().rolling("t", "2ms", group_by="g").agg(mixed)
    for mapped in [True, False]:
        assert_true(
            execute_time_aggregate(roll, mapped)[0].equals(
                roll.collect(engine="cpu")
            )
        )
    var expr = data.lazy().select(col("label").null_count().rolling("t", "2ms"))
    assert_true(
        execute_time_aggregate(expr)[0].equals(expr.collect(engine="cpu"))
    )


# requires: metal
def test_metal_time_prefix_ranges() raises:
    from dataframe import StringColumn
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var ticks = List[Int64]()
    var flags = List[Bool]()
    var valid = List[Bool]()
    var small = List[Int32]()
    var wide = List[Int64]()
    var labels = List[String]()
    var order = List[Int]()
    for i in range(516):
        ticks.append(Int64(i // 2))
        flags.append(i < 135 or i % 5 == 0)
        valid.append(i < 135 or (i >= 224 and i % 3 != 0))
        small.append(Int32.max if i % 5 else Int32.min)
        wide.append(Int64(i - 250) * 4294967297)
        labels.append("abc")
        if i < 513:
            order.append((i * 11) % 513)
    var data = DataFrame(
        [
            Series("t", Column[Int64](ticks^)).with_dtype(DataType.DATE),
            Series("ok", Column[Bool](flags^, valid)),
            Series("v", Column[Int32](small^, valid)),
            Series("a", Column[Int64](wide^, valid)),
            Series("s", StringColumn(labels^, valid)),
        ]
    ).slice(3, 513)
    var b = col("ok")
    var v = col("v")
    var a = col("a")
    var measures: List[Expr] = [
        b.any(False).alias("some"),
        a.count().alias("count"),
        b.all(False).alias("all"),
        v.sum().alias("total"),
        b.sum(min_count=15).alias("yes"),
        a.sum(min_count=3).alias("big"),
        b.mean().alias("rate"),
        a.mean().alias("avg"),
        b.min().alias("low"),
        b.max().alias("high"),
        v.mean().alias("mean"),
        v.null_count().alias("missing"),
        col("s").null_count().alias("nulls"),
        col("s").count().alias("observed"),
        b.len().alias("rows"),
        b.count().alias("present"),
    ]
    var shuffled = data.take(order)
    for closed in ["both", "none", "left", "right"]:
        var forward = (
            shuffled.lazy()
            .rolling("t", "33d", offset="0d", closed=closed)
            .agg(measures)
        )
        var overlap = (
            data.lazy()
            .group_by_dynamic("t", "1d", period="33d", closed=closed)
            .agg(measures)
        )
        for q in [forward^, overlap^]:
            var expected = q.collect(engine="cpu")
            for mapped in [True, False]:
                assert_true(
                    execute_time_aggregate(q, mapped)[0].equals(expected)
                )
            var got, report = q.profile(accelerator=runtime)
            assert_true(got.equals(expected))
            var end = report.height() - 1
            assert_equal(report.item(end, "result_device").string(), "metal")
            assert_equal(
                report.item(end, "gpu_completed_launches").int64(), Int64(4)
            )
            assert_equal(
                report.item(end, "download_bytes").int64(),
                Int64(513 * (2 + 8 + 16 + 2)),
            )
            var paged, trace = q.profile(
                accelerator=MetalRuntime(memory_limit_bytes=4096)
            )
            assert_true(paged.equals(expected))
            var last = trace.height() - 1
            assert_equal(trace.item(last, "result_device").string(), "metal")
            assert_true(trace.item(last, "peak_reserved_bytes").int64() <= 4096)
            assert_true(trace.item(last, "gpu_completed_launches").int64() > 4)
    var tiny = data.lazy().rolling("t", "20d").agg(b.any(False).alias("some"))
    tiny._plan._device_memory_limit = 57
    assert_true(
        execute_time_aggregate(tiny)[0].equals(tiny.collect(engine="cpu"))
    )
    tiny._plan._device_memory_limit = 5
    with assert_raises(contains="budget"):
        _ = execute_time_aggregate(tiny)

    # The intermediate prefix is much wider than Int64. The equal
    # timestamps mean only the final, cancelling total is requested.
    var amounts = List[Int64]()
    for i in range(512):
        amounts.append(Int64.max if i < 256 else Int64.min)
    var clock = Series(
        "t", Column[Int64](List[Int64](length=512, fill=1))
    ).with_dtype(DataType.DATE)
    var exact = DataFrame([clock.copy(), Series("a", Column[Int64](amounts^))])
    var sums = (
        exact.lazy()
        .rolling("t", "1d")
        .agg([a.sum().alias("sum"), a.mean().alias("avg")])
    )
    sums._plan._device_memory_limit = 4096
    var result = execute_time_aggregate(sums)[0].copy()
    assert_equal(result.item(0, "sum").int64(), Int64(-256))
    assert_equal(result.item(511, "avg").float64(), Float64(-0.5))
    for value in [Int64.max, Int64.min]:
        var bad = DataFrame(
            [
                clock.copy(),
                Series("a", Column[Int64](List[Int64](length=512, fill=value))),
            ]
        )
        var overflow = bad.lazy().rolling("t", "1d").agg(a.sum())
        with assert_raises(contains="expression sum overflow"):
            _ = overflow.collect(accelerator=runtime)


# requires: metal
def test_metal_time_prefix_large_overlap() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    # 2**32 logical visits. Avoid a quadratic CPU reference.
    var n = 65536
    var data = DataFrame(
        [
            Series(
                "t", Column[Int64](List[Int64](length=n, fill=1))
            ).with_dtype(DataType.DATE),
            Series("ok", Column[Bool](List[Bool](length=n, fill=True))),
        ]
    )
    var q = (
        data.lazy()
        .rolling("t", "1d")
        .agg([col("ok").sum().alias("yes"), col("ok").count().alias("present")])
    )
    var got, report = q.profile(accelerator=runtime)
    var last = report.height() - 1
    assert_equal(report.item(last, "result_device").string(), "metal")
    assert_equal(report.item(last, "gpu_completed_launches").int64(), Int64(1))
    assert_equal(report.item(last, "download_bytes").int64(), Int64(2 * n))
    assert_equal(got.height(), n)
    for i in [0, n // 2, n - 1]:
        assert_equal(got.item(i, "yes").uint32(), UInt32(n))
        assert_equal(got.item(i, "present").int64(), Int64(n))

    # More than 32 million visits across distinct dynamic windows.
    var ticks = List[Int64]()
    for i in range(8193):
        ticks.append(Int64(i))
    var sorted = DataFrame(
        [
            Series("t", Column[Int64](ticks^)).with_dtype(DataType.DATE),
            Series("a", Column[Int64](List[Int64](length=8193, fill=-1))),
        ]
    )
    var dynamic = sorted.lazy().group_by_dynamic("t", "1d", period="8193d")
    var sums = dynamic.agg(col("a").sum().alias("total"))
    var totals = execute_time_aggregate(sums)[0].copy()
    assert_equal(totals.height(), 8193)
    for i in range(8193):
        assert_equal(totals.item(i, "total").int64(), Int64(i - 8193))
    var extrema = dynamic.agg(
        [
            col("a").arg_min().alias("first"),
            col("a").min().alias("least"),
            col("t").arg_max().alias("last"),
            col("t").max().alias("latest"),
        ]
    )
    var high, trace = extrema.profile(accelerator=runtime)
    var end = trace.height() - 1
    assert_equal(trace.item(end, "result_device").string(), "metal")
    assert_equal(trace.item(end, "gpu_completed_launches").int64(), Int64(2))
    assert_equal(high.height(), 8193)
    assert_equal(high.column("latest").dtype(), DataType.DATE)
    for i in range(8193):
        assert_equal(high.item(i, "first").uint32(), UInt32(0))
        assert_equal(high.item(i, "last").uint32(), UInt32(8192 - i))
        assert_equal(high.item(i, "least").int64(), Int64(-1))


# requires: metal
def test_metal_shared_time_extrema() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var ticks = List[Int64]()
    var values = List[Int32]()
    var events = List[Int64]()
    var valid = List[Bool]()
    var order = List[Int]()
    for i in range(516):
        ticks.append(Int64(i // 2))
        values.append(Int32(i % 11 - 5))
        events.append(Int64(i % 13 - 6) * 4294967297)
        valid.append(i % 5 != 0 and i < 416)
        if i < 513:
            order.append(i * 11 % 513)
    var data = DataFrame(
        [
            Series("t", Column[Int64](ticks^)).with_dtype(DataType.DATE),
            Series("x", Column[Int32](values^, valid)),
            Series("event", Column[Int64](events^, valid)).with_dtype(
                DataType.datetime("ns", "America/New_York")
            ),
        ]
    ).slice(3, 513)
    var x = col("x")
    var event = col("event")
    var fields: List[Expr] = [
        x.arg_min().alias("lo"),
        event.max().alias("latest"),
        x.sum().alias("sum"),
        event.arg_max().alias("last"),
        x.min().alias("least"),
        event.min().alias("earliest"),
        x.arg_max().alias("hi"),
        event.arg_min().alias("first"),
        x.max().alias("greatest"),
        event.count().alias("present"),
        x.null_count().alias("missing"),
        x.min().alias("least_again"),
    ]
    var shuffled = data.take(order)
    for closed in ["both", "none", "right", "left"]:
        var forward = (
            shuffled.lazy()
            .rolling("t", "129d", offset="0d", closed=closed)
            .agg(fields)
        )
        var overlap = (
            data.lazy()
            .group_by_dynamic("t", "1d", period="129d", closed=closed)
            .agg(fields)
        )
        for q in [forward^, overlap^]:
            var expected = q.collect(engine="cpu")
            for mapped in [True, False]:
                assert_true(
                    execute_time_aggregate(q, mapped)[0].equals(expected)
                )
            var got, report = q.profile(accelerator=runtime)
            assert_true(got.equals(expected))
            var end = report.height() - 1
            assert_equal(report.item(end, "result_device").string(), "metal")
            # Two reduction directions per field, one integer prefix,
            # one temporal validity scan. Repeated aliases reuse work.
            assert_equal(
                report.item(end, "gpu_completed_launches").int64(), Int64(6)
            )
            var paged, stats = q.profile(
                accelerator=MetalRuntime(memory_limit_bytes=4096)
            )
            assert_true(paged.equals(expected))
            var last = stats.height() - 1
            assert_equal(stats.item(last, "result_device").string(), "metal")
            assert_true(stats.item(last, "peak_reserved_bytes").int64() <= 4096)
            assert_true(stats.item(last, "gpu_completed_launches").int64() > 6)

    # Every window covers all rows. The earliest tied extrema must
    # survive both a partial page and a 4,096-row interval boundary.
    var n = 65536
    var wide = List[Int64](length=n, fill=0)
    var present = List[Bool](length=n, fill=True)
    present[0] = False
    wide[0] = Int64.min
    wide[1023] = Int64.max
    wide[1024] = Int64.max
    wide[4095] = Int64.min
    wide[4096] = Int64.min
    var ties = DataFrame(
        [
            Series(
                "t", Column[Int64](List[Int64](length=n, fill=1))
            ).with_dtype(DataType.DATE),
            Series("x", Column[Int64](wide^, present)),
        ]
    )
    var all_rows = (
        ties.lazy()
        .rolling("t", "1d")
        .agg(
            [
                x.min().alias("low"),
                x.arg_min().alias("first_low"),
                x.max().alias("high"),
                x.arg_max().alias("first_high"),
            ]
        )
    )
    var full, metrics = all_rows.profile(accelerator=runtime)
    var final_row = metrics.height() - 1
    assert_equal(metrics.item(final_row, "result_device").string(), "metal")
    assert_equal(
        metrics.item(final_row, "gpu_completed_launches").int64(), Int64(2)
    )
    # Sixteen distinct intervals per direction, two Int64 words each.
    assert_equal(metrics.item(final_row, "download_bytes").int64(), Int64(512))
    for i in [0, 1, 4096, n - 1]:
        assert_equal(full.item(i, "low").int64(), Int64.min)
        assert_equal(full.item(i, "first_low").uint32(), UInt32(4095))
        assert_equal(full.item(i, "high").int64(), Int64.max)
        assert_equal(full.item(i, "first_high").uint32(), UInt32(1023))
    all_rows._plan._device_memory_limit = 9265
    assert_true(execute_time_aggregate(all_rows)[0].equals(full))
    all_rows._plan._device_memory_limit = 50
    with assert_raises(contains="budget"):
        _ = execute_time_aggregate(all_rows)


# requires: metal
def test_metal_time_narrow_integers() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var ticks = List[Int64]()
    var groups = List[Int32]()
    var valid = List[Bool]()
    var flags = List[Bool]()
    for i in range(263):
        ticks.append(Int64(i // 2))
        groups.append(Int32(i % 2))
        valid.append(i % 7 != 0 and i < 245)
        flags.append(i % 3 == 0)
    var clock = Series("t", Column[Int64](ticks^)).with_dtype(DataType.DATE)
    var keys = Series("g", Column[Int32](groups^))
    var packed = Series("flag", Column[Bool](flags^, valid))
    var x = col("x")
    var fields: List[Expr] = [
        x.min().alias("least"),
        x.max().alias("greatest"),
        x.arg_min().alias("lo"),
        x.arg_max().alias("hi"),
        x.sum(min_count=3).alias("total"),
        x.mean().alias("avg"),
        x.count().alias("present"),
        col("flag").sum().alias("yes"),
    ]
    for dtype in [
        DataType.INT8,
        DataType.INT16,
        DataType.UINT8,
        DataType.UINT16,
        DataType.UINT32,
    ]:
        var limit = Int64(1) << Int64(
            dtype.bit_width() - Int(not dtype.is_unsigned())
        )
        var low = Int64(0) if dtype.is_unsigned() else -limit
        var values = List[Int64]()
        for i in range(263):
            values.append(
                low if i % 9
                == 0 else limit - 1 if i % 13
                == 0 else Int64(i % 117)
            )
        var narrow = Series("x", Column[Int64](values^, valid)).cast(dtype)
        var data = DataFrame(
            [clock.copy(), keys.copy(), packed.copy(), narrow^]
        ).slice(3, 257)
        var short = data.lazy().group_by_dynamic("t", "4d").agg(fields)
        var long = data.lazy().rolling("t", "99d", offset="0d").agg(fields)
        var grouped = data.lazy().rolling("t", "8d", group_by="g").agg(fields)
        var overlap = (
            data.lazy().group_by_dynamic("t", "1d", period="99d").agg(fields)
        )
        for q in [short^, long^, grouped^, overlap^]:
            var expected = q.collect(engine="cpu")
            assert_equal(expected.column("total").dtype(), DataType.INT64)
            assert_equal(expected.column("avg").dtype(), DataType.FLOAT64)
            assert_equal(expected.column("least").dtype(), dtype)
            assert_equal(expected.column("greatest").dtype(), dtype)
            assert_equal(expected.column("lo").dtype(), DataType.UINT32)
            for mapped in [True, False]:
                assert_true(
                    execute_time_aggregate(q, mapped)[0].equals(expected),
                    dtype.name(),
                )
            var got, report = q.profile(accelerator=runtime)
            assert_true(got.equals(expected), dtype.name())
            assert_equal(
                report.item(report.height() - 1, "result_device").string(),
                "metal",
            )
        var projected = data.lazy().select(
            x.min().rolling("t", "99d").alias("least")
        )
        assert_true(
            execute_time_aggregate(projected)[0].equals(
                projected.collect(engine="cpu")
            )
        )
        var limited = data.lazy().rolling("t", "99d").agg(fields)
        var paged, trace = limited.profile(
            accelerator=MetalRuntime(memory_limit_bytes=2048)
        )
        assert_true(paged.equals(limited.collect(engine="cpu")))
        var end = trace.height() - 1
        assert_equal(trace.item(end, "result_device").string(), "metal")
        assert_true(trace.item(end, "peak_reserved_bytes").int64() <= 2048)
        assert_true(trace.item(end, "gpu_completed_launches").int64() > 4)

    # A UInt8 value occupies one byte, not one packed Boolean bit.
    # A one-row native page fits exactly in 50 bytes without validity.
    var tiny = (
        DataFrame(
            [
                clock.slice(0, 2),
                Series("x", Column[UInt8]([128, 255])),
            ]
        )
        .lazy()
        .group_by_dynamic("t", "1d")
        .agg(x.sum().alias("total"))
    )
    tiny._plan._device_memory_limit = 50
    assert_equal(
        execute_time_aggregate(tiny)[0].item(0, "total").int64(), Int64(383)
    )
    tiny._plan._device_memory_limit = 49
    with assert_raises(contains="budget"):
        _ = execute_time_aggregate(tiny)


# requires: metal
def test_metal_time_uint64() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var x = col("x")
    var ticks = List[Int64]()
    var amounts = List[UInt64]()
    var valid = List[Bool]()
    var keys = List[Int32]()
    var sign = UInt64(1) << 63
    var pattern: List[UInt64] = [
        0,
        UInt64.max,
        sign,
        sign - 1,
        1,
        sign + 7,
        UInt64.max,
    ]
    for i in range(516):
        ticks.append(Int64(i // 2))
        keys.append(Int32(i % 2))
        amounts.append(pattern[i % 7])
        valid.append(i % 5 != 0 and i < 490)
    var frame = DataFrame(
        [
            Series("t", Column[Int64](ticks^)).with_dtype(DataType.DATE),
            Series("x", Column[UInt64](amounts^, valid)),
            Series("g", Column[Int32](keys^)),
        ]
    ).slice(3, 513)
    var fields: List[Expr] = [
        x.min().alias("least"),
        x.arg_min().alias("first_low"),
        x.max().alias("greatest"),
        x.arg_max().alias("first_high"),
        x.mean().alias("avg"),
        x.count().alias("present"),
    ]
    var direct = frame.lazy().group_by_dynamic("t", "2d").agg(fields)
    var rolling = frame.lazy().rolling("t", "135d", offset="0d").agg(fields)
    var dynamic = (
        frame.lazy().group_by_dynamic("t", "1d", period="135d").agg(fields)
    )
    var grouped = frame.lazy().rolling("t", "9d", group_by="g").agg(fields)
    for q in [direct^, rolling^, dynamic^, grouped^]:
        var expected = q.collect(engine="cpu")
        for mapped in [True, False]:
            assert_true(execute_time_aggregate(q, mapped)[0].equals(expected))
        var got, trace = q.profile(
            accelerator=MetalRuntime(memory_limit_bytes=4096)
        )
        assert_true(got.equals(expected))
        var last = trace.height() - 1
        assert_equal(trace.item(last, "result_device").string(), "metal")
        assert_true(trace.item(last, "peak_reserved_bytes").int64() <= 4096)

    # Two high-bit inputs enter separate windows. The running prefix
    # exceeds UInt64 even though each requested sum fits exactly.
    var values = List[UInt64](length=513, fill=0)
    values[0] = UInt64.max
    values[400] = sign + 123
    var data = DataFrame(
        [frame.column("t"), Series("x", Column[UInt64](values^))]
    )
    for period in ["1d", "100d"]:
        var sums = (
            data.lazy()
            .rolling("t", period)
            .agg(
                [
                    x.sum().alias("s"),
                    x.mean().alias("avg"),
                    x.sum(min_count=5).alias("masked"),
                ]
            )
        )
        var full, report = sums.profile(accelerator=runtime)
        assert_equal(
            report.item(report.height() - 1, "result_device").string(), "metal"
        )
        assert_true(full.equals(sums.collect(engine="cpu")))
        assert_equal(full.column("s").dtype(), DataType.UINT64)
        assert_equal(full.item(0, "s").uint64(), UInt64.max)
        assert_equal(full.item(400, "s").uint64(), sign + 123)
        sums._plan._device_memory_limit = 4096
        assert_true(execute_time_aggregate(sums)[0].equals(full))
    var overflow = data.lazy().rolling("t", "300d").agg(x.sum())
    with assert_raises(contains="expression sum overflow"):
        _ = overflow.collect(engine="cpu")
    with assert_raises(contains="expression sum overflow"):
        _ = overflow.collect(accelerator=runtime)
    var tiny = (
        DataFrame(
            [
                frame.column("t").slice(0, 2),
                Series("x", Column[UInt64]([UInt64.max, 1])),
            ]
        )
        .lazy()
        .rolling("t", "3d")
        .agg(x.sum())
    )
    with assert_raises(contains="expression sum overflow"):
        _ = tiny.collect(accelerator=runtime)
