"""Fixed-period temporal truncate and round on Metal."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.time_buckets import execute_time_bucket, plan_time_bucket


# requires: metal
def test_metal_date_week_buckets_floor_negative_days_and_keep_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var dates = Series(
        "d",
        Column[Int64](
            [-12, -5, -4, -3, 0, 3, 4, 10],
            [True, True, True, True, True, True, True, False],
        ),
    ).with_dtype(DataType.DATE)
    var frame = DataFrame([dates^])
    for rounding in [False, True]:
        var query = frame.lazy().select(
            col("d")
            .dt()
            .round("1w") if rounding else col("d")
            .dt()
            .truncate("1w")
        )
        var plan = plan_time_bucket(query)
        assert_true(Bool(plan))
        var actual = execute_time_bucket(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("d").dtype() == DataType.DATE)


# requires: metal
def test_metal_naive_datetime_fixed_buckets_match_cpu_near_signed_boundaries() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var dtype = DataType.datetime("ms")
    var frame = DataFrame(
        [
            Series(
                "ts",
                Column[Int64](
                    [
                        -(Int64(1) << 62),
                        -900001,
                        -900000,
                        -899999,
                        -1,
                        0,
                        449999,
                        450000,
                        899999,
                        900000,
                    ],
                    [
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                    ],
                ),
            ).with_dtype(dtype)
        ]
    )
    for rounding in [False, True]:
        var query = frame.lazy().select(
            col("ts")
            .dt()
            .round("15m") if rounding else col("ts")
            .dt()
            .truncate("15m")
        )
        var plan = plan_time_bucket(query)
        assert_true(Bool(plan))
        query._plan._device_memory_limit = 100
        var actual = execute_time_bucket(query, False)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("ts").dtype() == dtype)


# requires: metal
def test_metal_temporal_buckets_accept_calendar_round_and_zoned_periods() raises:
    var date = Series("d", Column[Int64]([0, 1])).with_dtype(DataType.DATE)
    var month = (
        DataFrame([date.copy()]).lazy().select(col("d").dt().round("2mo"))
    )
    assert_true(Bool(plan_time_bucket(month)))
    var zone = DataType.datetime("us", "UTC")
    var zoned = Series("ts", Column[Int64]([0, 1])).with_dtype(zone)
    var query = DataFrame([zoned^]).lazy().select(col("ts").dt().round("1h"))
    assert_true(Bool(plan_time_bucket(query)))


# requires: metal
def test_metal_calendar_month_midnight() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    for dtype in [
        DataType.DATE,
        DataType.datetime("ms"),
        DataType.datetime("us"),
        DataType.datetime("ns"),
    ]:
        var day = Int64(1) if dtype.is_date() else dtype.per_second() * 86400
        var dates = (
            Series(
                "d",
                Column[Int64](
                    [0, -1, -31 * day, 0, 11017 * day - 1, Int64.min],
                    [True, True, True, True, True, False],
                ),
            )
            .with_dtype(dtype)
            .slice(1, 5)
        )
        var frame = DataFrame([dates^])
        var expr = col("d").dt().truncate("1mo").alias("month")
        var query = frame.lazy().select(expr)
        assert_true(Bool(plan_time_bucket(query)))
        var cpu = query.collect(engine="cpu")
        assert_true(execute_time_bucket(query, False)[0].equals(cpu))
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(cpu))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        assert_true(
            Bool(
                plan_time_bucket(
                    frame.lazy().select(col("d").dt().round("1mo"))
                )
            )
        )
    var aware = Series("d", Column[Int64]([0])).with_dtype(
        DataType.datetime("us", "UTC")
    )
    var zoned = DataFrame([aware^]).lazy().select(col("d").dt().truncate("1mo"))
    assert_true(Bool(plan_time_bucket(zoned)))


# requires: metal
def test_metal_multi_month_calendar_buckets() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    for dtype in [
        DataType.DATE,
        DataType.datetime("ms"),
        DataType.datetime("us"),
        DataType.datetime("ns"),
    ]:
        var day = Int64(1) if dtype.is_date() else dtype.per_second() * 86400
        var dates = Series(
            "d",
            Column[Int64](
                [-366 * day, -1, 0, 59 * day, 11017 * day - 1, Int64.min],
                [True, True, True, True, True, False],
            ),
        ).with_dtype(dtype)
        var frame = DataFrame([dates^])
        for interval in ["2mo", "1q", "1y", "7mo"]:
            var query = frame.lazy().select(
                col("d").dt().truncate(interval).alias("period")
            )
            assert_true(Bool(plan_time_bucket(query)))
            var expected = query.collect(engine="cpu")
            assert_true(execute_time_bucket(query, False)[0].equals(expected))
        var quarterly = frame.lazy().select(col("d").dt().truncate("1q"))
        var routed = quarterly.profile(accelerator=runtime)
        assert_true(routed[0].equals(quarterly.collect(engine="cpu")))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_calendar_bucket_underflow_replays() raises:
    from tests.support.metal_outcomes import require_metal
    from std.testing import assert_raises

    _ = require_metal()
    var dates = Series("d", Column[Int64]([Int64.min])).with_dtype(
        DataType.datetime("ns")
    )
    var query = DataFrame([dates^]).lazy().select(col("d").dt().truncate("1y"))
    assert_true(Bool(plan_time_bucket(query)))
    with assert_raises():
        _ = execute_time_bucket(query)


# requires: metal
def test_metal_calendar_round_cutoffs_limits_and_nulls() raises:
    from std.testing import assert_equal, assert_raises
    from tests.support.metal_outcomes import require_metal, same_outcome

    var runtime = require_metal()
    for dtype in [
        DataType.DATE,
        DataType.datetime("ms"),
        DataType.datetime("us"),
        DataType.datetime("ns"),
    ]:
        var day = Int64(1) if dtype.is_date() else dtype.per_second() * 86400
        # February begins 31 days after the epoch. With the CPU's
        # 14-day shift, day 17 rounds up and the preceding tick does not.
        var cut = 17 * day
        var series = (
            Series(
                "d",
                Column[Int64](
                    [
                        0,
                        cut - 1,
                        cut,
                        -14 * day - 1,
                        -14 * day,
                        11016 * day,
                        Int64.max,
                    ],
                    [True, True, True, True, True, True, False],
                ),
            )
            .with_dtype(dtype)
            .slice(1, 6)
        )
        var frame = DataFrame(
            [Series._from_chunks([series.slice(0, 2), series.slice(2, 4)])]
        )
        for interval in ["1mo", "2mo", "1q", "7mo", "1y"]:
            var q = frame.lazy().select(
                col("d").dt().round(interval).alias("rounded")
            )
            assert_true(Bool(plan_time_bucket(q)))
            var expected = q.collect(engine="cpu")
            q._plan._device_memory_limit = 100
            for mapped in [False, True]:
                var got = execute_time_bucket(q, mapped)[0].copy()
                assert_true(got.equals(expected))
                assert_true(got.column("rounded").dtype() == dtype)
                assert_true(got.item(5, "rounded").is_null())
                if interval == "1mo":
                    var ticks = got.column("rounded").with_dtype(DataType.INT64)
                    assert_equal(ticks.item(0).int64(), Int64(0))
                    assert_equal(ticks.item(1).int64(), 31 * day)
            var profile = q.profile(accelerator=runtime)
            assert_true(profile[0].equals(expected))
            assert_equal(
                profile[1]
                .item(profile[1].height() - 1, "result_device")
                .string(),
                "metal",
            )
        var extreme = Series("d", Column[Int64]([Int64.max])).with_dtype(dtype)
        var overflow = (
            DataFrame([extreme^]).lazy().select(col("d").dt().round("1mo"))
        )
        with assert_raises(contains="overflows Int64"):
            _ = execute_time_bucket(overflow)
        same_outcome(overflow)
    var stamp = Series("d", Column[Int64]([0])).with_dtype(
        DataType.datetime("ns")
    )
    var oversized = (
        DataFrame([stamp^]).lazy().select(col("d").dt().round("10000mo"))
    )
    with assert_raises(contains="overflows Int64"):
        _ = execute_time_bucket(oversized)
    same_outcome(oversized)


# requires: metal
def test_metal_zoned_buckets_match_local_time_across_windows() raises:
    from std.testing import assert_equal, assert_raises
    from tests.support.metal_outcomes import require_metal

    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    var dt = col("ts").dt()
    for unit in ["ms", "us", "ns"]:
        var rate = DataType.datetime(unit).per_second()
        var input = Series(
            "ts",
            Column[Int64](
                [
                    0,
                    1730611800 * rate,
                    1730615400 * rate,
                    1710053100 * rate,
                    1710054000 * rate,
                    -1,
                    0,
                    rate // 8,
                    4150182600 * rate,
                    Int64.min,
                ],
                [True, True, True, True, True, True, True, True, True, False],
            ),
        ).slice(1, 9)
        for name in [
            "America/New_York",
            "Australia/Lord_Howe",
            "+05:45",
            "UTC",
        ]:
            var dtype = DataType.datetime(unit, name)
            var stamps = input.with_dtype(dtype)
            var frame = DataFrame(
                [Series._from_chunks([stamps.slice(0, 3), stamps.slice(3, 6)])]
            )
            for every in ["250ms", "1h", "1d", "1w", "1mo", "1q", "1y"]:
                for rounded in [False, True]:
                    var expr = dt.round(every) if rounded else dt.truncate(
                        every
                    )
                    var q = frame.lazy().select(expr.alias("bucket"))
                    assert_true(Bool(plan_time_bucket(q)))
                    var expected = q.collect(engine="cpu")
                    var got = execute_time_bucket(q, rounded)[0].copy()
                    assert_true(
                        got.equals(expected), name + " " + unit + " " + every
                    )
                    assert_equal(got.column("bucket").dtype(), dtype)
                    assert_true(got.item(8, "bucket").is_null())
                    if every == "1h" and name == "America/New_York":
                        var ticks = got.column("bucket").with_dtype(
                            DataType.INT64
                        )
                        if rounded:
                            # Rounding 01:45 into the spring gap uses the later saving.
                            assert_equal(
                                ticks.item(2).int64(), 1710050400 * rate
                            )
                        else:
                            # Keep both copies of 01:00 when the clocks go back.
                            assert_equal(
                                ticks.item(0).int64(), 1730610000 * rate
                            )
                            assert_equal(
                                ticks.item(1).int64(), 1730613600 * rate
                            )
            var daily = frame.lazy().select(dt.truncate("1d"))
            var accepted = plan_time_bucket(daily)
            var plan = accepted.take()
            var charge = 16 * len(plan.zone.value().table)
            var routed = daily.profile(
                accelerator=MetalRuntime(memory_limit_bytes=charge + 66)
            )
            assert_true(routed[0].equals(daily.collect(engine="cpu")))
            ref report = routed[1]
            var last = report.height() - 1
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(
                report.item(last, "gpu_completed_launches").int64() >= 5
            )
            assert_true(
                report.item(last, "peak_reserved_bytes").int64()
                <= Int64(charge + 66)
            )
            daily._plan._device_memory_limit = charge
            with assert_raises(contains="memory budget"):
                _ = execute_time_bucket(daily)
            var empty = frame.clear().lazy().select(dt.round("1mo"))
            assert_true(
                execute_time_bucket(empty)[0].equals(
                    empty.collect(engine="cpu")
                )
            )
            for too_long in ["13mo", "367d"]:
                assert_false(
                    Bool(
                        plan_time_bucket(
                            frame.lazy().select(dt.round(too_long))
                        )
                    )
                )
    var extreme = Series("ts", Column[Int64]([Int64.max])).with_dtype(
        DataType.datetime("ns", "UTC")
    )
    var outside = DataFrame([extreme^]).lazy().select(dt.truncate("1d"))
    assert_false(Bool(plan_time_bucket(outside)))
