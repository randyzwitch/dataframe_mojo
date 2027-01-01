# contract-group: execution.backends
from dataframe.execution_observation import DeviceObservation
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.date_parts import execute_date_part, plan_date_part


# requires: metal
def test_metal_date_parts_direct_select_leap_negative_null_and_slice() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var dates = (
        Series(
            "d",
            Column[Int64](
                [11016, -1, 0, 11016, 11016, -719528, -719529],
                [True, True, True, True, False, True, True],
            ),
        )
        .with_dtype(DataType.DATE)
        .slice(1, 6)
    )
    var frame = DataFrame([dates^])
    var year_query = frame.lazy().select(
        col("d").dt().year().alias("calendar_year")
    )
    var month_query = frame.lazy().select(
        col("d").dt().month().alias("calendar_month")
    )
    var day_query = frame.lazy().select(
        col("d").dt().day().alias("calendar_day")
    )
    var routed = year_query.profile(accelerator=require_metal())
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var year_plan = plan_date_part(year_query)
    var month_plan = plan_date_part(month_query)
    var day_plan = plan_date_part(day_query)
    assert_true(Bool(year_plan))
    assert_true(Bool(month_plan))
    assert_true(Bool(day_plan))
    var obs = ArcPointer(DeviceObservation())
    year_query._plan._device_observation = obs
    var year = execute_date_part(year_query)[0].copy()
    assert_true(obs[].completed_launches.load() > 0)
    var month = execute_date_part(month_query, False)[0].copy()
    var day = execute_date_part(day_query)[0].copy()
    assert_true(year.equals(year_query.collect(engine="cpu")))
    assert_true(month.equals(month_query.collect(engine="cpu")))
    assert_true(day.equals(day_query.collect(engine="cpu")))
    assert_equal(year.item(0, "calendar_year").int64(), Int64(1969))
    assert_equal(year.item(1, "calendar_year").int64(), Int64(1970))
    assert_equal(year.item(2, "calendar_year").int64(), Int64(2000))
    assert_true(year.item(3, "calendar_year").is_null())
    assert_equal(year.item(4, "calendar_year").int64(), Int64(0))
    assert_equal(year.item(5, "calendar_year").int64(), Int64(-1))
    assert_equal(month.item(2, "calendar_month").int64(), Int64(2))
    assert_true(month.item(3, "calendar_month").is_null())
    assert_equal(day.item(2, "calendar_day").int64(), Int64(29))
    assert_true(day.item(3, "calendar_day").is_null())


# requires: metal
def test_metal_date_parts_checks_device_budget_before_launch() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [Series("d", Column[Int64]([0, 11016])).with_dtype(DataType.DATE)]
    )
    var query = frame.lazy().select(col("d").dt().year().alias("y"))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_date_part(query)


# requires: metal
def test_metal_naive_datetime_fields_negative_and_fractional_seconds() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    for unit in ["ms", "us", "ns"]:
        var dtype = DataType.datetime(unit)
        var rate = dtype.per_second()
        var values = Series("t", Column[Int64]([-1, rate * 3661])).with_dtype(
            dtype
        )
        var frame = DataFrame([values.copy()])
        var dt = col("t").dt()
        var exprs = [
            dt.year(),
            dt.month(),
            dt.day(),
            dt.quarter(),
            dt.weekday(),
            dt.hour(),
            dt.minute(),
            dt.second(),
        ]
        var before: List[Int64] = [1969, 12, 31, 4, 3, 23, 59, 59]
        var after: List[Int64] = [1970, 1, 1, 1, 4, 1, 1, 1]
        for i in range(len(exprs)):
            var q = frame.lazy().select(exprs[i])
            var actual = execute_date_part(q)[0].copy()
            assert_equal(actual.item(0, "t").int64(), before[i])
            assert_equal(actual.item(1, "t").int64(), after[i])
            assert_true(actual.equals(q.collect(engine="cpu")))
        var zoned = DataFrame(
            [values.with_dtype(DataType.datetime(unit, "UTC"))]
        )
        var utc = zoned.lazy().select(dt.hour())
        assert_true(Bool(plan_date_part(utc)))
        assert_true(execute_date_part(utc)[0].equals(utc.collect(engine="cpu")))


# requires: metal
def test_metal_extended_calendar_iso_and_clock_fields() raises:
    from dataframe.time.calendar import days_from_civil
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var days = Series(
        "t",
        Column[Int64](
            [
                0,
                days_from_civil(2000, 2, 29),
                days_from_civil(2021, 1, 1),
                days_from_civil(2019, 12, 30),
                days_from_civil(1900, 2, 28),
                0,
            ],
            [True, True, True, True, True, False],
        ),
    ).with_dtype(DataType.DATE)
    var frame = DataFrame([days.slice(1, 5)])
    var dt = col("t").dt()
    var fields = [
        dt.week(),
        dt.iso_year(),
        dt.century(),
        dt.millennium(),
        dt.days_in_month(),
        dt.ordinal_day(),
    ]
    var answers: List[List[Int64]] = [
        [9, 53, 1, 9],
        [2000, 2020, 2020, 1900],
        [20, 21, 21, 19],
        [2, 3, 3, 2],
        [29, 31, 31, 28],
        [60, 1, 364, 59],
    ]
    for i in range(len(fields)):
        var q = frame.lazy().select(fields[i].alias("value"))
        var actual = execute_date_part(q)[0].copy()
        for j in range(4):
            assert_equal(actual.item(j, "value").int64(), answers[i][j])
        assert_true(actual.item(4, "value").is_null())
        assert_true(q.collect(engine="cpu").equals(actual))
    var leap = frame.lazy().select(dt.is_leap_year())
    var actual = execute_date_part(leap, False)[0].copy()
    assert_true(
        actual.equals(
            DataFrame(
                [
                    Series(
                        "t",
                        Column[Bool](
                            [True, False, False, False, False],
                            [True, True, True, True, False],
                        ),
                    )
                ]
            )
        )
    )
    assert_true(actual.equals(leap.collect(engine="cpu")))
    for unit in ["ms", "us", "ns"]:
        var dtype = DataType.datetime(unit)
        var rate = dtype.per_second()
        var ticks = Series("t", Column[Int64]([-1, 0, rate + 1])).with_dtype(
            dtype
        )
        var times = DataFrame([ticks.copy()])
        var nanos = Int64(1000000000) // rate
        var exprs = [
            dt.millisecond(),
            dt.microsecond(),
            dt.nanosecond(),
            dt.date(),
            dt.time(),
        ]
        var expected = Int64(1000000000) - nanos
        var before: List[Int64] = [
            expected // 1000000,
            expected // 1000,
            expected,
            -1,
            Int64(86400000000000) - nanos,
        ]
        for i in range(len(exprs)):
            var q = times.lazy().select(exprs[i])
            var result = execute_date_part(q)[0].copy()
            var kind = (
                DataType.DATE if i
                == 3 else DataType.TIME if i
                == 4 else DataType.INT64
            )
            assert_true(result.column("t").dtype() == kind)
            assert_equal(
                result.column("t").with_dtype(DataType.INT64).int64().value(0),
                before[i],
            )
            assert_true(result.equals(q.collect(engine="cpu")))
            var empty = times.clear()
            var zero = execute_date_part(empty.lazy().select(exprs[i]))
            assert_true(zero[0].column("t").dtype() == kind)
    var clock = DataFrame(
        [Series("t", Column[Int64]([123456789])).with_dtype(DataType.TIME)]
    )
    var micro = clock.lazy().select(dt.microsecond())
    assert_equal(
        execute_date_part(micro)[0].item(0, "t").int64(), Int64(123456)
    )
    assert_true(not plan_date_part(clock.lazy().select(dt.week())))
    assert_true(not plan_date_part(frame.lazy().select(dt.date())))


# requires: metal
def test_metal_duration_totals_all_units_negative_rounding_nulls_and_slice() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var valid: List[Bool] = [True, True, False, True, True]
    var dt = col("d").dt()
    for unit in ["ms", "us", "ns"]:
        var dtype = DataType.duration(unit)
        var source = Series(
            "d",
            Column[Int64]([1, -1, -1501, 1501, -1001], valid.copy()),
        ).with_dtype(dtype)
        var frame = DataFrame([source^])
        for sliced in [False, True]:
            var selected = frame.copy() if not sliced else frame.slice(1, 4)
            var exprs = [
                dt.total_days(),
                dt.total_hours(),
                dt.total_minutes(),
                dt.total_seconds(),
                dt.total_milliseconds(),
                dt.total_microseconds(),
                dt.total_nanoseconds(),
            ]
            for expr in exprs:
                var query = selected.lazy().select(expr.alias("d"))
                assert_true(Bool(plan_date_part(query)))
                var actual = execute_date_part(query, sliced)[0].copy()
                assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_duration_total_nanoseconds_extreme_ticks() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("d", Column[Int64]([Int64.max, Int64.min])).with_dtype(
                DataType.duration("ms")
            )
        ]
    )
    var query = frame.lazy().select(col("d").dt().total_nanoseconds())
    assert_true(Bool(plan_date_part(query)))
    var result = execute_date_part(query, False)[0].copy()
    assert_true(result.equals(query.collect(engine="cpu")))
    assert_equal(result.item(0, "d").int64(), Int64(-1000000))
    assert_equal(result.item(1, "d").int64(), Int64(0))
    assert_true(
        not plan_date_part(
            frame.lazy().select(col("d").dt().total("fortnights"))
        )
    )
    assert_true(not plan_date_part(frame.lazy().select(col("d").dt().week())))


# requires: metal
def test_metal_month_edges_preserve_date_and_datetime_time() raises:
    from dataframe.time.calendar import days_from_civil
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var date_days: List[Int64] = [
        days_from_civil(2024, 2, 29),
        days_from_civil(1900, 2, 28),
        -1,
        0,
    ]
    var date_col = Series(
        "d", Column[Int64](date_days^, [True, True, True, False])
    ).with_dtype(DataType.DATE)
    var date_frame = DataFrame([date_col^])
    var date_start = date_frame.lazy().select(col("d").dt().month_start())
    var date_end = date_frame.lazy().select(col("d").dt().month_end())
    var actual_start = execute_date_part(date_start)[0].copy()
    var actual_end = execute_date_part(date_end)[0].copy()
    assert_true(actual_start.equals(date_start.collect(engine="cpu")))
    assert_true(actual_end.equals(date_end.collect(engine="cpu")))
    assert_true(actual_start.column("d").dtype() == DataType.DATE)
    assert_true(actual_end.column("d").dtype() == DataType.DATE)
    assert_equal(
        actual_start.column("d").with_dtype(DataType.INT64).int64().value(0),
        days_from_civil(2024, 2, 1),
    )
    assert_equal(
        actual_end.column("d").with_dtype(DataType.INT64).int64().value(0),
        days_from_civil(2024, 2, 29),
    )
    assert_true(actual_start.item(3, "d").is_null())
    assert_true(actual_end.item(3, "d").is_null())

    for unit in ["ms", "us", "ns"]:
        var dtype = DataType.datetime(unit)
        var per_day = dtype.per_second() * 86400
        var wall = (
            dtype.per_second() * 12 * 3600
            + dtype.per_second() * 34 * 60
            + 56 * dtype.per_second()
            + dtype.per_second() // 2
        )
        var ticks: List[Int64] = [
            -1,
            days_from_civil(2000, 2, 29) * per_day + wall,
            days_from_civil(1900, 2, 28) * per_day + wall,
            0,
        ]
        var source = Series(
            "t", Column[Int64](ticks^, [True, True, True, False])
        ).with_dtype(dtype)
        var frame = DataFrame([source^])
        var start_query = frame.lazy().select(col("t").dt().month_start())
        var end_query = frame.lazy().select(col("t").dt().month_end())
        var start = execute_date_part(start_query)[0].copy()
        var end = execute_date_part(end_query)[0].copy()
        assert_true(start.equals(start_query.collect(engine="cpu")))
        assert_true(end.equals(end_query.collect(engine="cpu")))
        assert_true(start.column("t").dtype() == dtype)
        assert_true(end.column("t").dtype() == dtype)
        assert_equal(
            start.column("t").with_dtype(DataType.INT64).int64().value(0),
            days_from_civil(1969, 12, 1) * per_day + per_day - 1,
        )
        assert_equal(
            end.column("t").with_dtype(DataType.INT64).int64().value(0),
            days_from_civil(1969, 12, 31) * per_day + per_day - 1,
        )
        assert_equal(
            start.column("t").with_dtype(DataType.INT64).int64().value(1),
            days_from_civil(2000, 2, 1) * per_day + wall,
        )
        assert_equal(
            end.column("t").with_dtype(DataType.INT64).int64().value(1),
            days_from_civil(2000, 2, 29) * per_day + wall,
        )
        assert_true(start.item(3, "t").is_null())
        assert_true(end.item(3, "t").is_null())

        var empty = frame.slice(0, 0)
        var empty_q = empty.lazy().select(col("t").dt().month_end())
        assert_true(execute_date_part(empty_q)[0].column("t").dtype() == dtype)
    var zoned = DataFrame(
        [
            Series("t", Column[Int64]([0])).with_dtype(
                DataType.datetime("ms", "UTC")
            )
        ]
    )
    assert_true(
        Bool(plan_date_part(zoned.lazy().select(col("t").dt().month_start())))
    )

    var extremes = DataFrame(
        [
            Series("t", Column[Int64]([Int64.min, Int64.max])).with_dtype(
                DataType.datetime("ns")
            )
        ]
    )
    for expr in [col("t").dt().month_start(), col("t").dt().month_end()]:
        var q = extremes.lazy().select(expr)
        with assert_raises(contains="overflows Int64"):
            _ = execute_date_part(q)
        with assert_raises(contains="overflows Int64"):
            _ = q.collect(engine="cpu")


# requires: metal
def test_metal_epoch_timestamp_match_cpu() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var source = Series(
        "t",
        Column[Int64](
            [-1, 0, 1, -1001, 1500, 0], [True, True, True, True, True, False]
        ),
    ).with_dtype(DataType.datetime("ms", "+05:30"))
    var frame = DataFrame([source^])
    var dt = col("t").dt()
    var expressions = [
        dt.epoch("d").alias("days"),
        dt.epoch("s").alias("seconds"),
        dt.epoch("ms").alias("milliseconds"),
        dt.epoch("us").alias("microseconds"),
        dt.epoch("ns").alias("nanoseconds"),
        dt.timestamp("ms").alias("timestamp_ms"),
        dt.timestamp("ns").alias("timestamp_ns"),
    ]
    for i in range(len(expressions)):
        var query = frame.lazy().select(expressions[i])
        var plan = plan_date_part(query)
        assert_true(Bool(plan))
        var actual = execute_date_part(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
    var seconds = execute_date_part(
        frame.lazy().select(dt.epoch("s").alias("seconds"))
    )[0].copy()
    assert_equal(seconds.item(0, "seconds").int64(), Int64(-1))
    assert_equal(seconds.item(3, "seconds").int64(), Int64(-2))
    var days = execute_date_part(
        frame.lazy().select(dt.epoch("d").alias("days"))
    )[0].copy()
    assert_equal(days.item(0, "days").int64(), Int64(-1))
    assert_true(seconds.item(5, "seconds").is_null())
    # Retagging changes metadata only and stays on the host.
    assert_true(
        not plan_date_part(frame.lazy().select(dt.with_time_unit("us")))
    )
    assert_true(not plan_date_part(frame.lazy().select(dt.timestamp("s"))))

    var dates = Series(
        "d", Column[Int64]([-1, 0, 1, 0], [True, True, True, False])
    ).with_dtype(DataType.DATE)
    var date_frame = DataFrame([dates^])
    for unit in ["d", "s", "ms", "us", "ns"]:
        var query = date_frame.lazy().select(
            col("d").dt().epoch(unit).alias("epoch")
        )
        var actual = execute_date_part(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_equal(
            actual.item(0, "epoch").int64(),
            Int64(-1) if unit
            == "d" else Int64(-86400) if unit
            == "s" else Int64(-86400000) if unit
            == "ms" else Int64(-86400000000) if unit
            == "us" else Int64(-86400000000000),
        )


# requires: metal
def test_metal_epoch_reports_checked_scale_overflow() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = Series(
        "t", Column[Int64]([Int64.max, 0], [True, False])
    ).with_dtype(DataType.datetime("ms"))
    var query = DataFrame([values^]).lazy().select(col("t").dt().epoch("ns"))
    with assert_raises(contains="overflow"):
        _ = execute_date_part(query)


# requires: metal
def test_metal_date_replace_literal() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe import lit

    var frame = DataFrame(
        [
            Series(
                "d", Column[Int64]([11016, -1, 0], [True, True, False])
            ).with_dtype(DataType.DATE)
        ]
    )
    var query = frame.lazy().select(
        col("d").dt().replace(year=lit(Int64(2024))).alias("updated")
    )
    var expected = query.collect(engine="cpu")
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    assert_true(routed[1].item(routed[1].height() - 1, "result_used").bool())
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(execute_date_part(query)[0].equals(expected))
    var invalid = frame.lazy().select(
        col("d").dt().replace(year=lit(Int64(1900)))
    )
    with assert_raises():
        _ = execute_date_part(invalid)
    with assert_raises():
        _ = invalid.collect(engine="cpu")
    assert_true(
        not Bool(
            plan_date_part(
                frame.lazy().select(col("d").dt().replace(month=lit(Int64(13))))
            )
        )
    )
    assert_true(
        not Bool(
            plan_date_part(
                frame.lazy().select(col("d").dt().replace(day=col("d")))
            )
        )
    )


# requires: metal
def test_metal_fixed_offset_localization() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    for unit in ["ms", "us", "ns"]:
        var stamps = (
            Series("t", Column[Int64]([9, -1, 0, 1], [True, True, False, True]))
            .with_dtype(DataType.datetime(unit))
            .slice(1, 3)
        )
        var frame = DataFrame([stamps.copy()])
        for zone in ["+05:30", "-03:45"]:
            var expr = col("t").dt().replace_time_zone(zone).alias("local")
            var query = frame.lazy().select(expr)
            assert_true(Bool(plan_date_part(query)))
            var cpu = query.collect(engine="cpu")
            assert_true(execute_date_part(query)[0].equals(cpu))
            var routed = query.profile(accelerator=require_metal())
            assert_true(routed[0].equals(cpu))
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
            var empty = DataFrame([stamps.slice(0, 0)]).lazy().select(expr)
            assert_true(
                execute_date_part(empty)[0].equals(empty.collect(engine="cpu"))
            )
            var aware = DataFrame(
                [stamps.with_dtype(DataType.datetime(unit, zone))]
            )
            assert_true(not Bool(plan_date_part(aware.lazy().select(expr))))
            var edge = Int64.min if zone == "+05:30" else Int64.max
            var extreme = DataFrame(
                [
                    Series("t", Column[Int64]([edge])).with_dtype(
                        DataType.datetime(unit)
                    )
                ]
            )
            assert_true(not Bool(plan_date_part(extreme.lazy().select(expr))))
        for name in ["Not/A_Zone", "UTC", "", "+25:00"]:
            assert_true(
                not Bool(
                    plan_date_part(
                        frame.lazy().select(
                            col("t").dt().replace_time_zone(name)
                        )
                    )
                )
            )


# requires: metal
def test_metal_wall_clock_gaps_folds_and_future_rules() raises:
    from dataframe.time.calendar import days_from_civil
    from tests.support.metal_outcomes import require_metal, same_outcome

    var runtime = require_metal()
    var x = col("t").dt()
    for unit in ["ms", "us", "ns"]:
        var dtype = DataType.datetime(unit)
        var rate = dtype.per_second()
        var ticks = List[Int64]()
        var valid = List[Bool]()
        ticks.append(42)
        valid.append(True)
        for day in [
            days_from_civil(1883, 11, 18),
            days_from_civil(1969, 12, 31),
            days_from_civil(2011, 12, 30),
            days_from_civil(2024, 3, 10),
            days_from_civil(2024, 11, 3),
            days_from_civil(2048, 3, 8),
            days_from_civil(2048, 11, 1),
            days_from_civil(2100, 3, 14),
        ]:
            for seconds in [
                -1,
                0,
                3599,
                3600,
                5400,
                7199,
                7200,
                9000,
                10799,
                10800,
                43200,
                86399,
            ]:
                ticks.append((day * 86400 + Int64(seconds)) * rate + rate - 1)
                valid.append(True)
        ticks.append(Int64.min)
        valid.append(False)
        var count = len(ticks) - 1
        var t = (
            Series("t", Column[Int64](ticks^, valid))
            .with_dtype(dtype)
            .slice(1, count)
        )
        var frame = DataFrame([t.copy()])
        for name in [
            "America/New_York",
            "Australia/Lord_Howe",
            "Pacific/Apia",
            "Asia/Kathmandu",
            "Europe/London",
        ]:
            for fold in ["earliest", "latest", "null"]:
                var query = frame.lazy().select(
                    x.replace_time_zone(name, fold, "null").alias("utc")
                )
                assert_true(Bool(plan_date_part(query)))
                var want = query.collect(engine="cpu")
                var observed = ArcPointer(DeviceObservation())
                query._plan._device_observation = observed
                var got = execute_date_part(query, fold == "latest")[0].copy()
                assert_true(got.equals(want), name)
                assert_true(observed[].completed_launches.load() > 0)
                assert_equal(observed[].download_bytes.load(), Int64(count * 8))
                var peak = Int(observed[].peak_reserved_bytes.load())
                query._plan._device_memory_limit = peak - 1
                with assert_raises(contains="memory budget"):
                    _ = execute_date_part(query, fold == "latest")
                query._plan._device_memory_limit = peak
                assert_true(
                    execute_date_part(query, fold == "latest")[0].equals(want)
                )
        var routed = frame.lazy().select(
            x.replace_time_zone("America/New_York", "latest", "null")
        )
        var profile = routed.profile(accelerator=runtime)
        assert_true(profile[0].equals(routed.collect(engine="cpu")))
        var last = profile[1].height() - 1
        assert_equal(profile[1].item(last, "result_device").string(), "metal")
        assert_true(profile[1].item(last, "gpu_completed_launches").int64() > 0)
        for policies in [
            x.replace_time_zone("America/New_York"),
            x.replace_time_zone("America/New_York", "raise", "null"),
        ]:
            same_outcome(frame.lazy().select(policies))
        var extreme = DataFrame(
            [Series("t", Column[Int64]([Int64.max])).with_dtype(dtype)]
        )
        assert_true(
            not Bool(
                plan_date_part(
                    extreme.lazy().select(
                        x.replace_time_zone("America/New_York")
                    )
                )
            )
        )
        var already = DataFrame([t.with_dtype(dtype.with_time_zone("UTC"))])
        var from_utc = already.lazy().select(
            x.replace_time_zone("America/New_York", "earliest", "null")
        )
        assert_true(Bool(plan_date_part(from_utc)))
        assert_true(
            execute_date_part(from_utc)[0].equals(
                from_utc.collect(engine="cpu")
            )
        )


# requires: metal
def test_metal_reinterpret_zoned_instants_and_drop_zone() raises:
    from tests.support.metal_outcomes import require_metal, same_outcome

    var runtime = require_metal()
    var x = col("t").dt()
    for unit in ["ms", "us", "ns"]:
        var rate = DataType.datetime(unit).per_second()
        var values = List[Int64]()
        var valid = List[Bool]()
        # Include both occurrences of 01:30 in New York, a missing wall
        # time when read from UTC, subsecond tails, and future rules.
        for sec in [
            -2208988800,
            -1,
            0,
            1710037800,
            1710054000,
            1730597400,
            1730611800,
            1730613600,
            1730615400,
            4150182600,
        ]:
            for delta in [-1, 0, 1]:
                values.append(Int64(sec) * rate + Int64(delta))
                valid.append(True)
        values.append(Int64.min)
        valid.append(False)
        var t = Series("t", Column[Int64](values^, valid)).slice(
            1, len(valid) - 1
        )
        for original in [
            "America/New_York",
            "Pacific/Apia",
            "Australia/Lord_Howe",
            "+05:30",
            "UTC",
        ]:
            var frame = DataFrame(
                [t.with_dtype(DataType.datetime(unit, original))]
            )
            for name in [
                "America/New_York",
                "Australia/Lord_Howe",
                "-03:45",
                "UTC",
                "",
            ]:
                if original == "UTC" and name in ["UTC", ""]:
                    continue
                for fold in ["earliest", "latest", "null"]:
                    var query = frame.lazy().select(
                        x.replace_time_zone(name, fold, "null").alias("result")
                    )
                    assert_true(Bool(plan_date_part(query)))
                    var want = query.collect(engine="cpu")
                    var got = execute_date_part(query, fold == "latest")[
                        0
                    ].copy()
                    assert_true(got.equals(want), original + " -> " + name)
                    assert_equal(got.column("result").dtype().time_zone(), name)
            if original == "UTC" or original == "America/New_York":
                same_outcome(
                    frame.lazy().select(x.replace_time_zone("America/New_York"))
                )
        var ny = DataFrame(
            [t.with_dtype(DataType.datetime(unit, "America/New_York"))]
        )
        var drop = ny.lazy().select(x.replace_time_zone("").alias("local"))
        var result = drop.profile(accelerator=runtime)
        assert_true(result[0].equals(drop.collect(engine="cpu")))
        var last = result[1].height() - 1
        assert_equal(result[1].item(last, "result_device").string(), "metal")
        assert_equal(
            result[1].item(last, "gpu_completed_launches").int64(), Int64(1)
        )
        drop._plan._device_memory_limit = 1
        with assert_raises(contains="memory budget"):
            _ = execute_date_part(drop)
        assert_true(drop.collect(accelerator=runtime).equals(result[0]))
        drop._plan._device_memory_limit = -1
        assert_true(execute_date_part(drop)[0].equals(result[0]))


# requires: metal
def test_metal_zoned_date_fields_across_transitions() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var dt = col("t").dt()
    var fields = [
        dt.year(),
        dt.month(),
        dt.day(),
        dt.quarter(),
        dt.weekday(),
        dt.hour(),
        dt.minute(),
        dt.second(),
        dt.millisecond(),
        dt.microsecond(),
        dt.nanosecond(),
        dt.date(),
        dt.time(),
        dt.week(),
        dt.iso_year(),
        dt.ordinal_day(),
        dt.days_in_month(),
        dt.is_leap_year(),
        dt.century(),
        dt.millennium(),
        dt.month_start(),
        dt.month_end(),
    ]
    for unit in ["ms", "us", "ns"]:
        var rate = DataType.datetime(unit).per_second()
        var ticks = List[Int64]()
        var valid = List[Bool]()
        ticks.append(0)
        valid.append(True)
        # Include the last tick before the spring jump, both occurrences
        # of 01:30 in autumn, and a date beyond stored TZif transitions.
        for second in [
            -1,
            0,
            1710054000,
            1730611800,
            1730613600,
            1730615400,
            4150182600,
        ]:
            for delta in [-1, 0, 1]:
                ticks.append(Int64(second) * rate + Int64(delta))
                valid.append(True)
        ticks.append(Int64.min)
        valid.append(False)
        var series = Series("t", Column[Int64](ticks^, valid^)).slice(1, 22)
        for zone in [
            "America/New_York",
            "Australia/Lord_Howe",
            "+05:45",
            "UTC",
        ]:
            var frame = DataFrame(
                [series.with_dtype(DataType.datetime(unit, zone))]
            )
            for i in range(len(fields)):
                var query = frame.lazy().select(fields[i].alias("part"))
                assert_true(Bool(plan_date_part(query)))
                var result = execute_date_part(query, i % 2 == 0)[0].copy()
                var oracle = query.collect(engine="cpu")
                assert_true(
                    result.equals(oracle), zone + " " + unit + " " + String(i)
                )
                assert_equal(
                    result.column("part").dtype(), oracle.column("part").dtype()
                )
                assert_true(result.item(21, "part").is_null())
            if zone == "America/New_York":
                var hour = frame.lazy().select(dt.hour().alias("h"))
                var profile = hour.profile(accelerator=runtime)
                var last = profile[1].height() - 1
                assert_equal(
                    profile[1].item(last, "result_device").string(), "metal"
                )
                assert_equal(
                    profile[1].item(last, "gpu_completed_launches").int64(),
                    Int64(1),
                )
                # UTC midnight on Jan 1, 1970 was still Dec 31 in New York.
                var year = execute_date_part(frame.lazy().select(dt.year()))[
                    0
                ].copy()
                assert_equal(year.item(4, "t").int64(), Int64(1969))
                for j in [6, 10, 16]:
                    assert_equal(profile[0].item(j, "h").int64(), Int64(1))
                assert_equal(profile[0].item(7, "h").int64(), Int64(3))
                hour._plan._device_memory_limit = 1
                with assert_raises(contains="memory budget"):
                    _ = execute_date_part(hour)
                assert_true(
                    hour.collect(accelerator=runtime).equals(profile[0])
                )
            var empty = frame.clear().lazy().select(dt.date())
            assert_true(
                execute_date_part(empty)[0].equals(empty.collect(engine="cpu"))
            )
    for outside in [Int64.min, Int64.max]:
        var extreme = Series("t", Column[Int64]([outside])).with_dtype(
            DataType.datetime("ns", "America/New_York")
        )
        assert_true(
            not plan_date_part(DataFrame([extreme^]).lazy().select(dt.hour()))
        )


# requires: metal
def test_metal_zoned_month_boundaries_resolve_gaps_and_folds() raises:
    from tests.support.metal_outcomes import require_metal, same_outcome

    var runtime = require_metal()
    var dt = col("t").dt()
    # UTC seconds, with a nonzero fraction added below. Both occurrences
    # of Nov 1 01:30 are preserved. Nov 8 realigns to standard time.
    # Berlin's missing 02:30 uses the later saving (original in winter).
    # Lord Howe's missing 02:15 advances by its original half-hour saving.
    var inputs: List[Int64] = [
        1604208600,
        1604212200,
        1604817000,
        1710466200,
        1696432500,
    ]
    var expected: List[Int64] = [
        1604208600,
        1604212200,
        1604212200,
        1711845000,
        1696088700,
    ]
    for unit in ["ms", "us", "ns"]:
        for i in range(len(inputs)):
            var name = String("America/New_York")
            if i == 3:
                name = "Europe/Berlin"
            elif i == 4:
                name = "Australia/Lord_Howe"
            var dtype = DataType.datetime(unit, name)
            var rate = dtype.per_second()
            var series = Series(
                "t", Column[Int64]([inputs[i] * rate + 123])
            ).with_dtype(dtype)
            var frame = DataFrame([series^])
            var query = frame.lazy().select(
                (dt.month_end() if i == 3 else dt.month_start()).alias("d")
            )
            var result = execute_date_part(query)[0].copy()
            assert_true(result.equals(query.collect(engine="cpu")))
            assert_equal(result.column("d").dtype(), dtype)
            assert_equal(
                result.column("d").with_dtype(DataType.INT64).int64().value(0),
                expected[i] * rate + 123,
            )
            var profile = query.profile(accelerator=runtime)
            assert_equal(
                profile[1]
                .item(profile[1].height() - 1, "result_device")
                .string(),
                "metal",
            )
            query._plan._device_memory_limit = 1
            with assert_raises(contains="memory budget"):
                _ = execute_date_part(query)
    # Kiritimati skipped Dec 31, 1994. An hour's probe still lands
    # inside the gap, so the CPU adjudicates the localization error.
    var skipped = Series("t", Column[Int64]([787960800000])).with_dtype(
        DataType.datetime("ms", "Pacific/Kiritimati")
    )
    var gap = DataFrame([skipped^]).lazy().select(dt.month_end())
    with assert_raises(contains="could not localize"):
        _ = execute_date_part(gap)
    same_outcome(gap)
