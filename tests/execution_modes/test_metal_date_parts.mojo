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
        assert_true(not plan_date_part(zoned.lazy().select(dt.hour())))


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
