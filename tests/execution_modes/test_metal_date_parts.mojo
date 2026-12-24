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
