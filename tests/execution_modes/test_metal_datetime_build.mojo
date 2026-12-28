"""Direct Metal datetime construction from Int32 fields and defaults."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_equal, assert_raises
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, Series, col, datetime
from dataframe_metal.date_build import execute_date_build, plan_date_build

# requires: metal
def test_metal_datetime_build_units_defaults_nulls_and_placement() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("y", Column[Int32]([1970, 1969, 2024])),
            Series("m", Column[Int32]([1, 12, 2])),
            Series("d", Column[Int32]([2, 31, 29])),
            Series("h", Column[Int32]([12, 23, 0])),
            Series("minute", Column[Int32]([30, 59, 0])),
            Series("second", Column[Int32]([1, 59, 0])),
            Series(
                "us", Column[Int32]([500001, 999999, 0], [True, True, False])
            ),
        ]
    )
    var answers: List[List[Int64]] = [
        [131401500, -1, 0],
        [131401500001, -1, 0],
        [131401500001000, -1000, 0],
    ]
    var units: List[String] = ["ms", "us", "ns"]
    for i in range(3):
        var query = frame.lazy().select(
            datetime(
                col("y"),
                col("m"),
                col("d"),
                col("h"),
                col("minute"),
                col("second"),
                col("us"),
                time_unit=units[i],
            )
        )
        assert_true(Bool(plan_date_build(query)))
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        var actual = execute_date_build(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(
            actual.column("datetime").dtype() == DataType.datetime(units[i])
        )
        assert_equal(actual.item(0, "datetime").to_physical(), answers[i][0])
        assert_equal(actual.item(1, "datetime").to_physical(), answers[i][1])
        assert_true(actual.item(2, "datetime").is_null())
        assert_true(obs[].completed_launches.load() > 0)
        var report_run = query.profile(accelerator=runtime)
        ref report = report_run[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
    var defaulted = frame.lazy().select(
        datetime(col("y"), col("m"), col("d"), hour=col("h"))
    )
    assert_true(Bool(plan_date_build(defaulted)))
    assert_true(
        execute_date_build(defaulted)[0].equals(defaulted.collect(engine="cpu"))
    )
    var zoned = frame.lazy().select(
        datetime(col("y"), col("m"), col("d"), time_zone="UTC")
    )
    assert_false(Bool(plan_date_build(zoned)))


# requires: metal
def test_metal_datetime_build_preserves_validation_errors_and_budget() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var invalid_day = DataFrame(
        [
            Series("y", Column[Int32]([1900])),
            Series("m", Column[Int32]([2])),
            Series("d", Column[Int32]([29])),
        ]
    )
    with assert_raises(contains="day out of range"):
        _ = execute_date_build(
            invalid_day.lazy().select(datetime(col("y"), col("m"), col("d")))
        )
    var bad_microsecond = DataFrame(
        [
            Series("y", Column[Int32]([2024])),
            Series("m", Column[Int32]([1])),
            Series("d", Column[Int32]([1])),
            Series("us", Column[Int32]([1000000])),
        ]
    )
    with assert_raises(contains="microsecond out of range"):
        _ = execute_date_build(
            bad_microsecond.lazy().select(
                datetime(
                    col("y"),
                    col("m"),
                    col("d"),
                    microsecond=col("us"),
                )
            )
        )
    var overflow = DataFrame(
        [
            Series("y", Column[Int32]([Int32.max])),
            Series("m", Column[Int32]([1])),
            Series("d", Column[Int32]([1])),
        ]
    )
    with assert_raises(contains="overflows"):
        _ = execute_date_build(
            overflow.lazy().select(
                datetime(col("y"), col("m"), col("d"), time_unit="ns")
            )
        )
    var limited = DataFrame([Series("y", Column[Int32]([2024]))])
    var query = limited.lazy().select(datetime(col("y"), 1, 1))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_date_build(query)
