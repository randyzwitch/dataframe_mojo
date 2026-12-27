"""Direct Metal duration construction from bounded Int32 components."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_equal, assert_raises
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, Series, col, duration
from dataframe_metal.duration_build import (
    execute_duration_build,
    plan_duration_build,
)

# requires: metal
def test_metal_duration_build_units_defaults_nulls_truncation_and_placement() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("d", Column[Int32]([1, 0, 0])),
            Series("us", Column[Int32]([-1501, 1501, 0], [True, True, False])),
            Series("ns", Column[Int32]([-999999, 999999, 1])),
        ]
    )
    var units: List[String] = ["ms", "us", "ns"]
    var expected_values: List[List[Int64]] = [
        [86399999, 1, 0],
        [86399997500, 2500, 0],
        [86399997499001, 2500999, 0],
    ]
    for i in range(3):
        var query = frame.lazy().select(
            duration(
                days=col("d"),
                microseconds=col("us"),
                nanoseconds=col("ns"),
                time_unit=units[i],
            )
        )
        assert_true(Bool(plan_duration_build(query)))
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        var actual = execute_duration_build(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(
            actual.column("duration").dtype() == DataType.duration(units[i])
        )
        assert_equal(
            actual.item(0, "duration").to_physical(), expected_values[i][0]
        )
        assert_equal(
            actual.item(1, "duration").to_physical(), expected_values[i][1]
        )
        assert_true(actual.item(2, "duration").is_null())
        assert_true(obs[].completed_launches.load() > 0)
        var report_run = query.profile(accelerator=runtime)
        ref report = report_run[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
    var overflow = DataFrame([Series("w", Column[Int32]([Int32.max]))])
    with assert_raises(contains="overflows"):
        _ = execute_duration_build(
            overflow.lazy().select(duration(weeks=col("w"), time_unit="ns"))
        )
    var cancellation = DataFrame(
        [
            Series("w", Column[Int32]([20000])),
            Series("d", Column[Int32]([-140000])),
        ]
    )
    var cancelled = cancellation.lazy().select(
        duration(weeks=col("w"), days=col("d"), time_unit="ns")
    )
    assert_true(Bool(plan_duration_build(cancelled)))
    assert_equal(
        execute_duration_build(cancelled)[0].item(0, "duration").to_physical(),
        Int64(0),
    )
    var bounds = DataFrame(
        [
            Series("d", Column[Int32]([106751, -106751])),
            Series("s", Column[Int32]([85636, -85636])),
            Series("n", Column[Int32]([854775807, -854775808])),
        ]
    )
    var edges = bounds.lazy().select(
        duration(
            days=col("d"),
            seconds=col("s"),
            nanoseconds=col("n"),
            time_unit="ns",
        )
    )
    edges._plan._device_memory_limit = 82
    var exact = execute_duration_build(edges)[0].copy()
    assert_equal(exact.item(0, "duration").to_physical(), Int64.max)
    assert_equal(exact.item(1, "duration").to_physical(), Int64.min)


# requires: metal
def test_metal_duration_build_checks_device_budget() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([Series("s", Column[Int32]([1]))])
    var query = frame.lazy().select(duration(seconds=col("s")))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_duration_build(query)
