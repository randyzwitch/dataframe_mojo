"""Direct Metal time construction from Int32 fields and literal defaults."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_raises
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, Series, col, time
from dataframe_metal.date_build import execute_date_build, plan_date_build

# requires: metal
def test_metal_time_build_int32_fields_defaults_nulls_and_validation() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("h", Column[Int32]([23, 0, 12, 8, 9])),
            Series("m", Column[Int32]([59, 0, 30, 15, 0])),
            Series("s", Column[Int32]([59, 0, 1, 0, 0])),
            Series(
                "us",
                Column[Int32](
                    [999999, 0, 500001, 42, 7], [True, True, True, True, False]
                ),
            ),
        ]
    )
    var query = frame.lazy().select(
        time(col("h"), col("m"), col("s"), col("us"))
    )
    assert_true(Bool(plan_date_build(query)))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    for zero_copy in [True, False]:
        var actual = execute_date_build(query, zero_copy)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("time").dtype() == DataType.TIME)
    assert_true(obs[].completed_launches.load() > 0)
    var defaults = frame.lazy().select(time(col("h"), col("m")))
    assert_true(Bool(plan_date_build(defaults)))
    assert_true(
        execute_date_build(defaults)[0].equals(defaults.collect(engine="cpu"))
    )
    var computed = frame.lazy().select(time(col("h") + 1))
    assert_false(Bool(plan_date_build(computed)))
    var invalid_microsecond = DataFrame(
        [
            Series("h", Column[Int32]([24])),
            Series("us", Column[Int32]([1000000])),
        ]
    )
    with assert_raises(contains="microsecond out of range"):
        _ = execute_date_build(
            invalid_microsecond.lazy().select(
                time(col("h"), microsecond=col("us"))
            )
        )
    with assert_raises(contains="time of day out of range"):
        _ = execute_date_build(
            invalid_microsecond.lazy().select(time(col("h")))
        )


# requires: metal
def test_metal_time_build_checks_device_budget_before_launch() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([Series("h", Column[Int32]([1]))])
    var query = frame.lazy().select(time(col("h")))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_date_build(query)
