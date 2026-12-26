"""Direct Metal date construction from native Int32 calendar fields."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_raises
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, Series, col, date
from dataframe.time.calendar import days_from_civil
from dataframe_metal.date_build import execute_date_build, plan_date_build

# requires: metal
def test_metal_date_build_int32_leap_null_and_invalid_fields() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("y", Column[Int32]([2000, 1900, 2024, -1, 2024])),
            Series(
                "m",
                Column[Int32]([2, 3, 2, 1, 2], [True, True, True, True, False]),
            ),
            Series("d", Column[Int32]([29, 1, 29, 1, 29])),
        ]
    )
    var query = frame.lazy().select(date(col("y"), col("m"), col("d")))
    assert_true(Bool(plan_date_build(query)))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    for zero_copy in [True, False]:
        var actual = execute_date_build(query, zero_copy)[0].copy()
        var expected = DataFrame(
            [
                Series(
                    "date",
                    Column[Int64](
                        [
                            days_from_civil(2000, 2, 29),
                            days_from_civil(1900, 3, 1),
                            days_from_civil(2024, 2, 29),
                            days_from_civil(-1, 1, 1),
                            0,
                        ],
                        [True, True, True, True, False],
                    ),
                ).with_dtype(DataType.DATE)
            ]
        )
        assert_true(actual.equals(expected))
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("date").dtype() == DataType.DATE)
    assert_true(obs[].completed_launches.load() > 0)
    var invalid = DataFrame(
        [
            Series("y", Column[Int32]([1900])),
            Series("m", Column[Int32]([2])),
            Series("d", Column[Int32]([29])),
        ]
    )
    with assert_raises(contains="day out of range"):
        _ = (
            invalid.lazy()
            .select(date(col("y"), col("m"), col("d")))
            .collect(engine="cpu")
        )
    with assert_raises(contains="day out of range"):
        _ = execute_date_build(
            invalid.lazy().select(date(col("y"), col("m"), col("d")))
        )


# requires: metal
def test_metal_date_build_checks_device_budget_before_launch() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("y", Column[Int32]([2024])),
            Series("m", Column[Int32]([2])),
            Series("d", Column[Int32]([29])),
        ]
    )
    var query = frame.lazy().select(date(col("y"), col("m"), col("d")))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_date_build(query)
