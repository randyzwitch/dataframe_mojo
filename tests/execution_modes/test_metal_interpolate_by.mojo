"""Direct Metal interpolate_by with monotonic integer axes."""
# contract-group: execution.backends
from std.math import isnan
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_equal
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.interpolate_by import (
    execute_interpolate_by,
    plan_interpolate_by,
)

# requires: metal
def test_metal_interpolate_by_monotonic_axes_duplicates_and_placement() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "y", Column[Int64]([0, 0, 10, 0], [True, False, True, False])
            ),
            Series("x", Column[Int32]([0, 1, 2, 3])),
        ]
    )
    var query = frame.lazy().select(col("y").interpolate_by(col("x")))
    assert_true(Bool(plan_interpolate_by(query)))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var actual = execute_interpolate_by(
        query, plan_interpolate_by(query).value()
    )[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_equal(actual.item(1, "y").float64(), 5.0)
    assert_true(actual.item(3, "y").is_null())
    assert_true(obs[].completed_launches.load() > 0)
    var report = query.profile(accelerator=runtime)[1].copy()
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    var tied = DataFrame(
        [
            Series("y", Column[Int64]([0, 0, 10], [True, False, True])),
            Series("x", Column[Int32]([1, 1, 1])),
        ]
    )
    var tie_query = tied.lazy().select(col("y").interpolate_by(col("x")))
    var tie_actual = execute_interpolate_by(
        tie_query, plan_interpolate_by(tie_query).value()
    )[0].copy()
    assert_true(isnan(tie_actual.item(1, "y").float64()))
    assert_true(tie_actual.equals(tie_query.collect(engine="cpu")))


# requires: metal
def test_metal_interpolate_by_int64_axis_and_declines_unordered_or_null_axes() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var wide = DataFrame(
        [
            Series("y", Column[Float64]([0, 0, 10], [True, False, True])),
            Series(
                "x",
                Column[Int64](
                    [9007199254740993, 9007199254740995, 9007199254740997]
                ),
            ),
        ]
    )
    var query = wide.lazy().select(col("y").interpolate_by(col("x")))
    assert_true(Bool(plan_interpolate_by(query)))
    var actual = execute_interpolate_by(
        query, plan_interpolate_by(query).value()
    )[0].copy()
    assert_equal(actual.item(1, "y").float64(), 5.0)
    assert_true(actual.equals(query.collect(engine="cpu")))
    var unordered = DataFrame(
        [
            Series("y", Column[Int32]([0, 0, 10], [True, False, True])),
            Series("x", Column[Int64]([2, 1, 3])),
        ]
    )
    assert_false(
        Bool(
            plan_interpolate_by(
                unordered.lazy().select(col("y").interpolate_by(col("x")))
            )
        )
    )
    var null_axis = DataFrame(
        [
            Series("y", Column[Int32]([0, 0, 10], [True, False, True])),
            Series("x", Column[Int32]([0, 1, 2], [True, False, True])),
        ]
    )
    assert_false(
        Bool(
            plan_interpolate_by(
                null_axis.lazy().select(col("y").interpolate_by(col("x")))
            )
        )
    )
