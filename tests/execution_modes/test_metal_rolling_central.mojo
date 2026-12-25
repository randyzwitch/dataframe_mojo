"""Short centered and trailing windows of exact Int32 sums on Metal."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.math import isnan
from std.testing import assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series, col
from dataframe.aggregation.scalar_states import MomentState
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.central_stats import execute_central, plan_central


# requires: metal
def test_metal_rolling_central_clips_windows_and_preserves_halo() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var data = List[Int32]()
    var valid = List[Bool]()
    for i in range(197):
        data.append(Int32((i * i + 3 * i) % 17))
        valid.append(i % 7 != 0)
    var frame = DataFrame(
        [Series("x", Column[Int32](data.copy(), valid)).slice(1, 195)]
    )
    var x = col("x")
    for center in [False, True]:
        for skew in [False, True]:
            var width = 5 if skew else 6
            var expr = x.rolling_skew(
                width, bias=False, min_samples=3, center=center
            ) if skew else x.rolling_kurtosis(
                width, fisher=False, bias=False, min_samples=3, center=center
            )
            var query = frame.lazy().select(expr.alias("m"))
            var stats = ArcPointer(DeviceObservation())
            query._plan._device_observation = stats
            query._plan._device_memory_limit = 4096
            var result = execute_central(query, False)[0].copy()
            assert_true(stats[].completed_launches.load() > 1)
            var cpu = query.collect(engine="cpu")
            var before = width // 2 if center else width - 1
            for row in range(195):
                var state = MomentState()
                for j in range(
                    max(0, row - before), min(195, row + width - before)
                ):
                    if valid[j + 1]:
                        state.add(Float64(data[j + 1]))
                var expected = state.skew(False) if skew else state.kurtosis(
                    False, False
                )
                var actual = result.item(row, "m")
                assert_true(actual.is_null() == (not expected))
                assert_true(cpu.item(row, "m").is_null() == actual.is_null())
                if expected:
                    var value = actual.float64()
                    var target = expected.value()
                    assert_true(
                        (isnan(value) and isnan(target))
                        or abs(value - target) < 1e-10
                    )
                    var reference = cpu.item(row, "m").float64()
                    assert_true(
                        (isnan(value) and isnan(reference))
                        or abs(value - reference) < 1e-10
                    )


# requires: metal
def test_metal_rolling_central_limits_and_constant_windows() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([Series("x", Column[Int32]([5, 5, 5, 5]))])
    var x = col("x")
    var query = frame.lazy().select(x.rolling_kurtosis(4))
    var actual = execute_central(query)[0].copy()
    assert_true(actual.column("x").null_count() == 3)
    assert_true(isnan(actual.item(3, "x").float64()))
    assert_false(Bool(plan_central(frame.lazy().select(x.rolling_skew(129)))))
    assert_false(
        Bool(
            plan_central(frame.lazy().select(x.rolling_skew(3, min_samples=4)))
        )
    )
    query._plan._device_memory_limit = 2
    with assert_raises(contains="budget"):
        _ = execute_central(query)
