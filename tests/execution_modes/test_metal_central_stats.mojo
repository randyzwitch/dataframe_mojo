"""Higher moments for sliced native Int32 observations."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_raises
from std.math import isnan
from dataframe import Column, DataFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.central_stats import execute_central, plan_central


# requires: metal
def test_metal_central_fisher_bias_nulls_and_extremes() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [42, Int32.min, Int32.max, 7, Int32.min, Int32.max, 43],
                    [True, True, True, False, True, True, True],
                ),
            ).slice(1, 5)
        ]
    )
    var x = col("x")
    var stats = [
        x.skew(),
        x.skew(False),
        x.kurtosis(),
        x.kurtosis(False),
        x.kurtosis(True, False),
        x.kurtosis(False, False),
    ]
    var answers: List[Float64] = [0, 0, -2, 1, -6, -3]
    for i in range(len(stats)):
        var query = frame.lazy().select(stats[i].alias("out"))
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        var actual = execute_central(query, i % 2 == 0)[0].copy()
        assert_true(obs[].completed_launches.load() > 0)
        assert_true(abs(actual.item(0, "out").float64() - answers[i]) < 1e-12)
        var expected = query.collect(engine="cpu")
        assert_true(
            abs(
                actual.item(0, "out").float64()
                - expected.item(0, "out").float64()
            )
            < 1e-12
        )
    var two = DataFrame([Series("x", Column[Int32]([5, 5]))])
    var small = two.lazy().select(x.skew(False))
    assert_true(execute_central(small)[0].column("x").null_count() == 1)
    var constant = two.lazy().select(x.kurtosis())
    assert_true(isnan(execute_central(constant)[0].item(0, "x").float64()))
    var missing = DataFrame(
        [Series("x", Column[Int32]([1, 2], [False, False]))]
    )
    var absent = missing.lazy().select(x.skew())
    assert_true(execute_central(absent)[0].column("x").null_count() == 1)


# requires: metal
def test_metal_central_windows_and_large_offset() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    # Equal populations at three consecutive integers, spanning multiple tiles.
    var values = List[Int32]()
    for i in range(1539):
        values.append(Int32.max - Int32(i % 3))
    var frame = DataFrame([Series("x", Column[Int32](values^))])
    var x = col("x")
    var query = frame.lazy().select(x.kurtosis())
    query._plan._device_memory_limit = 4096
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var actual = execute_central(query, False)[0].copy()
    assert_true(abs(actual.item(0, "x").float64() + 1.5) < 1e-12)
    assert_true(obs[].completed_launches.load() > 1)
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_central(query)
    assert_false(Bool(plan_central(frame.lazy().select((x + 1).skew()))))
    var floats = DataFrame([Series("x", Column[Float32]([3, 4]))])
    assert_false(Bool(plan_central(floats.lazy().select(x.skew()))))
