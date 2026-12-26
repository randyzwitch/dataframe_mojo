"""Standalone Float32 features use one source and preserve nulls."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true, assert_equal
from std.memory import ArcPointer
from dataframe import Column, DataFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.materialize_projection import (
    plan_projection,
    execute_projection,
)


# requires: metal
def test_metal_materialize_float32_projection() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var x = Series(
        "x", Column[Float32]([9, 1, -2, -3, 4], [True, True, False, True, True])
    ).slice(1, 4)
    var frame = DataFrame(
        [x.copy(), x.rename("y"), Series("d", Column[Float64]([1, 2, 3, 4]))]
    )
    for typed in [False, True]:
        var expr = col("x") * 2.0
        if typed:
            expr = expr.abs()
        var q = frame.lazy().select(expr.alias("feature"))
        var routed = q.profile(accelerator=require_metal())
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        var plan = plan_projection(q)
        assert_true(Bool(plan))
        var expected = DataFrame(
            [
                Series(
                    "feature",
                    Column[Float32](
                        [2, 0, Float32(6 if typed else -6), 8],
                        [True, False, True, True],
                    ),
                )
            ]
        )
        for mapped in [True, False]:
            var obs = ArcPointer(DeviceObservation())
            q._plan._device_observation = obs
            var actual = execute_projection(q, plan.value(), mapped)
            assert_true(actual[0].equals(expected))
            assert_true(obs[].completed_launches.load() > 0)
            assert_equal(obs[].download_bytes.load(), Int64(20))
        q._plan._device_memory_limit = 2
        with assert_raises(contains="budget"):
            _ = execute_projection(q, plan.value(), False)
    assert_true(not plan_projection(frame.lazy().select(col("x") + col("y"))))
    assert_true(not plan_projection(frame.lazy().select(col("d") * 2.0)))
    assert_true(not plan_projection(frame.lazy().select(col("x"))))
