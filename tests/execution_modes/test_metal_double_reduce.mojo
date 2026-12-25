"""Ordered CPU parity and conservative replay for ungrouped Float64."""
# contract-group: execution.backends
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.double_reduce import (
    plan_double_reductions,
    execute_double_reductions,
    double_reduction_key,
)
from dataframe_metal.metal import MetalRuntime
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_binary64_reductions_chunked_and_bounded() raises:
    _ = require_metal()
    var x = col("x")
    var y = col("y")
    var values = List[Float64]()
    var valid = List[Bool]()
    for i in range(518):
        values.append(Float64(i % 53 - 26) * 0.125)
        valid.append(i % 11 != 0)
    var s = Series("x", Column[Float64](values^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks([s.slice(3, 127), s.slice(130, 385)]),
            s.slice(4, 512).rename("y"),
        ]
    )
    var q = frame.lazy().select_exprs(
        [
            x.sum().alias("sum"),
            y.mean().alias("y_avg"),
            x.count().alias("n"),
            x.sum(min_count=512).alias("missing"),
            x.mean().alias("avg"),
        ]
    )
    var plan = plan_double_reductions(q)
    assert_true(Bool(plan))
    assert_equal(len(plan.value().columns), 2)
    assert_true(
        double_reduction_key(plan.value()).startswith("binary64_reduce:")
    )
    var cpu = q.collect(engine="cpu")
    assert_true(cpu.item(0, "missing").is_null())
    assert_true(cpu.column("n").dtype() == DataType.INT64)
    for mapped in [False, True]:
        for limit in [-1, 320]:
            var direct = q.copy()
            direct._plan._device_memory_limit = limit
            var got = execute_double_reductions(direct, plan.value(), mapped)
            assert_true(got[0].equals(cpu))
    var answer = q.profile(accelerator=MetalRuntime(memory_limit_bytes=320))
    assert_true(answer[0].equals(cpu))
    var last = answer[1].height() - 1
    assert_equal(answer[1].item(last, "result_device").string(), "metal")
    assert_true(answer[1].item(last, "result_used").bool())
    assert_true(answer[1].item(last, "gpu_completed_launches").int64() > 3)
    assert_false(
        Bool(plan_double_reductions(frame.lazy().select((x + y).sum())))
    )
    assert_false(
        Bool(
            plan_double_reductions(
                frame.lazy().select_exprs([x.mean(), x.sum()])
            )
        )
    )


# requires: metal
def test_metal_binary64_reductions_empty_null_and_subnormal() raises:
    var runtime = require_metal()
    var x = col("x")
    var tiny = bitcast[DType.float64](UInt64(1))
    for frame in [
        DataFrame([Series("x", Column[Float64]([]))]),
        DataFrame([Series("x", Column[Float64]([1, 2], [False, False]))]),
        DataFrame([Series("x", Column[Float64]([tiny, tiny, -tiny, 0.0]))]),
        DataFrame([Series("x", Column[Float64]([-0.0, 0.0, -0.0]))]),
        DataFrame([Series("x", Column[Float64]([0.1, 0.2]))]),
    ]:
        var q = frame.lazy().select_exprs(
            [
                x.sum().alias("s"),
                x.sum(min_count=1).alias("present"),
                x.mean().alias("avg"),
                x.count().alias("n"),
            ]
        )
        var cpu = q.collect(engine="cpu")
        var plan = plan_double_reductions(q)
        var got = execute_double_reductions(q, plan.value())
        assert_true(got[0].equals(cpu))
        assert_equal(
            bitcast[DType.uint64](got[0].item(0, "s").float64()),
            bitcast[DType.uint64](cpu.item(0, "s").float64()),
        )
        var observed = q.profile(accelerator=runtime)
        assert_true(observed[0].equals(cpu))
        if frame.height():
            var last = observed[1].height() - 1
            assert_equal(
                observed[1].item(last, "result_device").string(), "metal"
            )


# requires: metal
def test_metal_binary64_reductions_replay_sensitive_totals() raises:
    var runtime = require_metal()
    for values in [
        List[Float64]([1e25, 1, -1e25]),
        List[Float64]([1e308, 1e308, -1e308]),
        List[Float64]([Float64("inf"), -1, 3]),
        List[Float64]([Float64("nan"), 1, 2]),
    ]:
        var frame = DataFrame([Series("x", Column[Float64](values.copy()))])
        var q = frame.lazy().select(col("x").sum())
        var actual = q.profile(accelerator=runtime)
        assert_true(actual[0].equals(q.collect(engine="cpu")))
        ref report = actual[1]
        var discarded = False
        var replayed = False
        for i in range(report.height()):
            var launches = report.item(i, "gpu_launches").int64()
            if launches:
                discarded = True
                assert_false(report.item(i, "result_used").bool())
                assert_equal(
                    report.item(i, "gpu_completed_launches").int64(), launches
                )
            if (
                report.item(i, "result_used").bool()
                and report.item(i, "fallback_reason").string()
                == "data_fault_adjudication"
            ):
                replayed = True
                assert_equal(report.item(i, "result_device").string(), "cpu")
        assert_true(discarded and replayed)
