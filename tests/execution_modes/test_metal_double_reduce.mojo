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


# requires: metal
def test_metal_double_chain_shared_mask_reordered_fields_and_exact_partials() raises:
    from dataframe_metal.double_chain import (
        plan_double_chain,
        execute_double_chain,
    )
    from dataframe_metal.handoff import supports, region_key
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from std.testing import assert_raises

    var runtime = require_metal()
    var a = List[Float64]()
    var b = List[Float64]()
    var av = List[Bool]()
    var bv = List[Bool]()
    for i in range(1043):
        a.append(Float64(i % 19 - 9) / 4)
        b.append(Float64(i % 11) / 8)
        av.append(i % 7 != 0)
        bv.append(i % 13 != 0)
    var left = Series("x", Column[Float64](a^, av))
    var right = Series("y", Column[Float64](b^, bv))
    var frame = DataFrame(
        [
            Series._from_chunks([left.slice(3, 231), left.slice(234, 799)]),
            Series._from_chunks([right.slice(5, 513), right.slice(518, 517)]),
        ]
    )
    var x = col("x")
    var y = col("y")
    # The predicate mentions y first. The first aggregate reads only y,
    # including rows with missing x. Reversing x and y changes the result.
    var query = (
        frame.lazy()
        .filter(y > 0.25)
        .select_exprs(
            [
                y.sum().alias("weight"),
                (x * y).sum().alias("weighted"),
                (x * y).count().alias("pairs"),
                (x * y).mean().alias("average"),
                (y - x).sum().alias("forward"),
                (x - y).sum(min_count=4096).alias("guarded"),
            ]
        )
    )
    var plan = plan_double_chain(query)
    assert_true(Bool(plan))
    assert_true(supports(query))
    assert_true(region_key(query).startswith("binary64_summary:"))
    assert_equal(len(plan.value().values), 4)
    var cpu = query.collect(engine="cpu")
    assert_true(cpu.item(0, "guarded").is_null())
    for optimize in [False, True]:
        var observed = query.profile(accelerator=runtime, optimize=optimize)
        assert_true(observed[0].equals(cpu))
        ref report = observed[1]
        var last = report.height() - 1
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_true(report.item(last, "result_used").bool())
        # One filter, three computed fields and four reductions. The
        # nine partials per field are the entire readback.
        assert_equal(report.item(last, "gpu_launches").int64(), Int64(8))
        assert_equal(
            report.item(last, "gpu_completed_launches").int64(), Int64(8)
        )
        assert_equal(
            report.item(last, "download_bytes").int64(), Int64(9 * 4 * 16)
        )
    var limited = query.profile(
        accelerator=MetalRuntime(memory_limit_bytes=4096)
    )
    assert_true(limited[0].equals(cpu))
    var last = limited[1].height() - 1
    assert_equal(limited[1].item(last, "result_device").string(), "metal")
    assert_true(limited[1].item(last, "gpu_completed_launches").int64() > 8)
    assert_true(limited[1].item(last, "peak_reserved_bytes").int64() <= 4096)
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    query._plan._device_memory_limit = 8
    with assert_raises(contains="budget"):
        _ = execute_double_chain(query, plan.value())
    assert_equal(obs[].launches.load(), Int64(0))


# requires: metal
def test_metal_double_chain_programs_nulls_declines_and_empty() raises:
    from dataframe_metal.double_chain import (
        plan_double_chain,
        execute_double_chain,
    )

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [1, -1, 2, 3, 4], [True, False, True, True, True]
                ),
            ),
            Series(
                "y",
                Column[Float64](
                    [8, 1, 2, 0, 1], [True, True, False, True, True]
                ),
            ),
            Series("z", Column[Float64]([1, 10, 2, 2, 0])),
        ]
    )
    var x = col("x")
    var y = col("y")
    # A dense predicate column is slot zero, regardless of schema order.
    # Its sum includes 10 even though x is null on that row.
    var z = col("z")
    var mixed = (
        frame.lazy()
        .filter(z > 0.0)
        .select_exprs(
            [
                z.sum().alias("total"),
                x.sum().alias("other"),
                (x * z).count().alias("pairs"),
            ]
        )
    )
    var result = execute_double_chain(mixed, plan_double_chain(mixed).value())[
        0
    ].copy()
    assert_equal(result.item(0, "total").float64(), Float64(15))
    assert_equal(result.item(0, "other").float64(), Float64(6))
    assert_equal(result.item(0, "pairs").int64(), Int64(3))
    for data in [frame.copy(), frame.clear()]:
        for q in [
            data.lazy().select((x * y).sum()),
            data.lazy().select(((x - 1.25) / 0.25).mean()),
            data.lazy().select_exprs(
                [(x + 1.0).sum().alias("a"), (x + 2.0).sum().alias("b")]
            ),
            data.lazy().filter(x > 100.0).select((x + y).mean()),
            data.lazy().filter((x - y).abs() <= 2.0).select(y.sum()),
            data.lazy().filter(x.is_close(y)).select((x * y).count()),
            data.lazy().filter((x / y).is_finite()).select((x / y).sum()),
        ]:
            var accepted = plan_double_chain(q)
            assert_true(Bool(accepted))
            var cpu = q.collect(engine="cpu")
            assert_true(
                execute_double_chain(q, accepted.value())[0].equals(cpu)
            )
            if data.height():
                var observed = q.profile(accelerator=runtime)
                assert_true(observed[0].equals(cpu))
                var last = observed[1].height() - 1
                assert_equal(
                    observed[1].item(last, "result_device").string(), "metal"
                )
                assert_true(
                    observed[1].item(last, "gpu_completed_launches").int64()
                    >= 2
                )
    for declined in [
        frame.lazy().select(x.log().mean()),
        frame.lazy().select(x.sum()),
        frame.lazy().filter(x > 0.0).select((y + col("z")).sum()),
        frame.lazy().select((x * y).median()),
        frame.lazy().select_exprs([(x * y).sum(), (x * y).mean()]),
    ]:
        assert_false(Bool(plan_double_chain(declined)))


# requires: metal
def test_metal_double_chain_replays_order_sensitive_and_nonfinite_outputs() raises:
    var runtime = require_metal()
    for values in [
        List[Float64]([1e25, 1, -1e25]),
        List[Float64]([Float64("inf"), 1, 2]),
    ]:
        var frame = DataFrame([Series("x", Column[Float64](values.copy()))])
        var query = frame.lazy().select((col("x") * 2.0).sum())
        var result = query.profile(accelerator=runtime)
        assert_true(result[0].equals(query.collect(engine="cpu")))
        var discarded = False
        var replay = False
        for i in range(result[1].height()):
            if result[1].item(i, "gpu_launches").int64() > 0:
                discarded = True
                assert_false(result[1].item(i, "result_used").bool())
            if (
                result[1].item(i, "result_used").bool()
                and result[1].item(i, "fallback_reason").string()
                == "data_fault_adjudication"
            ):
                replay = True
                assert_equal(result[1].item(i, "result_device").string(), "cpu")
        assert_true(discarded and replay)
