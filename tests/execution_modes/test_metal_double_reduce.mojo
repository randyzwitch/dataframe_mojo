"""Ordered CPU parity and conservative replay for ungrouped Float64."""
# contract-group: execution.backends
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, Expr, col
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


def _summary_extrema(x: Expr) -> List[Expr]:
    return [
        x.min().alias("lo"),
        x.max().alias("hi"),
        x.arg_min().alias("first_lo"),
        x.arg_max().alias("first_hi"),
        x.nan_min().alias("nan_lo"),
        x.nan_max().alias("nan_hi"),
        x.count().alias("valid"),
        x.len().alias("rows"),
        x.null_count().alias("missing"),
    ]


def _check_extrema(actual: DataFrame, expected: DataFrame) raises:
    assert_true(actual.equals(expected))
    assert_true(actual.column("first_lo").dtype() == DataType.UINT32)
    # Equality alone cannot distinguish zero signs.
    for name in ["lo", "hi", "nan_lo", "nan_hi"]:
        if not expected.item(0, name).is_null():
            var value = expected.item(0, name).float64()
            if value == 0:
                assert_equal(
                    bitcast[DType.uint64](actual.item(0, name).float64()),
                    bitcast[DType.uint64](value),
                    name,
                )


# requires: metal
def test_metal_double_summary_extrema_special_values_and_ties() raises:
    var runtime = require_metal()
    var x = col("x")
    var nan = bitcast[DType.float64](UInt64(0xFFF8_0000_0000_0007))
    var tiny = bitcast[DType.float64](UInt64(1))
    var inf = Float64("inf")
    for values in [
        List[Float64](),
        List[Float64]([nan, nan, nan]),
        List[Float64]([nan, -0.0, 0.0, nan]),
        List[Float64]([inf, -inf, -inf, nan, inf]),
        List[Float64]([tiny, -tiny, 0.0]),
        List[Float64]([-0.0, 0.0, -0.0]),
        List[Float64]([0.0, -0.0, 0.0]),
        List[Float64]([0.1, 0.2, 0.3]),
    ]:
        for missing in [False, True]:
            var size = len(values)
            var valid = List[Bool](length=size, fill=not missing)
            var source = Series("x", Column[Float64](values.copy(), valid))
            if size > 1:
                source = Series._from_chunks(
                    [source.slice(0, 1), source.slice(1, size - 1)]
                )
            var q = (
                DataFrame([source^]).lazy().select_exprs(_summary_extrema(x))
            )
            var cpu = q.collect(engine="cpu")
            var plan = plan_double_reductions(q)
            assert_true(Bool(plan))
            var result = execute_double_reductions(q, plan.value(), False)
            _check_extrema(result[0], cpu)
            var profile = q.profile(accelerator=runtime)
            _check_extrema(profile[0], cpu)
            if size:
                var row = profile[1].height() - 1
                assert_equal(
                    profile[1].item(row, "result_device").string(), "metal"
                )
                assert_equal(
                    profile[1].item(row, "gpu_completed_launches").int64(),
                    Int64(2),
                )
                assert_equal(
                    profile[1].item(row, "download_bytes").int64(), Int64(64)
                )


# requires: metal
def test_metal_double_summary_filtered_positions_and_partial_widths() raises:
    from dataframe_metal.double_chain import (
        plan_double_chain,
        execute_double_chain,
    )
    from std.memory import ArcPointer
    from std.testing import assert_raises
    from dataframe.execution_observation import DeviceObservation

    var runtime = require_metal()
    var a = List[Float64]()
    var b = List[Float64]()
    var av = List[Bool]()
    var bv = List[Bool]()
    var selected = 0
    var n = 0
    var low = -1
    var high = -1
    for i in range(-3, 521):
        var value = Float64(i % 13 + 1)
        if i in [134, 270, 515]:
            value = -0.0 if i == 134 else 0.0
        if i in [386, 402]:
            value = 40.0
        var valid = i % 7 != 2
        var keep = i % 5 != 3
        var known = i % 11 != 0
        a.append(value)
        b.append(1.0 if keep else -1.0)
        av.append(valid)
        bv.append(known)
        if i >= 0 and known and keep:
            if valid:
                n += 1
                if value == 0 and low < 0:
                    low = selected
                if value == 40 and high < 0:
                    high = selected
            selected += 1
    var left = Series("x", Column[Float64](a^, av))
    var right = Series("filter", Column[Float64](b^, bv))
    var frame = DataFrame(
        [
            Series._from_chunks([left.slice(3, 127), left.slice(130, 394)]),
            Series._from_chunks([right.slice(3, 191), right.slice(194, 330)]),
        ]
    )
    var x = col("x")
    var flag = col("filter")
    var scaled = x * 2.0
    var outputs = _summary_extrema(scaled)
    outputs.append(scaled.sum().alias("total"))
    outputs.append(scaled.mean().alias("avg"))
    outputs.append(flag.count().alias("flag_count"))
    outputs.append((flag - x).max().alias("difference"))
    outputs.append(x.sum().alias("unscaled"))
    var q = frame.lazy().filter(flag > 0.0).select_exprs(outputs)
    var expected = q.collect(engine="cpu")
    assert_equal(expected.item(0, "valid").int64(), Int64(n))
    assert_equal(expected.item(0, "rows").int64(), Int64(selected))
    assert_equal(expected.item(0, "missing").int64(), Int64(selected - n))
    assert_equal(expected.item(0, "first_lo").uint32(), UInt32(low))
    assert_equal(expected.item(0, "first_hi").uint32(), UInt32(high))
    assert_true(low >= 0 and high > low)
    var plan = plan_double_chain(q)
    assert_true(Bool(plan))
    assert_equal(len(plan.value().values), 4)
    for optimize in [False, True]:
        var got = q.profile(accelerator=runtime, optimize=optimize)
        _check_extrema(got[0], expected)
        var row = got[1].height() - 1
        assert_equal(got[1].item(row, "result_device").string(), "metal")
        # One mask, two computed measures, four shared reduction states.
        assert_equal(
            got[1].item(row, "gpu_completed_launches").int64(), Int64(7)
        )
        assert_equal(
            got[1].item(row, "download_bytes").int64(),
            Int64(5 * (5 + 1 + 4 + 2) * 8),
        )
    var limited = q.profile(accelerator=MetalRuntime(memory_limit_bytes=2048))
    _check_extrema(limited[0], expected)
    var last = limited[1].height() - 1
    assert_equal(limited[1].item(last, "result_device").string(), "metal")
    assert_true(limited[1].item(last, "peak_reserved_bytes").int64() <= 2048)
    assert_true(limited[1].item(last, "gpu_completed_launches").int64() > 7)
    var observation = ArcPointer(DeviceObservation())
    q._plan._device_observation = observation
    q._plan._device_memory_limit = 64
    with assert_raises(contains="budget"):
        _ = execute_double_chain(q, plan.value())
    assert_equal(observation[].launches.load(), Int64(0))


# requires: metal
def test_metal_resident_double_reductions_packed_windows() raises:
    from dataframe_metal.resident import ResidentFrame
    from std.testing import assert_raises

    _ = require_metal()
    var data = List[Float64]()
    var valid = List[Bool]()
    var ids = List[Int32]()
    for i in range(1031):
        data.append(Float64(i % 53 - 26) * 0.125)
        valid.append(i % 13 != 0)
        ids.append(Int32(i % 11))
    var source = Series("x", Column[Float64](data^, valid))
    var frame = DataFrame(
        [
            source.slice(3, 1025),
            Series._from_chunks(
                [source.slice(2, 113), source.slice(115, 912)]
            ).rename("y"),
            Series("id", Column[Int32](ids^)).slice(1, 1025),
        ]
    )
    var x = col("x")
    var y = col("y")
    var outputs = _summary_extrema(x)
    outputs.append(y.mean().alias("y_mean"))
    outputs.append(x.sum().alias("total"))
    outputs.append(y.sum(min_count=1025).alias("too_few"))
    var whole = frame.lazy().select_exprs(outputs).collect(engine="cpu")
    var select_rows = (col("id") > 6) | y.is_null()
    var subset = (
        frame.lazy()
        .filter(select_rows)
        .select_exprs(outputs)
        .collect(engine="cpu")
    )
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        var before = snapshot.transfers()
        _check_extrema(snapshot.select(outputs), whole)
        var after = snapshot.transfers()
        assert_equal(after[0], before[0])
        # Two fields, 9 partials each. Five words for x and two for y.
        assert_equal(after[1] - before[1], 9 * 7 * 8)
        assert_equal(after[2] - before[2], 2)
        _check_extrema(snapshot.filter(select_rows).select(outputs), subset)
        _check_extrema(
            snapshot.select(outputs, predicate=select_rows.copy()), subset
        )
        var none = snapshot.filter(col("id") > 20).select(outputs)
        assert_true(
            none.equals(
                frame.clear().lazy().select_exprs(outputs).collect(engine="cpu")
            )
        )
        assert_equal(snapshot.memory_info().live_reserved, live)
    var empty = ResidentFrame(frame.clear(), memory_limit_bytes=0)
    assert_true(
        empty.select(outputs).equals(
            frame.clear().lazy().select_exprs(outputs).collect(engine="cpu")
        )
    )
    var live = ResidentFrame(frame).memory_info().live_reserved
    var limited = ResidentFrame(frame, memory_limit_bytes=live + 85)
    var before = limited.transfers()
    var filtered = limited.filter(y.is_not_null()).select(outputs)
    _check_extrema(
        filtered,
        frame.lazy()
        .filter(y.is_not_null())
        .select_exprs(outputs)
        .collect(engine="cpu"),
    )
    assert_true(limited.transfers()[2] - before[2] > 32)
    assert_equal(limited.memory_info().live_reserved, live)
    var refused = ResidentFrame(frame, memory_limit_bytes=live + 84)
    var launches = refused.transfers()[2]
    with assert_raises(contains="budget"):
        _ = refused.filter(y.is_not_null()).select(outputs)
    assert_equal(refused.transfers()[2], launches)
    assert_equal(refused.memory_info().live_reserved, live)
    assert_true(
        refused.select(x.max()).equals(
            frame.lazy().select(x.max()).collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_resident_double_reductions_sensitive_totals() raises:
    from dataframe_metal.resident import ResidentFrame
    from std.testing import assert_raises

    _ = require_metal()
    var x = col("x")
    for values in [
        List[Float64]([1e25, 1, -1e25]),
        List[Float64]([Float64("inf"), -1, 3]),
        List[Float64]([Float64("nan"), -0.0, 0.0]),
    ]:
        var frame = DataFrame(
            [
                Series("x", Column[Float64](values.copy())),
                Series("id", Column[Int32]([0, 1, 2])),
            ]
        )
        var snapshot = ResidentFrame(frame)
        var live = snapshot.memory_info().live_reserved
        with assert_raises(contains="CPU accumulation order"):
            _ = snapshot.select(x.sum())
        with assert_raises(contains="CPU accumulation order"):
            _ = snapshot.select(x.mean())
        var fields = _summary_extrema(x)
        _check_extrema(
            snapshot.select(fields),
            frame.lazy().select_exprs(fields).collect(engine="cpu"),
        )
        var keep = col("id") > 0
        var got = snapshot.filter(keep).select(x.sum())
        assert_true(
            got.equals(
                frame.lazy().filter(keep).select(x.sum()).collect(engine="cpu")
            )
        )
        assert_equal(snapshot.memory_info().live_reserved, live)


# requires: metal
def test_resident_mixed_float64_shares_packed_counts() raises:
    from dataframe_metal.resident import ResidentFrame
    from std.testing import assert_raises

    _ = require_metal()
    var values = List[Float64]()
    var valid = List[Bool]()
    var seen = List[Bool]()
    for i in range(1030):
        values.append(Float64(i % 37 - 19) * 0.125)
        valid.append(i % 5 != 2)
        seen.append(i % 7 != 0)
    var frame = DataFrame(
        [
            Series("x", Column[Float64](values^, valid)),
            Series("id", Column[Int32](List[Int32](length=1030, fill=2), seen)),
        ]
    ).slice(3, 1025)
    var x = col("x")
    var outputs = _summary_extrema(x)
    outputs.append(col("id").null_count().alias("unseen"))
    outputs.append(x.mean().alias("mean"))
    var keep = x.is_not_null()
    var expected = (
        frame.lazy().filter(keep).select_exprs(outputs).collect(engine="cpu")
    )
    var live = ResidentFrame(frame).memory_info().live_reserved
    # One dummy byte, a single 32-row mask word, two 40-byte partials.
    var exact = ResidentFrame(frame, memory_limit_bytes=live + 85)
    var before = exact.transfers()
    _check_extrema(exact.filter(keep).select(outputs), expected)
    var after = exact.transfers()
    # 33 windows, one predicate, one Float64 scan and one count each.
    assert_equal(after[2] - before[2], 33 * 3)
    assert_equal(after[1] - before[1], 33 * (40 + 8))
    assert_equal(after[0], before[0])
    assert_equal(exact.memory_info().live_reserved, live)
    assert_true(exact.memory_info().peak_reserved <= live + 85)
    var refused = ResidentFrame(frame, memory_limit_bytes=live + 84)
    var launches = refused.transfers()[2]
    with assert_raises(contains="budget"):
        _ = refused.filter(keep).select(outputs)
    assert_equal(refused.transfers()[2], launches)
    with assert_raises(contains="Duplicate"):
        _ = refused.select(
            [x.max().alias("same"), col("id").sum().alias("same")]
        )
    assert_equal(refused.transfers()[2], launches)
    assert_equal(refused.memory_info().live_reserved, live)
    _check_extrema(
        refused.select(outputs),
        frame.lazy().select_exprs(outputs).collect(engine="cpu"),
    )
    var empty = ResidentFrame(frame.clear(), memory_limit_bytes=0)
    _check_extrema(
        empty.filter(keep).select(outputs),
        frame.clear().lazy().select_exprs(outputs).collect(engine="cpu"),
    )


# requires: metal
def test_resident_mixed_float64_numeric_text_and_pairs() raises:
    from dataframe import StringColumn, cov
    from dataframe_metal.resident import ResidentFrame
    from std.testing import assert_raises

    _ = require_metal()
    var a = List[Int32]()
    var b = List[Int32]()
    var f = List[Float32]()
    var d = List[Float64]()
    var valid = List[Bool]()
    var seen = List[Bool]()
    var labels = List[String]()
    for i in range(5006):
        a.append(Int32(i % 19 - 7))
        b.append(Int32(i % 19 + 2))
        f.append(Float32(i % 9 - 3))
        d.append(Float64(i % 113 - 11) * 0.125)
        valid.append(i % 9 != 0)
        seen.append(i % 13 != 3)
        labels.append("ok" if i % 3 else "skip")
    # Tied winners in different windows. Selected positions include nulls.
    d[2180] = 500
    d[4951] = 500
    var frame = DataFrame(
        [
            Series("s", StringColumn(labels^, seen)),
            Series("x", Column[Int32](a^, valid)),
            Series("y", Column[Int32](b^)),
            Series("f", Column[Float32](f^, seen)),
            Series("d", Column[Float64](d^, valid)),
        ]
    ).slice(3, 5003)
    var x = col("x")
    var y = col("y")
    var price = col("d")
    var label = col("s")
    var mixed: List[Expr] = [
        price.arg_max().alias("winner"),
        x.sum().alias("units"),
        price.mean().alias("avg"),
        col("f").min().alias("low"),
        label.null_count().alias("unknown"),
        price.sum(min_count=5004).alias("masked"),
        price.null_count().alias("missing"),
        price.max().alias("peak"),
        (x + y).sum().alias("combined"),
    ]
    var keep = label.str().starts_with("ok")
    var numeric = y > 3
    var wanted = (
        frame.lazy()
        .filter(keep)
        .filter(numeric)
        .select_exprs(mixed)
        .collect(engine="cpu")
    )
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        assert_true(
            snapshot.select(mixed).equals(
                frame.lazy().select_exprs(mixed).collect(engine="cpu")
            )
        )
        var actual = snapshot.filter(keep).select(
            mixed, predicate=numeric.copy()
        )
        assert_true(actual.equals(wanted))
        assert_true(
            snapshot.filter(y > 90)
            .select(mixed)
            .equals(
                frame.clear().lazy().select_exprs(mixed).collect(engine="cpu")
            )
        )
        assert_equal(snapshot.memory_info().live_reserved, live)
    var live = ResidentFrame(frame).memory_info().live_reserved
    var limited = ResidentFrame(frame, memory_limit_bytes=live + 8192)
    var before = limited.transfers()
    var actual = limited.filter(keep).select(mixed, predicate=numeric.copy())
    assert_true(actual.equals(wanted))
    assert_true(limited.transfers()[2] - before[2] > 10)
    var pairs: List[Expr] = [
        price.sum().alias("amount"),
        cov(x, y, ddof=0).alias("cov"),
        price.arg_min().alias("min_row"),
        label.count().alias("labels"),
    ]
    var selected = limited.filter(keep)
    for phase in range(2):
        if phase:
            pairs.append(col("f").var(0).alias("variance"))
        var reference = (
            frame.lazy().filter(keep).select_exprs(pairs).collect(engine="cpu")
        )
        var got = selected.select(pairs)
        assert_equal(got.columns(), reference.columns())
        for name in got.columns():
            if name == "cov" or name == "variance":
                assert_true(
                    abs(
                        got.item(0, name).float64()
                        - reference.item(0, name).float64()
                    )
                    < 1e-10
                )
            else:
                assert_true(got.column(name).equals(reference.column(name)))
    assert_equal(limited.memory_info().live_reserved, live)
    assert_true(limited.memory_info().peak_reserved <= live + 8192)
    var tiny = ResidentFrame(frame, memory_limit_bytes=live + 128)
    var launches = tiny.transfers()[2]
    with assert_raises(contains="budget"):
        _ = tiny.filter(label.is_not_null()).select(mixed)
    assert_equal(tiny.transfers()[2], launches)
    assert_equal(tiny.memory_info().live_reserved, live)
