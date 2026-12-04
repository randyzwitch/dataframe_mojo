"""Mixed numeric aggregates and ordered winners share one filtered tuple table."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Expr, Series, col
from dataframe_metal.mixed_ordered_plan import (
    plan_mixed_ordered,
    mixed_ordered_key,
)


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [7, 3, 7, 3, 7, 7, 0, 0, 3],
                    [True, True, True, True, True, True, False, False, True],
                ),
            ),
            Series("j", Column[Int64]([1, 0, 1, 0, 1, 1, 0, 0, 0])),
            Series(
                "v",
                Column[Int32](
                    [8, 0, 4, 2, 4, -1, 0, 0, -3],
                    [True, False, True, True, True, True, False, False, True],
                ),
            ),
            Series(
                "n",
                Column[Float32](
                    [3, 2, 8, 0, -2, 0, 6, 0, 10],
                    [True, True, True, False, True, False, True, False, True],
                ),
            ),
            Series(
                "keep",
                Column[Bool](
                    [False, True, True, True, True, True, True, True, False]
                ),
            ),
        ]
    )


def _outputs() -> List[Expr]:
    return [
        col("n").sum(min_count=2).alias("net"),
        col("v").first().alias("first"),
        col("n").mean().alias("mean"),
        col("v").arg_min().alias("rank"),
        col("n").count().alias("count"),
        col("v").last().alias("last"),
        col("v").drop_nulls().arg_min().alias("valid_rank"),
        col("v").arg_max().alias("max_rank"),
        col("keep").count().alias("kept"),
    ]


def test_metal_mixed_ordered_plan_shares_inputs_and_preserves_projection() raises:
    var frame = _frame()
    var base = frame.lazy().filter(col("keep"))
    var outputs = _outputs()
    for grouped in [False, True]:
        var q = base.group_by(["k", "j"]).agg(
            outputs
        ) if grouped else base.select_exprs(outputs)
        var plan = plan_mixed_ordered(q)
        assert_true(Bool(plan))
        assert_equal(len(plan.value().numeric.fields), 2)
        assert_equal(plan.value().numeric.stride, 33)
        assert_equal(len(plan.value().ordered.inputs), 3)
        assert_equal(plan.value().numeric.names[1], "first")
        assert_true(
            mixed_ordered_key(plan.value()).startswith("mixed_ordered_numeric:")
        )
    assert_false(Bool(plan_mixed_ordered(base.select(col("v").arg_max()))))
    assert_false(Bool(plan_mixed_ordered(base.select(col("n").sum()))))
    var unsupported: List[Expr] = [(col("n") + 1).sum(), col("v").first()]
    assert_false(Bool(plan_mixed_ordered(base.select_exprs(unsupported))))


# requires: metal
def test_metal_mixed_ordered_filtered_nullable_tuple_and_global() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.handoff import execute_timed

    _ = require_metal()
    var frame = _frame()
    var base = frame.lazy().filter(col("keep"))
    var outputs = _outputs()
    var keys: List[String] = ["k", "j"]
    var q = base.group_by(keys, maintain_order=True).agg(outputs)
    var unordered = base.group_by(keys).agg(outputs)
    var expected = DataFrame(
        [
            Series("k", Column[Int32]([3, 7, 0], [True, True, False])),
            Series("j", Column[Int64]([0, 1, 0])),
            Series("net", Column[Float32]([0, 6, 0], [False, True, False])),
            Series("first", Column[Int32]([0, 4, 0], [False, True, False])),
            Series("mean", Column[Float64]([2, 3, 6])),
            Series("rank", Column[UInt32]([1, 2, 0], [True, True, False])),
            Series("count", Column[Int64]([1, 2, 1])),
            Series("last", Column[Int32]([2, -1, 0], [True, True, False])),
            Series(
                "valid_rank", Column[UInt32]([0, 2, 0], [True, True, False])
            ),
            Series("max_rank", Column[UInt32]([1, 0, 0], [True, True, False])),
            Series("kept", Column[Int64]([2, 3, 2])),
        ]
    )
    assert_true(q.collect(engine="cpu").equals(expected))
    var expected_by_key = expected.sort(keys)
    assert_true(
        unordered.collect(engine="cpu").sort(keys).equals(expected_by_key)
    )
    for mapped in [False, True]:
        assert_true(execute_timed(q, zero_copy=mapped)[0].equals(expected))
        var unordered_execution = execute_timed(unordered, zero_copy=mapped)
        assert_true(unordered_execution[0].sort(keys).equals(expected_by_key))
        var global_query = base.select_exprs(outputs)
        var execution = execute_timed(global_query, zero_copy=mapped)
        ref result = execution[0]
        assert_true(result.equals(global_query.collect(engine="cpu")))
        assert_equal(result.column("rank").uint32().value(0), UInt32(4))
        assert_equal(result.column("valid_rank").uint32().value(0), UInt32(3))
        assert_equal(result.column("net").float32().value(0), Float32(14))
    for grouped in [False, True]:
        var rejected = frame.lazy().filter(col("k") > 100)
        var empty = rejected.group_by(["k", "j"]).agg(
            outputs
        ) if grouped else rejected.select_exprs(outputs)
        assert_true(execute_timed(empty)[0].equals(empty.collect(engine="cpu")))
        var zero = frame.slice(0, 0).lazy()
        var no_input = zero.group_by(["k", "j"]).agg(
            outputs
        ) if grouped else zero.select_exprs(outputs)
        assert_true(
            execute_timed(no_input)[0].equals(no_input.collect(engine="cpu"))
        )


# requires: metal
def test_metal_mixed_ordered_exact_aggregate_failure_replays_whole_query() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.handoff import execute_timed
    from dataframe_metal.accelerator.faults import is_data_fault

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("k", Column[Int32]([1, 1, 1])),
            Series("w", Column[Int64]([Int64.max, 1, 0])),
            Series(
                "f", Column[Float32]([Float32(1 << 60), 1, -Float32(1 << 60)])
            ),
        ]
    )
    for grouped in [False, True]:
        for overflow in [True, False]:
            var outputs: List[Expr] = [
                col("w")
                .sum()
                .alias("total") if overflow else col("f")
                .mean()
                .alias("avg"),
                col("w").last().alias("winner"),
            ]
            var base = frame.lazy()
            var q = base.group_by("k").agg(
                outputs
            ) if grouped else base.select_exprs(outputs)
            var failed = False
            try:
                _ = execute_timed(q)
            except error:
                assert_true(is_data_fault(error))
                failed = True
            assert_true(failed)
            if overflow:
                with assert_raises(contains="overflow"):
                    _ = q.collect(accelerator=runtime)
            else:
                assert_true(
                    q.collect(accelerator=runtime).equals(
                        q.collect(engine="cpu")
                    )
                )


# requires: metal
def test_metal_mixed_ordered_compact_slots_and_wide_integer_cancellation() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.ordered_reduce import execute_ordered

    _ = require_metal()
    var keys = List[Int32]()
    var values = List[Int64]()
    for i in range(12288):
        keys.append(Int32((i * 317) % 4096))
        values.append(
            Int64.max if i < 4096 else (Int64(1) if i < 8192 else -Int64.max)
        )
    var frame = DataFrame(
        [Series("k", Column[Int32](keys^)), Series("v", Column[Int64](values^))]
    )
    var outputs: List[Expr] = [
        col("v").sum().alias("net"),
        col("v").arg_min().alias("rank"),
        col("v").mean().alias("mean"),
        col("v").first().alias("first"),
    ]
    var query = frame.lazy().group_by("k", maintain_order=True).agg(outputs)
    var execution = execute_ordered(query)
    ref result = execution[0]
    assert_true(result.equals(query.collect(engine="cpu")))
    assert_equal(result.height(), 4096)
    for g in [0, 37, 4095]:
        assert_equal(
            result.column("k").int32().value(g), Int32((g * 317) % 4096)
        )
        assert_equal(result.column("net").int64().value(g), Int64(1))
        assert_equal(result.column("rank").uint32().value(g), UInt32(2))
        assert_equal(result.column("first").int64().value(g), Int64.max)


# requires: metal
def test_segmented_mixed_wide_tuple_float64_rank_and_shared_numeric_state() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.ordered_reduce import execute_ordered
    from tests.execution_modes.test_metal_float64_selection import _chunks
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var n = 2029
    var k = List[UInt64]()
    var j = List[UInt16]()
    var f = List[Float64]()
    var price = List[Float32]()
    var keep = List[Int32]()
    var valid_k = List[Bool]()
    var valid_f = List[Bool]()
    var valid_p = List[Bool]()
    var valid = List[Bool](length=n, fill=True)
    for i in range(n):
        k.append((UInt64(1) << 63) + UInt64(i % 7))
        j.append(UInt16(i % 3))
        f.append(Float64(i % 17) / 8.0)
        price.append(Float32((i % 11) - 5))
        keep.append(Int32(i % 4))
        valid_k.append(i % 19 != 3)
        valid_f.append(i % 5 != 0)
        valid_p.append(i % 13 != 4)
    var frame = DataFrame(
        [
            _chunks[DType.uint64]("k", k, valid_k, 193),
            _chunks[DType.uint16]("j", j, valid, 874),
            _chunks[DType.float64]("f", f, valid_f, 457),
            _chunks[DType.float32]("p", price, valid_p, 511),
            _chunks[DType.int32]("keep", keep, valid, 1171),
        ]
    )
    var outputs: List[Expr] = [
        col("f").first().alias("first"),
        col("p").sum(min_count=2).alias("net"),
        col("f").drop_nulls().arg_min().alias("rank"),
        col("p").count().alias("valid"),
        col("f").arg_max().alias("max_rank"),
        col("p").mean().alias("avg"),
        col("f").last().alias("last"),
    ]
    for grouped in [False, True]:
        var selected = frame.lazy().filter(col("keep") > 1)
        var query = selected.group_by(["k", "j"], maintain_order=True).agg(
            outputs
        ) if grouped else selected.select_exprs(outputs)
        var cpu = query.collect(engine="cpu")
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        var execution = execute_ordered(query)
        ref gpu = execution[0]
        assert_true(gpu.equals(cpu))
        assert_equal(gpu.height(), 24 if grouped else 1)
        assert_equal(
            gpu.item(0, "net").float32(), Float32(-10 if grouped else -18)
        )
        assert_equal(
            gpu.item(0, "valid").int64(), Int64(44 if grouped else 936)
        )
        assert_equal(
            gpu.item(0, "rank").uint32(), UInt32(11 if grouped else 13)
        )
        assert_equal(
            gpu.item(0, "max_rank").uint32(), UInt32(6 if grouped else 33)
        )
        assert_true(obs[].completed_launches.load() > 0)
        assert_equal(obs[].upload_bytes.load(), Int64(0))


# requires: metal
def test_segmented_mixed_fault_discards_ordered_tickets_before_public_replay() raises:
    from dataframe_metal.ordered_reduce import execute_ordered
    from dataframe_metal.accelerator.faults import is_data_fault
    from tests.execution_modes.test_metal_float64_selection import _chunks
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var valid = List[Bool](length=5, fill=True)
    var values: List[Float32] = [0, Float32(1 << 60), 1, -Float32(1 << 60), 0]
    var frame = DataFrame(
        [
            _chunks[DType.float32]("x", values, valid, 2),
            _chunks[DType.int32]("key", [1, 1, 1, 1, 1], valid, 4),
        ]
    )
    var outs: List[Expr] = [
        col("x").first().alias("first"),
        col("x").mean().alias("avg"),
    ]
    var q = frame.lazy().group_by("key").agg(outs)
    var fault = False
    try:
        _ = execute_ordered(q)
    except error:
        assert_true(is_data_fault(error))
        fault = True
    assert_true(fault)
    var cpu = q.collect(engine="cpu")
    assert_true(q.collect(accelerator=runtime).equals(cpu))
    var profiled = q.profile(accelerator=runtime)
    assert_true(profiled[0].equals(cpu))
    var discarded = False
    var used_group = False
    for row in range(profiled[1].height()):
        ref report = profiled[1]
        if not report.item(row, "result_used").bool():
            assert_equal(
                report.item(row, "execution_attempt").int64(), Int64(0)
            )
            discarded = True
        elif report.item(row, "operator").string().startswith("GROUP_BY "):
            assert_equal(
                report.item(row, "execution_attempt").int64(), Int64(1)
            )
            assert_equal(report.item(row, "result_device").string(), "cpu")
            assert_equal(
                report.item(row, "device_status").string(), "cpu_fallback"
            )
            assert_equal(
                report.item(row, "fallback_reason").string(),
                "data_fault_adjudication",
            )
            used_group = True
    assert_true(discarded and used_group)


# requires: metal
def test_segmented_mixed_capacity_retry_restarts_every_numeric_slot() raises:
    from std.random.philox import Random
    from dataframe_metal.group_properties import sample_group_tuples
    from dataframe_metal.ordered_reduce import execute_ordered
    from tests.execution_modes.test_metal_float64_selection import _chunks
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var n = 6144
    var sampled = List[Bool](length=n, fill=False)
    var rng = Random(seed=0x9E3779B97F4A7C15)
    for _ in range(4096):
        var random = rng.step()
        var draw = (UInt64(random[0]) << 32) | UInt64(random[1])
        sampled[Int(draw % UInt64(n))] = True
    # Make the hot key the first group even if row zero was never drawn.
    sampled[0] = True
    var key = List[Int32]()
    var value = List[Int32]()
    var hot_count = 0
    for i in range(n):
        hot_count += Int(sampled[i])
        key.append(0 if sampled[i] else Int32(i + 1))
        value.append(2)
    var valid = List[Bool](length=n, fill=True)
    var frame = DataFrame(
        [
            _chunks[DType.int32]("k", key, valid, 788),
            _chunks[DType.int32]("v", value, valid, 1333),
        ]
    )
    var names: List[String] = ["k"]
    var sample = sample_group_tuples(frame, names)
    var actual_groups = n - hot_count + 1
    assert_equal(sample.distinct, 1)
    assert_equal(sample.capacity(), 512)
    assert_true(actual_groups > sample.capacity())
    var outputs: List[Expr] = [
        col("v").sum().alias("total"),
        col("v").first().alias("first"),
    ]
    var q = frame.lazy().group_by("k", maintain_order=True).agg(outputs)
    var execution = execute_ordered(q)
    ref result = execution[0]
    assert_true(result.equals(q.collect(engine="cpu")))
    assert_equal(result.height(), actual_groups)
    assert_equal(result.item(0, "k").int32(), Int32(0))
    assert_equal(result.item(0, "total").int32(), Int32(2 * hot_count))
