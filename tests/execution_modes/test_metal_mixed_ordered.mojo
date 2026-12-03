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
    var q = base.group_by(["k", "j"]).agg(outputs)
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
    for mapped in [False, True]:
        assert_true(execute_timed(q, zero_copy=mapped)[0].equals(expected))
        var global_query = base.select_exprs(outputs)
        var result = execute_timed(global_query, zero_copy=mapped)[0]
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
    var query = frame.lazy().group_by("k").agg(outputs)
    var result = execute_ordered(query)[0]
    assert_true(result.equals(query.collect(engine="cpu")))
    assert_equal(result.height(), 4096)
    for g in [0, 37, 4095]:
        assert_equal(
            result.column("k").int32().value(g), Int32((g * 317) % 4096)
        )
        assert_equal(result.column("net").int64().value(g), Int64(1))
        assert_equal(result.column("rank").uint32().value(g), UInt32(2))
        assert_equal(result.column("first").int64().value(g), Int64.max)
