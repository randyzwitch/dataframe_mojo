"""Stable native ordered reductions: scalar ordering and schema admission."""
# contract-group: execution.backends
from std.memory import bitcast
from std.math import isnan
from std.testing import assert_true, assert_false, assert_equal
from dataframe import Column, DataFrame, DataType, Expr, Series, col
from dataframe.expr import FIRST, LAST, ARG_MIN, ARG_MAX
from dataframe_metal.ordered_plan import plan_ordered, ordered_key
from dataframe_metal.accelerator.gpu.ordered_value import (
    ordered_better,
    ordered_empty,
    ordered_ticket_row,
)


def test_metal_ordered_float_comparison_preserves_nan_zero_and_first_ties() raises:
    var values: List[UInt32] = [
        0,
        0x80000000,
        1,
        0x80000001,
        0x3F800000,
        0xBF800000,
        0x7F800000,
        0xFF800000,
        0x7F800001,
        0x7FC12345,
        0xFFC54321,
    ]
    for a in values:
        for b in values:
            var x = bitcast[DType.float32](a)
            var y = bitcast[DType.float32](b)
            for minimum in [False, True]:
                for row in [
                    UInt32(0),
                    UInt32(1),
                    UInt32(128),
                    UInt32(Int32.max - 1),
                ]:
                    var old_row = UInt32(64)
                    var expected: Bool
                    if isnan(x) or isnan(y):
                        expected = row < old_row if isnan(x) and isnan(
                            y
                        ) else not isnan(x)
                    elif x == y:
                        expected = row < old_row
                    else:
                        expected = x < y if minimum else x > y
                    assert_equal(
                        ordered_better(
                            UInt64(a), row, UInt64(b), old_row, 2, minimum
                        ),
                        expected,
                    )


def test_metal_ordered_integer_tickets_keep_full_width_and_empty_sentinels() raises:
    var values: List[Int64] = [Int64.min, -1, 0, 1, Int64.max]
    for a in values:
        for b in values:
            for minimum in [False, True]:
                for row in [UInt32(0), UInt32(128)]:
                    assert_equal(
                        ordered_better(
                            bitcast[DType.uint64](a),
                            row,
                            bitcast[DType.uint64](b),
                            64,
                            1,
                            minimum,
                        ),
                        row < 64 if a == b else a < b if minimum else a > b,
                    )
    var narrow: List[Int32] = [Int32.min, -1, 0, 1, Int32.max]
    for a in narrow:
        for b in narrow:
            assert_equal(
                ordered_better(
                    UInt64(bitcast[DType.uint32](a)),
                    1,
                    UInt64(bitcast[DType.uint32](b)),
                    2,
                    0,
                    True,
                ),
                a <= b,
            )
    for a in [UInt64(0), UInt64(1), UInt64(255)]:
        for b in [UInt64(0), UInt64(1), UInt64(255)]:
            assert_equal(
                ordered_better(a, 1, b, 2, 3, True), not Bool(a) or Bool(b)
            )
    for op in [FIRST, LAST, ARG_MIN, ARG_MAX]:
        assert_equal(ordered_ticket_row(ordered_empty(op), op), UInt32.max)
        for row in [UInt32(0), UInt32(127), UInt32(Int32.max - 1)]:
            assert_equal(ordered_ticket_row(row + 1, op), row)


def test_metal_ordered_native_plans_global_filtered_and_tuple_grouped() raises:
    var frame = DataFrame(
        [
            Series("n", Column[Int32]([1, 2, 3])),
            Series("w", Column[Int64]([1, 2, 3])),
            Series("f", Column[Float32]([1, 2, 3])),
            Series("b", Column[Bool]([True, False, True])),
            Series("k", Column[Int32]([1, 2, 1])),
            Series("j", Column[Int64]([0, 1, 0])),
        ]
    )
    for name in ["n", "w", "f", "b"]:
        var value = col(name)
        var outputs: List[Expr] = [
            value.first().alias("first"),
            value.last().alias("last"),
            value.arg_min().alias("min"),
            value.arg_max().alias("max"),
            value.first(ignore_nulls=True).alias("nonnull_first"),
            value.last(ignore_nulls=True).alias("nonnull_last"),
        ]
        for grouped in [False, True]:
            var selected = frame.lazy().filter(col("b") | (col("n") > 0))
            var query = selected.group_by(["k", "j"]).agg(
                outputs
            ) if grouped else selected.select_exprs(outputs)
            var plan = plan_ordered(query)
            assert_true(Bool(plan))
            assert_equal(len(plan.value().fields), 2)
            assert_equal(len(plan.value().outputs), 6)
            assert_equal(plan.value().fields[0].operations, UInt32(15))
            assert_equal(plan.value().fields[1].operations, UInt32(3))
            assert_equal(Bool(plan.value().keys), grouped)
            assert_true(Bool(ordered_key(plan.value())))
    assert_false(
        Bool(plan_ordered(frame.lazy().select((col("n") + 1).first())))
    )


# requires: metal
def test_metal_ordered_public_native_values_ties_nulls_and_filtered_positions() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.ordered_reduce import execute_ordered
    from dataframe_metal.handoff import execute_timed

    var runtime = require_metal()
    var first_nan = bitcast[DType.float32](UInt32(0x7FC12345))
    var second_nan = bitcast[DType.float32](UInt32(0xFFC54321))
    var negative_zero = bitcast[DType.float32](UInt32(0x80000000))
    var tiny = bitcast[DType.float32](UInt32(1))
    var frame = DataFrame(
        [
            Series(
                "n",
                Column[Int32](
                    [9, 4, 4, -2, -2, 1, 8, 3],
                    [False, True, True, True, True, True, False, True],
                ),
            ),
            Series(
                "w",
                Column[Int64](
                    [
                        Int64(1 << 60) + 9,
                        Int64(1 << 60) + 4,
                        Int64(1 << 60) + 4,
                        Int64(1 << 60) - 2,
                        Int64(1 << 60) - 2,
                        Int64(1 << 60) + 1,
                        Int64(1 << 60) + 8,
                        Int64(1 << 60) + 3,
                    ],
                    [False, True, True, True, True, True, False, True],
                ),
            ),
            Series(
                "f",
                Column[Float32](
                    [
                        first_nan,
                        negative_zero,
                        0,
                        tiny,
                        -tiny,
                        second_nan,
                        first_nan,
                        7,
                    ],
                    [True, True, True, True, True, True, True, False],
                ),
            ),
            Series(
                "b",
                Column[Bool](
                    [True, False, True, False, True, False, True, True],
                    [False, True, True, True, False, True, True, False],
                ),
            ),
            Series("p", Column[Int32]([0, 1, 0, 1, 1, 0, 1, 1])),
            Series(
                "k",
                Column[Int32](
                    [2, 1, 2, 1, 2, 1, 3, 3],
                    [True, True, True, True, True, True, False, False],
                ),
            ),
            Series(
                "j",
                Column[Int64](
                    [
                        Int64(1 << 60),
                        Int64(1 << 60) + 1,
                        Int64(1 << 60),
                        Int64(1 << 60) + 1,
                        Int64(1 << 60),
                        Int64(1 << 60) + 1,
                        Int64(1 << 60) + 2,
                        Int64(1 << 60) + 2,
                    ]
                ),
            ),
        ]
    )
    var chunked = List[Series]()
    for name in frame.columns():
        var value = frame.column(name)
        chunked.append(
            Series._from_chunks(
                [value.slice(0, 1), value.slice(1, 4), value.slice(5, 3)]
            )
        )
    frame = DataFrame(chunked^)
    for start in [0, 1, 5]:
        var window = frame.slice(start, frame.height() - start)
        for name in ["n", "w", "f", "b"]:
            var value = col(name)
            var outputs: List[Expr] = [
                value.first().alias("first"),
                value.last().alias("last"),
                value.first(ignore_nulls=True).alias("nonnull_first"),
                value.last(ignore_nulls=True).alias("nonnull_last"),
                value.arg_min().alias("minimum"),
                value.arg_max().alias("maximum"),
                value.drop_nulls().arg_min().alias("nonnull_minimum"),
                value.drop_nulls().arg_max().alias("nonnull_maximum"),
            ]
            for grouped in [False, True]:
                for filtered in [False, True]:
                    var selected = window.lazy().filter(
                        col("p") > 0
                    ) if filtered else window.lazy()
                    var query = selected.group_by(
                        ["k", "j"], maintain_order=True
                    ).agg(outputs) if grouped else selected.select_exprs(
                        outputs
                    )
                    var cpu = query.collect(engine="cpu")
                    assert_true(execute_ordered(query)[0].equals(cpu))
                    assert_true(execute_timed(query)[0].equals(cpu))
                    assert_true(query.collect(accelerator=runtime).equals(cpu))


def test_metal_ordered_payload_gather_preserves_bits_and_arbitrary_chunk_rows() raises:
    from std.testing import assert_raises
    from dataframe_metal.ordered_finish import _payload

    var nan = bitcast[DType.float32](UInt32(0x7FC12345))
    var zero = bitcast[DType.float32](UInt32(0x80000000))
    var left = Series("f", Column[Float32]([1, nan, 2], [True, True, False]))
    var right = Series("f", Column[Float32]([9, 8, zero]))
    var source = Series._from_chunks([left.slice(1, 2), right.slice(2, 1)])
    var tickets: List[UInt32] = [2, 0, UInt32.max, 1, 2]
    var result = _payload[DType.float32]("output", source, tickets)
    assert_equal(result.name(), "output")
    assert_equal(
        bitcast[DType.uint32](result.get(0).float32()), UInt32(0x80000000)
    )
    assert_equal(
        bitcast[DType.uint32](result.get(1).float32()), UInt32(0x7FC12345)
    )
    assert_true(result.get(2).is_null())
    assert_true(result.get(3).is_null())
    assert_equal(
        bitcast[DType.uint32](result.get(4).float32()), UInt32(0x80000000)
    )
    with assert_raises(contains="outside its native input"):
        _ = _payload[DType.float32]("output", source, [UInt32(3)])


def test_metal_ordered_payload_gather_packs_sliced_booleans_and_constant_chunks() raises:
    from dataframe.storage.boolean import BoolColumn
    from dataframe_metal.ordered_finish import _payload

    var head = Series(
        "b", BoolColumn([True, False, True, False], [True, True, True, False])
    )
    var tail = Series("b", BoolColumn._repeated(True, 1_000_000, True))
    var source = Series._from_chunks([head.slice(1, 3), tail^])
    var tickets: List[UInt32] = [500_000, 0, 1, UInt32.max, 2, 1, 0, 500_000, 1]
    var result = _payload[DType.bool]("winner", source, tickets)
    var expected = Series(
        "winner",
        BoolColumn(
            [True, False, True, False, False, True, False, True, True],
            [True, True, True, False, False, True, True, True, True],
        ),
    )
    assert_true(result.equals(expected))


def test_metal_compact_ordered_groups_with_sparse_qualifying_rows() raises:
    from dataframe.execution_observation import DeviceObservation
    from std.memory import ArcPointer
    from dataframe_metal.group_properties import sample_group_tuples
    from dataframe_metal.accelerator.gpu.target import METAL_TARGET
    from dataframe_metal.metal import MetalRuntime
    from dataframe_metal.ordered_reduce import execute_ordered

    var n = 16389
    var keys = List[Int32]()
    var right = List[Int64]()
    var payload = List[Int64]()
    var select = List[Int32]()
    var key_valid = List[Bool]()
    var val_valid = List[Bool]()
    for i in range(n):
        var k = (i * 37) % 4093
        keys.append(Int32(k))
        right.append(Int64(k % 5))
        key_valid.append(k % 31 != 0)
        payload.append((Int64(1) << 36) + Int64((i // 4093 + k) % 3))
        val_valid.append(k % 11 != 0 and i % 13 != 0)
        select.append(Int32(k % 97))
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^, key_valid)),
            Series("j", Column[Int64](right^)),
            Series("v", Column[Int64](payload^, val_valid)),
            Series("p", Column[Int32](select^)),
        ]
    )
    var names: List[String] = ["k", "j"]
    assert_true(sample_group_tuples(frame, names).capacity() >= 8192)
    for bound in [0, 3, 97]:
        var q = (
            frame.lazy()
            .filter(col("p") < bound)
            .group_by(names, maintain_order=True)
            .agg(
                [
                    col("v").first().alias("first"),
                    col("v").drop_nulls().last().alias("last"),
                    col("v").arg_min().alias("argmin"),
                    col("v").drop_nulls().arg_max().alias("argmax"),
                ]
            )
        )
        assert_true(Bool(plan_ordered(q)))
        comptime if METAL_TARGET:
            var expected = q.collect(engine="cpu")
            for mapped in [False, True]:
                var observed = ArcPointer(DeviceObservation())
                var query = q.copy()
                query._plan._device_observation = observed
                var actual = execute_ordered(query, mapped)
                assert_true(actual[0].equals(expected))
                # A global partial already contains its winners. The fused
                # rank path consumes them directly and skips one merge.
                assert_equal(
                    observed[].completed_launches.load(),
                    Int64(4 if mapped else 5),
                )
                assert_true(observed[].waits.load() >= 1)
                if mapped:
                    assert_equal(observed[].download_bytes.load(), Int64(0))
                else:
                    assert_true(observed[].download_bytes.load() > 0)
            assert_true(q.collect(accelerator=MetalRuntime()).equals(expected))
