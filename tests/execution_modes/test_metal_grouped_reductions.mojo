"""Bounded grouped reductions accept native tuple keys without scanning."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_false
from dataframe import Column, DataFrame, Series, Expr, col
from dataframe_metal.group_plan import plan_grouped, grouped_key


def _numbers(
    kind: Int, name: String, values: List[Int64], valid: List[Bool]
) raises -> Series:
    if kind == 0:
        var narrowed = List[Int32]()
        for value in values:
            narrowed.append(Int32(value))
        return Series(name, Column[Int32](narrowed^, valid))
    if kind == 1:
        return Series(name, Column[Int64](values.copy(), valid))
    var narrowed = List[Float32]()
    for value in values:
        narrowed.append(Float32(value))
    return Series(name, Column[Float32](narrowed^, valid))


def test_metal_grouped_reduction_schema_and_predicate_programs() raises:
    var frame = DataFrame(
        [
            Series("k", Column[Int64]([0, 1, 0])),
            Series("v", Column[Float32]([2, 3, 4])),
            Series("p", Column[Int32]([1, 2, 3])),
            Series("s", Column[String](["a", "b", "a"])),
        ]
    )
    var outputs = List[Expr](
        [
            col("v").sum().alias("s"),
            col("v").count().alias("n"),
            col("v").mean().alias("avg"),
            col("v").min().alias("lo"),
            col("v").max().alias("hi"),
        ]
    )
    var query = frame.lazy().group_by("k", maintain_order=True).agg(outputs)
    var matched = plan_grouped(query)
    assert_true(Bool(matched))
    assert_equal(matched.value().key, "k")
    assert_equal(len(matched.value().selected.bundle.fields), 1)
    assert_equal(len(matched.value().selected.program.clauses), 0)
    assert_equal(matched.value().selected.program.truth[0], UInt32(1))
    assert_true(
        grouped_key(matched.value()).startswith(
            "grouped_reductions:v3:local_updates:"
        )
    )
    var filtered = (
        frame.lazy()
        .filter((col("p") > 1) | col("v").is_null())
        .group_by("k")
        .agg(outputs)
    )
    var selected = plan_grouped(filtered)
    assert_true(Bool(selected))
    assert_equal(len(selected.value().selected.program.clauses), 2)
    assert_false(grouped_key(matched.value()) == grouped_key(selected.value()))
    var counted = plan_grouped(frame.lazy().group_by("k").len())
    assert_true(Bool(counted))
    assert_equal(counted.value().row_counts[0], "len")
    assert_true(Bool(plan_grouped(frame.lazy().group_by("v").agg(outputs))))
    assert_false(Bool(plan_grouped(frame.lazy().group_by("s").agg(outputs))))
    assert_true(
        Bool(plan_grouped(frame.lazy().group_by(["k", "p"]).agg(outputs)))
    )
    assert_false(
        Bool(
            plan_grouped(
                frame.lazy().group_by("k").agg(col("v").sum().alias("k"))
            )
        )
    )


def test_metal_grouped_partial_finish_retains_wide_sums_and_null_group() raises:
    from std.memory import bitcast
    from dataframe_metal.group_finish import finish_grouped
    from dataframe_metal.accelerator.gpu.group_hash import GROUP_SLOTS
    from dataframe_metal.accelerator.gpu.group_state import GROUP_STATE_WORDS

    var frame = DataFrame(
        [
            Series("k", Column[Int64]([0, 9], [False, True])),
            Series("v", Column[Int64]([0, 0])),
        ]
    )
    var matched = plan_grouped(
        frame.lazy()
        .group_by("k")
        .agg(
            [
                col("v").sum().alias("s"),
                col("v").count().alias("n"),
                col("v").mean().alias("avg"),
                col("v").min().alias("lo"),
                col("v").max().alias("hi"),
            ]
        )
    )
    assert_true(Bool(matched))
    var first = List[UInt32](length=GROUP_SLOTS, fill=UInt32.max)
    first[0] = 0
    first[9] = 1
    var counts = List[UInt32](length=GROUP_SLOTS * 2, fill=0)
    var states = List[UInt32](
        length=GROUP_SLOTS * 2 * GROUP_STATE_WORDS, fill=0
    )
    var extrema = List[Int64](length=GROUP_SLOTS * 2 * 2, fill=0)
    for slot in [0, 9]:
        for block in range(2):
            var index = slot * 2 + block
            var at = index * GROUP_STATE_WORDS
            var sum = Int128(3)
            var count = 1
            var low = Int64(3)
            var high = Int64(3)
            if slot == 0:
                sum = Int128(Int64.max) + 7 if block == 0 else -Int128(
                    Int64.max
                )
                count = 2 if block == 0 else 1
                low = Int64(7) if block == 0 else -Int64.max
                high = Int64.max if block == 0 else -Int64.max
            counts[index] = UInt32(count)
            states[at] = UInt32(count)
            states[at + 1] = UInt32(sum)
            states[at + 2] = UInt32(sum >> 32)
            states[at + 3] = UInt32(sum >> 64)
            states[at + 4] = 0
            states[at + 5] = 0
            extrema[index * 2] = low
            extrema[index * 2 + 1] = high
    var answer = finish_grouped(
        matched.value(), frame, 2, first, counts, states, extrema
    )
    assert_equal(answer.height(), 2)
    assert_true(answer.item(0, "k").is_null())
    assert_equal(answer.item(0, "s").int64(), Int64(7))
    assert_equal(answer.item(0, "n").int64(), Int64(3))
    assert_equal(answer.item(0, "avg").float64(), Float64(7) / 3)
    assert_equal(answer.item(0, "lo").int64(), -Int64.max)
    assert_equal(answer.item(0, "hi").int64(), Int64.max)
    assert_equal(answer.item(1, "k").int64(), Int64(9))
    assert_equal(answer.item(1, "s").int64(), Int64(6))
    var original_keys = frame.column("k").numeric[DType.int64]()
    for chunk in answer.column("k").chunks():
        assert_false(
            chunk.numeric[DType.int64]()._shares_buffers_with(original_keys)
        )


def test_metal_grouped_cost_properties_distinguish_cardinality_and_skew() raises:
    from dataframe_metal.group_properties import group_properties

    var uniform = List[Int32]()
    var distinct = List[Int32]()
    var skewed = List[Int32]()
    for i in range(256):
        uniform.append(Int32(i % 16))
        distinct.append(Int32(i))
        skewed.append(Int32(0 if i < 240 else i - 240))
    var low = DataFrame([Series("k", Column[Int32](uniform.copy()))])
    var high = DataFrame([Series("k", Column[Int32](distinct^))])
    var hot = DataFrame([Series("k", Column[Int32](skewed^))])
    var nulls = DataFrame(
        [
            Series(
                "k", Column[Int32](uniform^, List[Bool](length=256, fill=False))
            )
        ]
    )
    assert_equal(
        group_properties(low.lazy(), "k"),
        ":sample:v1:philox:groups16:hot1:null0",
    )
    assert_equal(
        group_properties(high.lazy(), "k"),
        ":sample:v1:philox:groups256:hot1:null0",
    )
    assert_equal(
        group_properties(hot.lazy(), "k"),
        ":sample:v1:philox:groups16:hot8:null0",
    )
    assert_equal(
        group_properties(nulls.lazy(), "k"),
        ":sample:v1:philox:groups1:hot8:null8",
    )


def test_metal_grouped_final_keys_do_not_retain_source_buffers() raises:
    from dataframe_metal.group_finish import finish_grouped

    for kind in range(2):
        var frame = DataFrame(
            [
                _numbers(
                    kind,
                    "k",
                    List[Int64]([Int64(3), 4]),
                    List[Bool]([True, False]),
                ),
                Series("v", Column[Int64]([1, 2])),
            ]
        )
        var matched = plan_grouped(
            frame.lazy().group_by("k").agg(col("v").count().alias("n"))
        )
        assert_true(Bool(matched))
        var first = List[UInt32]([UInt32(0), 1])
        var counts = List[UInt32]([UInt32(1), 1])
        var states = List[UInt32](length=64, fill=0)
        states[0] = 1
        states[32] = 1
        states[4] = UInt32.max
        states[36] = UInt32.max
        var answer = finish_grouped(
            matched.value(),
            frame,
            1,
            first,
            counts,
            states,
            List[Int64](length=4, fill=0),
        )
        assert_equal(answer.height(), 2)
        assert_true(answer.item(1, "k").is_null())
        var empty = finish_grouped(
            matched.value(),
            frame,
            0,
            List[UInt32](),
            List[UInt32](),
            List[UInt32](),
            List[Int64](),
        )
        assert_equal(empty.height(), 0)
        assert_equal(empty.column("k").dtype(), frame.column("k").dtype())
        for result in [answer^, empty^]:
            for chunk in result.column("k").chunks():
                if kind == 0:
                    assert_false(
                        chunk.numeric[DType.int32]()._shares_buffers_with(
                            frame.column("k").numeric[DType.int32]()
                        )
                    )
                else:
                    assert_false(
                        chunk.numeric[DType.int64]()._shares_buffers_with(
                            frame.column("k").numeric[DType.int64]()
                        )
                    )


def test_metal_grouped_layout_key_includes_the_group_key_column() raises:
    from dataframe_metal.calibration import shape_key

    var keys = Series("k", Column[Int32]([0, 1, 2, 3]))
    var values = Series("v", Column[Float32]([2, 3, 4, 5]))
    var flat = (
        DataFrame([keys.copy(), values.copy()])
        .lazy()
        .group_by("k")
        .agg(col("v").sum())
    )
    var chunked = (
        DataFrame(
            [
                Series._from_chunks([keys.slice(0, 1), keys.slice(1, 3)]),
                values.copy(),
            ]
        )
        .lazy()
        .group_by("k")
        .agg(col("v").sum())
    )
    var plan = plan_grouped(flat)
    assert_true(Bool(plan))
    var operator = grouped_key(plan.value())
    assert_false(shape_key(flat, operator) == shape_key(chunked, operator))


def test_metal_grouped_normalization_inlines_values_without_replacing_keys() raises:
    from dataframe_metal.region_plan import normalize_region

    var frame = DataFrame(
        [
            Series("k", Column[Int32]([0, 1, 0])),
            Series("v", Column[Float32]([2, 3, 4])),
        ]
    )
    var query = (
        frame.lazy()
        .with_columns([(col("v") * 2).alias("x")])
        .with_columns([(col("x") - 1).alias("y")])
        .group_by("k", maintain_order=True)
        .agg(col("y").sum())
    )
    var normalized = normalize_region(query)
    assert_true(Bool(normalized))
    assert_true(Bool(plan_grouped(normalized.value())))
    var changed_key = (
        frame.lazy()
        .with_columns([(col("k") + 1).alias("k")])
        .group_by("k")
        .agg(col("k").sum())
    )
    assert_false(Bool(normalize_region(changed_key)))


# requires: metal
def test_metal_grouped_reductions_null_keys_values_extrema_and_order() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.handoff import execute_timed

    var runtime = require_metal()
    for kind in range(3):
        var key_kind = 0 if kind == 0 else 1
        var low = Int64(Int32.min) if key_kind == 0 else Int64.min
        var high = Int64(Int32.max) if key_kind == 0 else Int64.max
        var source = DataFrame(
            [
                _numbers(
                    key_kind,
                    "k",
                    List[Int64]([Int64(9), low, high, low, 0, high, 0, 9]),
                    List[Bool](
                        [True, True, True, True, False, True, False, True]
                    ),
                ),
                _numbers(
                    kind,
                    "v",
                    List[Int64]([Int64(99), 2, 3, 4, 5, 6, 7, 99]),
                    List[Bool](
                        [True, True, True, False, True, True, True, True]
                    ),
                ),
                Series("p", Column[Int32]([-1, 0, 1, 2, 3, 4, 5, -1])),
            ]
        )
        var sliced = source.slice(1, 6)
        var chunks = List[Series]()
        for name in ["k", "v", "p"]:
            var split = 2 if name == "k" else 3 if name == "v" else 4
            chunks.append(
                Series._from_chunks(
                    [
                        sliced.column(name).slice(0, split),
                        sliced.column(name).slice(split, 6 - split),
                    ]
                )
            )
        var chunked = DataFrame(chunks^)
        for frame in [sliced^, chunked^]:
            for filtered in [False, True]:
                var offered = frame.lazy()
                if filtered:
                    offered = offered.filter(col("p") >= 1)
                var query = offered.group_by("k", maintain_order=True).agg(
                    [
                        col("v").sum().alias("s"),
                        col("v").count().alias("n"),
                        col("v").mean().alias("avg"),
                        col("v").min().alias("lo"),
                        col("v").max().alias("hi"),
                    ]
                )
                var all = List[Bool]([True, True, True])
                var nonempty = List[Bool]([True, not filtered, True])
                var expected = DataFrame(
                    [
                        _numbers(
                            key_kind,
                            "k",
                            List[Int64](
                                [
                                    high if filtered else low,
                                    low if filtered else high,
                                    0,
                                ]
                            ),
                            List[Bool]([True, True, False]),
                        ),
                        # A sum of Int32 values is Int64.
                        _numbers(
                            1 if kind == 0 else kind,
                            "s",
                            List[Int64](
                                [
                                    Int64(9 if filtered else 2),
                                    Int64(0 if filtered else 9),
                                    12,
                                ]
                            ),
                            all,
                        ),
                        Series(
                            "n",
                            Column[Int64](
                                [
                                    Int64(2 if filtered else 1),
                                    Int64(0 if filtered else 2),
                                    2,
                                ]
                            ),
                        ),
                        Series(
                            "avg",
                            Column[Float64](
                                [
                                    Float64(4.5 if filtered else 2.0),
                                    Float64(0.0 if filtered else 4.5),
                                    6,
                                ],
                                nonempty,
                            ),
                        ),
                        _numbers(
                            kind,
                            "lo",
                            List[Int64](
                                [
                                    Int64(3 if filtered else 2),
                                    Int64(0 if filtered else 3),
                                    5,
                                ]
                            ),
                            nonempty,
                        ),
                        _numbers(
                            kind,
                            "hi",
                            List[Int64](
                                [
                                    Int64(6 if filtered else 2),
                                    Int64(0 if filtered else 6),
                                    7,
                                ]
                            ),
                            nonempty,
                        ),
                    ]
                )
                for copied in [False, True]:
                    assert_true(
                        execute_timed(query, zero_copy=not copied)[0].equals(
                            expected
                        )
                    )
                assert_true(query.collect(accelerator=runtime).equals(expected))
                var count = offered.group_by("k", maintain_order=True).len()
                var counted = execute_timed(count)[0].copy()
                assert_equal(counted.height(), 3)
                assert_equal(counted.item(0, "len").int64(), Int64(2))
                assert_equal(
                    counted.item(1, "len").int64(), Int64(1 if filtered else 2)
                )
                assert_equal(counted.item(2, "len").int64(), Int64(2))


# requires: metal
def test_metal_grouped_four_values_eight_inputs_and_independent_key() raises:
    from tests.support.metal_outcomes import require_metal
    from tests.support.metal_matrix_reference import (
        matrix_frame,
        matrix_expressions,
        matrix_reference,
    )
    from dataframe_metal.handoff import execute_timed

    var runtime = require_metal()
    var expected = matrix_reference(True)
    for fragmented in [False, True]:
        var frame = matrix_frame(fragmented)
        var query = (
            frame.lazy()
            .filter((col("p") > 0) | col("p").is_null())
            .group_by("k", maintain_order=True)
            .agg(matrix_expressions())
        )
        for copied in [False, True]:
            assert_true(
                execute_timed(query, zero_copy=not copied)[0].equals(expected)
            )
        assert_true(query.collect(accelerator=runtime).equals(expected))


# requires: metal
def test_metal_grouped_cardinality_limit_empty_inputs_and_count_rows() raises:
    from std.testing import assert_raises
    from tests.support.metal_outcomes import require_metal, same_outcome
    from dataframe_metal.handoff import execute_timed

    var runtime = require_metal()
    for distinct in [256, 257, 4096]:
        var keys = List[Int32]()
        var values = List[Int64]()
        for row in range(distinct):
            keys.append(Int32(row))
            values.append(Int64(row + 1))
        var frame = DataFrame(
            [
                Series("k", Column[Int32](keys^)),
                Series("v", Column[Int64](values^)),
            ]
        )
        var query = (
            frame.lazy()
            .group_by("k", maintain_order=True)
            .agg(
                [
                    col("v").sum().alias("s"),
                    col("v").count().alias("n"),
                    col("v").min().alias("lo"),
                    col("v").max().alias("hi"),
                ]
            )
        )
        var answer = execute_timed(query)[0].copy()
        assert_equal(answer.height(), distinct)
        for row in range(distinct):
            assert_equal(answer.item(row, "k").int32(), Int32(row))
            assert_equal(answer.item(row, "s").int64(), Int64(row + 1))
            assert_equal(answer.item(row, "n").int64(), Int64(1))
        assert_true(query.collect(accelerator=runtime).equals(answer))
        var empty = (
            frame.slice(0, 0)
            .lazy()
            .group_by("k")
            .agg(
                [
                    col("v").sum(min_count=1).alias("s"),
                    col("v").mean().alias("avg"),
                    col("v").min().alias("lo"),
                    col("v").count().alias("n"),
                ]
            )
        )
        assert_equal(execute_timed(empty)[0].height(), 0)
        assert_true(
            empty.collect(accelerator=runtime).equals(
                empty.collect(engine="cpu")
            )
        )
    var nulls = DataFrame(
        [
            Series("k", Column[Int32]([0, 0, 0], [False, False, False])),
            Series("v", Column[Int64]([0, 0, 0], [False, False, False])),
        ]
    )
    var count = nulls.lazy().group_by("k").len()
    assert_equal(execute_timed(count)[0].item(0, "len").int64(), Int64(3))
    assert_true(execute_timed(count)[0].item(0, "k").is_null())


# requires: metal
def test_metal_grouped_faults_predicate_masks_and_ieee_adjudication() raises:
    from std.memory import bitcast
    from std.testing import assert_raises
    from tests.support.metal_outcomes import require_metal, same_outcome
    from dataframe_metal.handoff import execute_timed

    var runtime = require_metal()
    for kind in range(2):
        var value = Series(
            "v", Column[Int32]([Int32.max, 1])
        ) if kind == 0 else Series("v", Column[Int64]([Int64.max, 1]))
        var frame = DataFrame(
            [
                Series("k", Column[Int32]([0, 1])),
                value^,
                Series("p", Column[Int32]([0, 1])),
            ]
        )
        var expression = (col("v") + 1) * 2
        var fault = frame.lazy().group_by("k").agg(expression.count())
        with assert_raises(contains="checked-value"):
            _ = execute_timed(fault)
        same_outcome(fault)
        var safe = (
            frame.lazy()
            .filter(col("p") > 0)
            .group_by("k")
            .agg(expression.sum().alias("s"))
        )
        var answer = execute_timed(safe)[0].copy()
        assert_equal(answer.height(), 1)
        assert_equal(answer.item(0, "s").int64(), Int64(4))
    var tiny = bitcast[DType.float32](UInt32(1))
    var small = DataFrame(
        [
            Series("k", Column[Int32]([0, 0])),
            Series("f", Column[Float32]([tiny, tiny])),
        ]
    )
    var value = (col("f") * 0.5) + 1
    var underflow = small.lazy().group_by("k").agg(value.sum())
    with assert_raises(contains="checked-value"):
        _ = execute_timed(underflow)
    same_outcome(underflow)
    var counted = small.lazy().group_by("k").agg(value.count().alias("n"))
    assert_equal(execute_timed(counted)[0].item(0, "n").int64(), Int64(2))
    var nan = bitcast[DType.float32](UInt32(0x7FC00017))
    var zero = bitcast[DType.float32](UInt32(0x80000000))
    var ieee = DataFrame(
        [
            Series("k", Column[Int32]([0, 0, 1, 1])),
            Series("f", Column[Float32]([nan, nan, zero, 0])),
        ]
    )
    var extrema = (
        ieee.lazy()
        .group_by("k")
        .agg([col("f").min().alias("lo"), col("f").max().alias("hi")])
    )
    with assert_raises(contains="CPU"):
        _ = execute_timed(extrema)
    same_outcome(extrema)
    var count = (
        ieee.lazy()
        .group_by("k", maintain_order=True)
        .agg(col("f").count().alias("n"))
    )
    var answer = execute_timed(count)[0].copy()
    assert_equal(answer.item(0, "n").int64(), Int64(2))
    assert_equal(answer.item(1, "n").int64(), Int64(2))


# requires: metal
def test_metal_grouped_shared_key_mapping_and_scratch_budget_lifetime() raises:
    from std.testing import assert_raises
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.group_plan import plan_grouped
    from dataframe_metal.group_reduce import _scan_grouped
    from dataframe_metal.accelerator.gpu.query_scope import (
        Scope,
        shared_service,
    )
    from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings

    _ = require_metal()
    var frame = DataFrame([Series("k", Column[Int32]([0, 1, 0, 1]))])
    var matched = plan_grouped(frame.lazy().group_by("k").len())
    assert_true(Bool(matched))
    var scope = Scope(service=shared_service())
    var timings = HandoffTimings()
    var result = _scan_grouped[1, 0, 1](
        matched.value(), frame, scope, False, timings
    )
    assert_equal(scope.transfers()[0], 16)
    assert_equal(scope.info()[0], 0)
    var peak = scope.info()[1]
    assert_true(peak > 16)
    scope.mark_success()
    _ = scope^
    var limited = Scope(budget=peak - 1, service=shared_service())
    with assert_raises(contains="memory budget"):
        _ = _scan_grouped[1, 0, 1](
            matched.value(), frame, limited, False, timings
        )
    assert_equal(limited.info()[0], 0)
    _ = result^


def test_metal_grouped_flat_outputs_preserve_global_finish_semantics() raises:
    from dataframe import DataType
    from dataframe.expr import COUNT, MEAN, SUM
    from dataframe_metal.composition_plan import plan_composition
    from dataframe_metal.composition_reduce import finish_composition
    from dataframe_metal.group_output import GroupOutput
    from dataframe_metal.accelerator.gpu.float_predicate import _ordered
    from std.memory import bitcast

    for kind in range(3):
        var source = _numbers(kind, "v", [0], [True])
        var matched = plan_composition(
            DataFrame([source^])
            .lazy()
            .select_exprs(
                [
                    col("v").sum().alias("s"),
                    col("v").count().alias("n"),
                    col("v").mean().alias("avg"),
                    col("v").min().alias("lo"),
                    col("v").max().alias("hi"),
                    col("v").sum(min_count=4).alias("minimum_count"),
                ]
            )
        )
        assert_true(Bool(matched))
        ref bundle = matched.value()
        var dtype = bundle.fields[0].dtype
        var outputs = List[GroupOutput]()
        var references = List[List[Series]]()
        for output in bundle.outputs:
            outputs.append(GroupOutput(output, dtype, False))
            references.append(List[Series]())
        for sample in range(3):
            var total = Int128(7 if sample == 0 else 0 if sample == 1 else -9)
            var count = 3 if sample == 0 else 0 if sample == 1 else 2
            var lo = Int64(-2 if sample == 0 else 0 if sample == 1 else -7)
            var hi = Int64(5 if sample == 0 else 0 if sample == 1 else -2)
            if dtype == DataType.FLOAT32:
                lo = Int64(_ordered(bitcast[DType.uint32](Float32(lo))))
                hi = Int64(_ordered(bitcast[DType.uint32](Float32(hi))))
            var reference = finish_composition(
                bundle,
                (
                    List[Int128]([total]),
                    List[Float64]([total.cast[DType.float64]()]),
                    List[Int]([count]),
                ),
                List[Int64]([lo, hi, Int64(count), Int64(0)]),
            )
            for i in range(len(outputs)):
                outputs[i].append(
                    total,
                    total.cast[DType.float64](),
                    count,
                    lo,
                    hi,
                    count,
                    UInt32(0),
                    count + 1,
                )
                references[i].append(reference.column(bundle.outputs[i].name))
        var flat = List[Series]()
        var expected = List[Series]()
        for i in range(len(bundle.outputs)):
            var column = outputs.pop(0).finish()
            assert_equal(len(column.chunks()), 1)
            flat.append(column^)
            expected.append(Series._from_chunks(references[i]))
        assert_true(DataFrame(flat^).equals(DataFrame(expected^)))
        # Empty output still has the correct dtype for each aggregate.
        for output in bundle.outputs:
            var empty = GroupOutput(output, dtype, False).finish()
            assert_equal(len(empty), 0)
            var expected_dtype = dtype
            if output.op == COUNT:
                expected_dtype = DataType.INT64
            elif output.op == MEAN:
                expected_dtype = DataType.FLOAT64
            elif output.op == SUM:
                expected_dtype = dtype.sum_type()
            assert_equal(empty.dtype(), expected_dtype)


def test_metal_grouped_flat_outputs_keep_faults_and_row_counts() raises:
    from dataframe import DataType
    from dataframe.expr import SUM, MIN, COUNT
    from dataframe_metal.multi_plan import ReductionOutput
    from dataframe_metal.group_output import GroupOutput
    from std.testing import assert_raises

    var rows = GroupOutput(
        ReductionOutput(0, "len", COUNT, 0), DataType.INT64, True
    )
    rows.append(0, 0, 0, 0, 0, 0, 0, 17)
    assert_equal(rows^.finish().get(0).int64(), Int64(17))
    var narrow = GroupOutput(
        ReductionOutput(0, "s", SUM, 4), DataType.INT32, False
    )
    # An Int32 column's sums are Int64: a total past Int32 is a value, and
    # one past Int64 still raises unless min_count masks it.
    var past32 = Int128(Int32.max) + 1
    var past64 = Int128(Int64.max) + 1
    narrow.append(past64, 0, 3, 0, 0, 0, 0, 3)
    narrow.append(past32, 0, 4, 0, 0, 0, 0, 4)
    with assert_raises(contains="int64 expression sum overflow"):
        narrow.append(past64, 0, 4, 0, 0, 0, 0, 4)
    var masked = narrow^.finish()
    assert_equal(masked.dtype(), DataType.INT64)
    assert_equal(masked.null_count(), 1)
    assert_equal(masked.get(1).int64(), Int64(Int32.max) + 1)
    var wide = GroupOutput(
        ReductionOutput(0, "s", SUM, 0), DataType.INT64, False
    )
    with assert_raises(contains="int64 expression sum overflow"):
        wide.append(Int128(Int64.min) - 1, 0, 1, 0, 0, 0, 0, 1)
    var nan = GroupOutput(
        ReductionOutput(0, "lo", MIN, 0), DataType.FLOAT32, False
    )
    with assert_raises(contains="all-NaN Float32 extrema"):
        nan.append(0, 0, 3, 0, 0, 0, 1, 3)
    var zeros = GroupOutput(
        ReductionOutput(0, "lo", MIN, 0), DataType.FLOAT32, False
    )
    with assert_raises(contains="mixed signed-zero extrema"):
        zeros.append(0, 0, 2, Int64(0x80000000), 0, 2, 6, 2)


def test_metal_grouped_large_result_order_uses_first_selected_row() raises:
    from dataframe_metal.group_output import group_order

    for groups in [0, 1, 16, 256, 257, 65536]:
        var first = List[UInt32](length=groups * 2, fill=UInt32.max)
        for i in range(groups):
            var ordinal = (i * 40503) % 65536
            first[i * 2] = (UInt32(ordinal) << 15) + 3
        var ordered = group_order(first)
        assert_equal(len(ordered), groups)
        var seen = List[Bool](length=groups, fill=False)
        for i in range(groups):
            var slot = ordered[i]
            assert_equal(slot % 2, 0)
            assert_false(seen[slot // 2])
            seen[slot // 2] = True
            if i:
                assert_true(first[ordered[i - 1]] < first[slot])
        for present in seen:
            assert_true(present)


def test_metal_group_order_preserves_ties_across_unsigned_ticket_range() raises:
    from dataframe_metal.group_output import group_order

    # Empty slots can appear anywhere. Equal first rows retain slot order.
    var tickets: List[UInt32] = [
        0,
        0x0000_FF00,
        0x00FF_0000,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFE,
    ]
    var first = List[UInt32](length=8192, fill=UInt32.max)
    for slot in range(1, len(first), 3):
        first[slot] = tickets[(slot // 3 * 5 + 2) % len(tickets)]
    var expected = List[Int]()
    for ticket in tickets:
        for slot in range(len(first)):
            if first[slot] == ticket:
                expected.append(slot)
    assert_equal(group_order(first), expected)


def test_grouped_float_bins_preserve_proven_sums_and_replay_boundary() raises:
    from std.testing import assert_raises
    from std.memory import bitcast
    from dataframe_metal.exact_float import finish_float_bins
    from dataframe_metal.group_finish import (
        _finish_group_float,
        GROUP_NONFINITE_FLOAT,
        GROUP_ROUNDED_FLOAT,
    )

    # Ten signed inputs across a window that fits the exact-width proof.
    # Shift through every limb boundary, including subnormal contributions.
    for least in range(230):
        for width in [1, 17, 33, 49]:
            var greatest = least + width - 1
            var bins = List[Int128](length=9, fill=0)
            for i in range(10):
                var bit = least + (i * (width - 1)) // 9
                var sign = Int128(-1 if i % 3 == 0 else 1)
                bins[bit // 32] += sign << Int128(bit % 32)
            var actual = _finish_group_float(bins, 10, least, greatest, 0)
            var expected = finish_float_bins(bins, False, False, False)
            assert_equal(
                bitcast[DType.uint64](actual), bitcast[DType.uint64](expected)
            )
    var empty = List[Int128](length=9, fill=0)
    assert_equal(_finish_group_float(empty, 0, 512, 0, 0), Float64(0))
    with assert_raises(contains=GROUP_ROUNDED_FLOAT):
        _ = _finish_group_float(empty, 10, 0, 49, 0)
    for flags in [UInt32(1), 2, 4, 6]:
        with assert_raises(contains=GROUP_NONFINITE_FLOAT):
            _ = _finish_group_float(empty, 1, 0, 52, flags)


# requires: metal
def test_metal_direct_group_spills_source_positions_under_budget() raises:
    from std.memory import ArcPointer
    from std.testing import assert_raises
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.handoff import execute_timed
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    # The full owners exceed the budget. Keys differ only in high bits
    # and validity. Every group recurs in several input pages.
    var groups = List[Int64]()
    var present = List[Bool]()
    var amounts = List[Int64]()
    var valid = List[Bool]()
    for i in range(9000):
        groups.append(Int64(212 - i % 213) << 39)
        present.append(i % 37 != 1)
        amounts.append((Int64(i % 5 - 2) << 39) + Int64(i))
        valid.append(i % 213 != 17 and i % 19 != 0)
    var input = DataFrame(
        [
            Series("g", Column[Int64](groups^, present)),
            Series("v", Column[Int64](amounts^, valid)),
        ]
    ).slice(5, 1901)
    var q = (
        input.lazy()
        .group_by("g", maintain_order=True)
        .agg(
            [
                col("v").min().alias("low"),
                col("v").max().alias("high"),
                col("v").sum(min_count=1).alias("total"),
                col("v").len().alias("rows"),
                col("v").count().alias("valid"),
                col("v").null_count().alias("missing"),
            ]
        )
    )
    var expected = q.collect(engine="cpu", streaming=False, optimize=False)
    var obs = ArcPointer(DeviceObservation())
    q._plan._device_observation = obs
    q._plan._device_memory_limit = 8192
    var result, times = execute_timed(q)
    assert_true(result.equals(expected))
    assert_equal(result.height(), 214)
    assert_true(times.group_spill_bytes >= 4 * input.height())
    assert_equal(times.join_spill_bytes, 0)
    assert_true(obs[].peak_reserved_bytes.load() <= 8192)
    assert_true(obs[].completed_launches.load() > 0)
    assert_equal(obs[].completed_launches.load(), obs[].launches.load())
    var answer, report = q.profile(
        accelerator=MetalRuntime(memory_limit_bytes=8192),
        streaming=False,
        optimize=False,
    )
    assert_true(answer.equals(expected))
    var last = report.height() - 1
    assert_equal(report.item(last, "result_device").string(), "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    q._plan._device_memory_limit = 1
    with assert_raises(contains="memory budget"):
        _ = execute_timed(q)


# requires: metal
def test_metal_direct_group_beyond_one_table_in_input_order() raises:
    from dataframe_metal.group_layout import GENERAL_GROUP_LIMIT
    from dataframe_metal.handoff import execute_timed
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var n = GENERAL_GROUP_LIMIT + 1
    var labels = List[Int32](capacity=n)
    for i in range(n):
        labels.append(Int32(n - i))
    var input = DataFrame(
        [
            Series("k", Column[Int32](labels^)),
            Series("v", Column[Int32](List[Int32](length=n, fill=-3))),
        ]
    )
    var query = (
        input.lazy()
        .group_by("k", maintain_order=True)
        .agg(
            [
                col("v").sum().alias("s"),
                col("v").count().alias("n"),
            ]
        )
    )
    var expected = query.collect(engine="cpu", streaming=False, optimize=False)
    query._plan._device_memory_limit = 1048576
    var result, times = execute_timed(query)
    assert_true(result.equals(expected))
    assert_equal(result.height(), n)
    assert_true(times.group_spill_bytes >= 4 * n)
    assert_equal(result.item(0, "k").int32(), Int32(n))
    assert_equal(result.item(n - 1, "k").int32(), Int32(1))


# requires: metal
def test_metal_grouped_null_counts_share_selected_validity() raises:
    from dataframe_metal.handoff import execute_timed, region_key
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var input = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [4, 0, 4, 9, 9, 0, 4, 4],
                    [True, False, True, True, True, False, True, True],
                ),
            ),
            Series("keep", Column[Int32]([1, 1, 0, 0, 1, 1, 1, 1])),
            Series(
                "v",
                Column[Int64](
                    [1, 7, 0, 4, 0, 2, 9, 1],
                    [True, False, False, True, False, True, True, False],
                ),
            ),
        ]
    )
    var grouped = (
        input.lazy().filter(col("keep") > 0).group_by("k", maintain_order=True)
    )
    var outputs: List[Expr] = [
        col("v").null_count().alias("missing"),
        col("v").count().alias("valid"),
        col("v").len().alias("n"),
        col("v").null_count().alias("again"),
        col("v").sum(min_count=1).alias("s"),
    ]
    var q = grouped.agg(outputs)
    var planned = plan_grouped(q)
    assert_true(Bool(planned))
    assert_equal(len(planned.value().selected.bundle.fields), 1)
    var count = plan_grouped(grouped.agg(col("v").count()))
    var nulls = grouped.agg(col("v").null_count())
    var missing = plan_grouped(nulls)
    assert_true(grouped_key(count.value()) != grouped_key(missing.value()))
    assert_true(":null_count" in region_key(q))
    assert_true("logical_reductions" not in region_key(q))
    var expected = q.collect(engine="cpu")
    for mapped in [False, True]:
        var actual = execute_timed(q, mapped)[0].copy()
        assert_true(actual.equals(expected))
        assert_equal(actual.item(0, "missing").int64(), Int64(1))
        assert_equal(actual.item(0, "n").int64(), Int64(3))
        assert_equal(actual.item(1, "valid").int64(), Int64(1))
        assert_equal(actual.item(2, "valid").int64(), Int64(0))
        assert_equal(actual.item(2, "missing").int64(), Int64(1))
        assert_true(actual.item(2, "s").is_null())
    for query in [
        q.copy(),
        nulls.copy(),
        grouped.agg((col("v") + 1).null_count().alias("derived")),
        input.lazy()
        .group_by("k", maintain_order=True)
        .agg(
            [
                col("v").var(0).alias("variance"),
                col("v").null_count().alias("missing"),
            ]
        ),
    ]:
        var answer, report = query.profile(accelerator=runtime, streaming=False)
        assert_true(answer.equals(query.collect(engine="cpu", streaming=False)))
        var last = report.height() - 1
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var empty = input.clear().lazy().group_by("k").agg(outputs)
    assert_true(execute_timed(empty)[0].equals(empty.collect(engine="cpu")))
