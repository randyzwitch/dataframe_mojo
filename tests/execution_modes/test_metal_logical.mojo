"""Boolean and count reductions preserve empty, nullable and Kleene rules."""
# contract-group: execution.backends
from std.testing import assert_true, assert_equal, assert_false
from dataframe import Column, DataFrame, DataType, Expr, Series, col
from dataframe_metal.logical_plan import (
    plan_logical,
    finish_logical,
    logical_key,
)
from dataframe_metal.predicate_plan import plan_predicates
from dataframe_metal.group_plan import plan_grouped
from dataframe_metal.logical_reduce import plan_packed_logical


def test_metal_packed_logical_plan_keeps_only_plain_columns_and_boolean_not() raises:
    var frame = DataFrame(
        [
            Series("b", Column[Bool]([True, False, True], [True, False, True])),
            Series("n", Column[Int32]([1, 2, 3])),
            Series("f", Column[Float32]([0, 1, 2])),
        ]
    )
    var packed = plan_packed_logical(
        frame.lazy().select_exprs(
            [
                col("b").any().alias("a"),
                (~col("b")).all(False).alias("z"),
                col("n").null_count().alias("nulls"),
                col("f").len().alias("rows"),
            ]
        )
    )
    assert_true(Bool(packed))
    assert_equal(packed.value().inputs, ["b", "n", "f"])
    assert_equal(packed.value().values, [True, False, False])
    assert_equal(packed.value().validity, [True, True, False])
    assert_true(
        not plan_packed_logical(
            frame.lazy().filter(col("n") > 0).select(col("b").any())
        )
    )
    assert_true(
        not plan_packed_logical(
            frame.lazy().select((col("b") | (col("n") > 0)).any())
        )
    )
    assert_true(
        not plan_packed_logical(frame.lazy().select((col("n") + 1).len()))
    )
    assert_true(
        not plan_packed_logical(
            frame.lazy().group_by(["n"]).agg([col("b").any()])
        )
    )


def _logical_outputs(value: Expr) -> List[Expr]:
    return [
        value.any().alias("any"),
        value.any(False).alias("kleene_any"),
        value.all().alias("all"),
        value.all(False).alias("kleene_all"),
        value.count().alias("valid"),
        value.null_count().alias("nulls"),
        value.len().alias("rows"),
    ]


def test_metal_logical_result_state_matches_all_small_boolean_multisets() raises:
    # Enumerate true/false/null populations independently of the GPU lowerer.
    for true_count in range(4):
        for false_count in range(4):
            for null_count in range(4):
                var bits = List[Bool]()
                var valid = List[Bool]()
                for i in range(true_count + false_count + null_count):
                    bits.append(i < true_count)
                    valid.append(i < true_count + false_count)
                var frame = DataFrame([Series("b", Column[Bool](bits^, valid))])
                var query = frame.lazy().select_exprs(
                    _logical_outputs(col("b"))
                )
                var lowered = plan_logical(query)
                assert_true(Bool(lowered))
                var actual = finish_logical(
                    lowered.value(),
                    lowered.value().region.collect(engine="cpu"),
                )
                assert_true(actual.equals(query.collect(engine="cpu")))
                assert_equal(actual.item(0, "any").bool(), true_count > 0)
                assert_equal(actual.item(0, "all").bool(), false_count == 0)
                assert_equal(
                    actual.item(0, "rows").int64(),
                    Int64(true_count + false_count + null_count),
                )
                assert_equal(actual.item(0, "nulls").int64(), Int64(null_count))
                assert_equal(
                    actual.item(0, "kleene_any").is_null(),
                    true_count == 0 and null_count > 0,
                )
                assert_equal(
                    actual.item(0, "kleene_all").is_null(),
                    false_count == 0 and null_count > 0,
                )


def test_metal_logical_plans_native_predicates_mixed_values_and_grouped_keys() raises:
    var frame = DataFrame(
        [
            Series("b", Column[Bool]([True, False, True], [True, False, True])),
            Series("n", Column[Int32]([1, 2, 3], [True, True, False])),
            Series("k", Column[Int64]([1, 2, 1])),
            Series("f", Column[Float32]([0.5, 1, 1.5], [True, False, True])),
        ]
    )
    from dataframe_metal.calibration import shape_key

    var present = DataFrame([Series("b", Column[Bool]([True, False, True]))])
    var nullable_key = shape_key(
        frame.lazy().select(col("b").any()), "bool-layout"
    )
    var present_key = shape_key(
        present.lazy().select(col("b").any()), "bool-layout"
    )
    assert_true(nullable_key != present_key)
    assert_equal(
        present_key,
        shape_key(present.lazy().select(col("b").any()), "bool-layout"),
    )
    from dataframe_metal.predicate_program import _emit, PredicateClause
    from dataframe_metal.expression_format import BOOL_COLUMN_COMPARISON

    for null_test in [False, True]:
        var expression = col("b").is_null() if null_test else col("b")
        var clauses = List[PredicateClause]()
        var code = List[Int]()
        assert_true(
            _emit(expression, len(expression._nodes) - 1, frame, clauses, code)
        )
        assert_equal(
            clauses[0].comparison, 0 if null_test else BOOL_COLUMN_COMPARISON
        )
    for predicate in [
        col("b"),
        ~col("b"),
        col("b").is_null(),
        col("b").is_not_null(),
        col("n").is_null(),
        col("b") | (col("n") > 1),
        col("n") > 1,
        col("n").eq_missing(1),
    ]:
        for grouped in [False, True]:
            var outputs = _logical_outputs(predicate)
            outputs.append(col("n").sum().alias("s"))
            outputs.append(col("f").mean().alias("avg"))
            var query = (
                frame.lazy()
                .group_by("k", maintain_order=True)
                .agg(outputs) if grouped else frame.lazy()
                .select_exprs(outputs)
            )
            var logical = plan_logical(query)
            assert_true(Bool(logical))
            if grouped:
                assert_true(Bool(plan_grouped(logical.value().region)))
            else:
                assert_true(
                    Bool(
                        plan_predicates(
                            logical.value().region, allow_simple=True
                        )
                    )
                )
            var actual = finish_logical(
                logical.value(), logical.value().region.collect(engine="cpu")
            )
            assert_true(actual.equals(query.collect(engine="cpu")))
    # Preserve the existing grouped LEN route and numeric COUNT fast path.
    assert_true(
        not Bool(plan_logical(frame.lazy().group_by("k").agg(col("n").len())))
    )
    assert_true(not Bool(plan_logical(frame.lazy().select(col("n").count()))))
    assert_true(Bool(plan_logical(frame.lazy().select(col("b").count()))))
    # A numeric COUNT of an alias must reach the existing moment matcher.
    # The logical matcher cannot bind WITH_COLUMNS outputs to the scan schema.
    from dataframe_metal.moment_plan import plan_moments

    var derived = frame.lazy().with_columns(
        [(col("n").cast(DataType.INT64) * col("k")).alias("derived")]
    )
    for grouped in [False, True]:
        var outputs: List[Expr] = [
            col("derived").var(0).alias("variance"),
            col("derived").std(0).alias("deviation"),
            col("derived").count().alias("count"),
        ]
        var query = derived.group_by("k").agg(
            outputs
        ) if grouped else derived.select_exprs(outputs)
        assert_true(not Bool(plan_logical(query)))
        assert_true(Bool(plan_moments(query)))


# requires: metal
def test_metal_has_nulls_shares_null_count_reduction_and_keeps_bool_type() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "n",
                Column[Int32]([4, 5, 6], [True, False, True]),
            ),
            Series("b", Column[Bool]([True, False, True])),
        ]
    )
    var outputs: List[Expr] = [
        col("n").has_nulls().alias("n_has"),
        col("n").null_count().alias("n_nulls"),
        col("b").has_nulls().alias("b_has"),
        col("b").any().alias("b_any"),
        col("n").len().alias("n_rows"),
    ]
    var query = frame.lazy().select_exprs(outputs)
    assert_true(Bool(plan_packed_logical(query)))
    assert_true(Bool(plan_logical(query)))
    var expected = DataFrame(
        [
            Series("n_has", Column[Bool]([True])),
            Series("n_nulls", Column[Int64]([1])),
            Series("b_has", Column[Bool]([False])),
            Series("b_any", Column[Bool]([True])),
            Series("n_rows", Column[Int64]([3])),
        ]
    )
    assert_true(query.collect(engine="cpu").equals(expected))
    assert_true(query.collect(accelerator=runtime).equals(expected))
    var observed = query.profile(accelerator=runtime)
    assert_true(observed[0].equals(expected))
    ref report = observed[1]
    var handed = False
    for row in range(report.height()):
        if report.item(row, "executor").string() == "accel":
            assert_equal(report.item(row, "algorithm").string(), "handoff")
            assert_true(report.item(row, "result_used").bool())
            assert_equal(report.item(row, "result_device").string(), "metal")
            assert_equal(
                report.item(row, "device_status").string(), "completed"
            )
            assert_true(report.item(row, "gpu_completed_launches").int64() > 0)
            handed = True
    assert_true(handed)

    var empty = frame.clear()
    var empty_query = empty.lazy().select_exprs(outputs)
    var empty_expected = DataFrame(
        [
            Series("n_has", Column[Bool]([False])),
            Series("n_nulls", Column[Int64]([0])),
            Series("b_has", Column[Bool]([False])),
            Series("b_any", Column[Bool]([False])),
            Series("n_rows", Column[Int64]([0])),
        ]
    )
    assert_true(empty_query.collect(engine="cpu").equals(empty_expected))
    assert_true(empty_query.collect(accelerator=runtime).equals(empty_expected))

    assert_false(
        Bool(
            plan_packed_logical(frame.lazy().select(col("n").null_count() > 1))
        )
    )
    assert_false(
        Bool(plan_logical(frame.lazy().select(col("n").null_count() > 1)))
    )


# requires: metal
def test_metal_packed_logical_public_empty_offsets_chunks_and_kleene() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.logical_reduce import execute_packed_logical
    from std.memory import bitcast

    var runtime = require_metal()
    for pattern in range(4):
        var values = List[Bool]()
        var validity = List[Bool]()
        var numbers = List[Int32]()
        var floating = List[Float32]()
        for row in range(272):
            values.append(pattern == 1 or (pattern == 3 and row % 3 == 0))
            validity.append(pattern != 0 and (pattern == 2 or row % 5 != 0))
            numbers.append(Int32(row))
            floating.append(bitcast[DType.float32](UInt32(0x7FC12345)))
        var original = DataFrame(
            [
                Series("b", Column[Bool](values^, validity)),
                Series("n", Column[Int32](numbers^, validity)),
                Series("f", Column[Float32](floating^, validity)),
            ]
        )
        for offset in [0, 7]:
            for rows in [0, 1, 31, 32, 33, 129, 257]:
                var sliced = original.slice(offset, rows)
                for layout in range(3):
                    var columns = List[Series]()
                    for name in sliced.columns():
                        var source = sliced.column(name)
                        var left = List[Int]()
                        var right = List[Int]()
                        for i in range(rows):
                            if i < rows // 2:
                                left.append(i)
                            else:
                                right.append(i)
                        if layout == 0:
                            columns.append(source.copy())
                        elif layout == 1:
                            columns.append(
                                Series._from_chunks(
                                    [
                                        source.slice(0, rows // 2),
                                        source.slice(
                                            rows // 2, rows - rows // 2
                                        ),
                                    ]
                                )
                            )
                        else:
                            columns.append(
                                Series._from_chunks(
                                    [
                                        source.take(left),
                                        source.take(right),
                                    ]
                                )
                            )
                    var frame = DataFrame(columns^)
                    for negated in [False, True]:
                        var outputs = _logical_outputs(
                            ~col("b") if negated else col("b")
                        )
                        for name in ["n", "f"]:
                            outputs.extend(
                                [
                                    col(name).len().alias(name + "_len"),
                                    col(name).count().alias(name + "_valid"),
                                    col(name)
                                    .null_count()
                                    .alias(name + "_nulls"),
                                ]
                            )
                        var query = frame.lazy().select_exprs(outputs)
                        var packed = plan_packed_logical(query)
                        assert_true(Bool(packed))
                        var expected = query.collect(engine="cpu")
                        for zero_copy in [False, True]:
                            assert_true(
                                execute_packed_logical(
                                    query, packed.value(), zero_copy
                                )[0].equals(expected)
                            )
                        assert_true(
                            query.collect(accelerator=runtime).equals(expected)
                        )


# requires: metal
def test_metal_logical_public_nullable_chunked_mixed_global_and_grouped() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.handoff import execute_timed

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "b",
                Column[Bool](
                    [True, False, False, False, True, False],
                    [True, True, False, True, True, False],
                ),
            ),
            Series(
                "n",
                Column[Int32](
                    [1, 2, 3, 4, 5, 6], [True, False, True, True, True, True]
                ),
            ),
            Series("k", Column[Int64]([1, 1, 2, 2, 3, 3])),
            Series(
                "f",
                Column[Float32](
                    [0.5, 1, 1.5, 2, 2.5, 3],
                    [True, True, False, True, True, False],
                ),
            ),
        ]
    )
    var chunked = List[Series]()
    for name in frame.columns():
        var source = frame.column(name)
        chunked.append(
            Series._from_chunks(
                [source.slice(0, 1), source.slice(1, 3), source.slice(4, 2)]
            )
        )
    frame = DataFrame(chunked^)
    for value in [
        col("b"),
        ~col("b"),
        col("b") & (col("n") > 2),
        col("n").eq_missing(1),
    ]:
        for grouped in [False, True]:
            for empty in [False, True]:
                var selected = frame.lazy().filter(
                    col("k") < 0
                ) if empty else frame.lazy()
                var outputs = _logical_outputs(value)
                outputs.append(col("n").sum().alias("s"))
                outputs.append(col("f").mean().alias("avg"))
                var query = selected.group_by("k", maintain_order=True).agg(
                    outputs
                ) if grouped else selected.select_exprs(outputs)
                var cpu = query.collect(engine="cpu")
                assert_true(execute_timed(query)[0].equals(cpu))
                assert_true(query.collect(accelerator=runtime).equals(cpu))

    # Repeated Boolean aggregates must keep the filter in the same GPU
    # region, rather than materializing CSE columns on the CPU first.
    var outputs = _logical_outputs(col("b") | (col("n") > 0))
    outputs.append(col("n").sum().alias("s"))
    var filtered = frame.lazy().filter(col("n") > 2).select_exprs(outputs)
    var observed = filtered.profile(accelerator=runtime)
    assert_true(observed[0].equals(filtered.collect(engine="cpu")))
    ref report = observed[1]
    var handed = False
    for row in range(report.height()):
        if report.item(row, "executor").string() == "accel":
            assert_equal(report.item(row, "algorithm").string(), "handoff")
            assert_equal(
                report.item(row, "input_rows").int64(), Int64(frame.height())
            )
            assert_equal(report.item(row, "executions").int64(), Int64(1))
            handed = True
    assert_true(handed)


# requires: metal
def test_metal_logical_length_and_null_count_preserve_checked_value_work() raises:
    from tests.support.metal_outcomes import require_metal, same_outcome

    _ = require_metal()
    var frame = DataFrame([Series("w", Column[Int64]([Int64.max]))])
    var value = col("w") + 1
    same_outcome(frame.lazy().select(value.len()))
    same_outcome(frame.lazy().select(value.null_count()))


def test_metal_predicate_logical_masks_share_states_and_keep_checked_residuals() raises:
    from std.memory import bitcast
    from dataframe import lit
    from dataframe.expr import LEN, SUM
    from dataframe_metal.predicate_logical_plan import plan_predicate_logical
    from dataframe_metal.predicate_logical_reduce import (
        finish_predicate_logical,
        merge_predicate_logical,
    )

    var frame = DataFrame(
        [
            Series(
                "b", Column[Bool]([True, False, False], [True, True, False])
            ),
            Series("n", Column[Int32]([1, -2, 0], [True, False, True])),
            Series(
                "f",
                Column[Float32](
                    [bitcast[DType.float32](UInt32(0x7FC12345)), 1, 2]
                ),
            ),
        ]
    )
    var value = col("b") | (col("n") > 0)
    var query = (
        frame.lazy()
        .filter(col("n") > -8)
        .select_exprs(
            [
                value.any().alias("a"),
                col("n").sum().alias("s"),
                value.all(False).alias("z"),
                value.count().alias("count"),
                value.null_count().alias("nulls"),
                value.len().alias("len"),
                col("n").null_count().alias("nn"),
                col("f").count().alias("nf"),
            ]
        )
    )
    var matched = plan_predicate_logical(query)
    assert_true(Bool(matched))
    var plan = matched.take()
    assert_equal(len(plan.positive), 3)
    assert_equal(len(plan.residual), 1)
    assert_equal(
        plan.residual[0]._nodes[len(plan.residual[0]._nodes) - 1].op, SUM
    )
    assert_equal(plan.inputs, List[String](["n", "b", "f"]))
    assert_equal(plan.values, List[Bool]([True, True, False]))
    assert_equal(plan.validity, List[Bool]([True, True, True]))
    var logical = finish_predicate_logical(plan, 2, [1, 2, 2], [0, 0, 0])
    var numeric = DataFrame([Series("s", Column[Int32]([1]))])
    var merged = merge_predicate_logical(plan, logical, numeric)
    assert_equal(merged.columns(), plan.order)
    assert_equal(merged.item(0, "s").int32(), Int32(1))
    assert_true(merged.item(0, "a").bool())
    assert_true(merged.item(0, "z").is_null())
    # NaN equality is a payload test despite sharing the null-clause encoding.
    var nan_match = plan_predicate_logical(
        frame.lazy().select(
            (
                col("b")
                | col("f").eq_missing(
                    lit(bitcast[DType.float32](UInt32(0x7FC12345)))
                )
            ).count()
        )
    )
    assert_true(Bool(nan_match))
    assert_equal(nan_match.value().inputs, List[String](["b", "f"]))
    assert_equal(nan_match.value().values, List[Bool]([True, True]))
    var checked = plan_predicate_logical(
        frame.lazy().select_exprs(
            [
                value.any().alias("a"),
                (col("n") + 1).len().alias("checked_len"),
            ]
        )
    )
    assert_true(Bool(checked))
    assert_equal(len(checked.value().residual), 1)
    var checked_plan = checked.take()
    var checked_size = len(checked_plan.residual[0]._nodes)
    assert_equal(checked_plan.residual[0]._nodes[checked_size - 1].op, LEN)
    assert_false(
        Bool(
            plan_predicate_logical(
                frame.lazy().select(((col("n") + 1) > 0).any())
            )
        )
    )
    assert_false(
        Bool(
            plan_predicate_logical(
                frame.lazy().group_by(["n"]).agg([value.any()])
            )
        )
    )


def test_metal_predicate_logical_finish_all_small_kleene_states() raises:
    from dataframe_metal.predicate_logical_plan import plan_predicate_logical
    from dataframe_metal.predicate_logical_reduce import (
        finish_predicate_logical,
    )

    var frame = DataFrame([Series("b", Column[Bool]([True]))])
    var matched = plan_predicate_logical(
        frame.lazy().select_exprs(_logical_outputs(col("b")))
    )
    var plan = matched.take()
    for rows in range(5):
        for nt in range(rows + 1):
            for nf in range(rows - nt + 1):
                var missing = rows - nt - nf
                var result = finish_predicate_logical(
                    plan, Int64(rows), [Int64(nt)], [Int64(nf)]
                )
                assert_equal(result.item(0, "any").bool(), nt > 0)
                assert_equal(result.item(0, "all").bool(), nf == 0)
                assert_equal(
                    result.item(0, "kleene_any").is_null(),
                    nt == 0 and missing > 0,
                )
                assert_equal(
                    result.item(0, "kleene_all").is_null(),
                    nf == 0 and missing > 0,
                )
                assert_equal(result.item(0, "valid").int64(), Int64(nt + nf))
                assert_equal(result.item(0, "nulls").int64(), Int64(missing))
                assert_equal(result.item(0, "rows").int64(), Int64(rows))


# requires: metal
def test_metal_logical_ballots_nan_payload_chunks_and_numeric_residual() raises:
    from std.memory import bitcast
    from dataframe import lit
    from tests.support.metal_outcomes import require_metal, same_outcome

    _ = require_metal()
    var nan = bitcast[DType.float32](UInt32(0x7FC12345))
    var bs = List[Bool]()
    var fs = List[Float32]()
    var bb = List[Bool]()
    var fb = List[Bool]()
    for i in range(270):
        bs.append((i // 3) % 2 == 0)
        fs.append(nan if i % 8 == 0 else Float32(i % 32 - 16))
        bb.append(i % 8 != 3)
        fb.append(i % 16 != 4)
    var base = DataFrame(
        [
            Series("b", Column[Bool](bs^, bb^)),
            Series("f", Column[Float32](fs^, fb^)),
        ]
    ).slice(5, 257)
    var columns = List[Series]()
    for name in base.columns():
        var parts = List[Series]()
        for i in range(8):
            var first = base.height() * i // 8
            var end = base.height() * (i + 1) // 8
            parts.append(base.column(name).slice(first, end - first))
        columns.append(Series._from_chunks(parts))
    var frame = DataFrame(columns^)
    var value = col("b") | col("f").eq_missing(lit(nan))
    var outputs = _logical_outputs(value)
    outputs.insert(1, col("f").sum().alias("numeric_sum"))
    same_outcome(frame.lazy().select_exprs(outputs))
    same_outcome(frame.lazy().filter(col("f") > -8).select_exprs(outputs))
