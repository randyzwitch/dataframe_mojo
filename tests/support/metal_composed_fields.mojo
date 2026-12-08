"""Mixed-width, nullable and offset-owner fixtures for Metal scan contracts."""

from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Expr, Series
from dataframe.expr import COL, COUNT, MAX, MEAN, MIN, SUM
from dataframe_metal.composition_plan import Composition, ValueField
from dataframe_metal.conditional_plan import compile_conditional
from dataframe_metal.typed_expression_plan import compile_typed_expression
from dataframe_metal.composition_reduce import ComposedScan, finish_composition
from dataframe_metal.expression_format import TREE_OP
from dataframe_metal.expression_plan import ValueNode
from dataframe_metal.filter_plan import FilterSum
from dataframe_metal.multi_plan import ReductionOutput
from dataframe_metal.predicate_program import (
    PredicateProgram,
    bind_predicate_inputs,
)


def _field(name: String, dtype: DataType, slot: Int, mean: Bool) -> ValueField:
    return ValueField(
        name.copy(),
        name.copy(),
        dtype,
        COL,
        0,
        0,
        0,
        True,
        mean,
        slot,
        -1,
        List[ValueNode](),
        List[PredicateProgram](),
    )


def _mixed() -> Composition:
    var pred = FilterSum("f", "total", DataType.FLOAT32)
    pred.filter_column = "p"
    pred.filter_dtype = DataType.INT32
    pred.filtered = True
    pred.low = 1
    pred.high = 1
    return Composition(
        pred^,
        [
            _field("f", DataType.FLOAT32, 0, True),
            _field("i", DataType.INT32, 1, False),
            _field("w", DataType.INT64, 2, False),
        ],
        [
            ReductionOutput(0, "total", SUM, 1),
            ReductionOutput(0, "average", MEAN, 0),
            ReductionOutput(0, "min_f", MIN, 0),
            ReductionOutput(0, "max_f", MAX, 0),
            ReductionOutput(0, "valid_f", COUNT, 0),
            ReductionOutput(1, "signed_total", SUM, 0),
            ReductionOutput(2, "wide_total", SUM, 0),
            ReductionOutput(2, "insufficient", SUM, 7),
            ReductionOutput(2, "min_w", MIN, 0),
            ReductionOutput(2, "max_w", MAX, 0),
        ],
        ["f", "i", "w"],
        True,
    )


def _piece[
    D: DType
](
    name: String,
    data: List[Scalar[D]],
    valid: List[Bool],
    start: Int,
    end: Int,
    prefix: Int,
) raises -> Series:
    var v = List[Scalar[D]](length=prefix, fill=99)
    var bits = List[Bool](length=prefix, fill=True)
    for i in range(start, end):
        v.append(data[i])
        bits.append(valid[i])
    v.append(99)
    bits.append(True)
    return Series(name, Column[Scalar[D]](v^, bits)).slice(prefix, end - start)


def _column[
    D: DType
](
    name: String,
    data: List[Scalar[D]],
    valid: List[Bool],
    layout: Int,
    cut: Int,
) raises -> Series:
    if layout == 1:
        return Series._from_chunks(
            [
                _piece[D](name, data, valid, 0, cut, 3),
                _piece[D](name, data, valid, cut, len(data), 5),
            ]
        )
    var all_rows = _piece[D](name, data, valid, 0, len(data), 3)
    if layout == 2:
        return Series._from_chunks(
            [
                all_rows.slice(0, cut),
                all_rows.slice(cut, len(data) - cut),
            ]
        )
    return all_rows^


def _frame(layout: Int, null_float: Bool) raises -> DataFrame:
    var valid = List[Bool](length=9, fill=True)
    var fvalid = List[Bool](length=9, fill=not null_float)
    fvalid[6] = False
    var ivalid = valid.copy()
    ivalid[5] = False
    var wvalid = valid.copy()
    wvalid[2] = False
    var pvalid = valid.copy()
    pvalid[7] = False
    var wide = List[Int64]()
    for i in range(9):
        wide.append((Int64(1) << 40) + Int64(i + 1))
    return DataFrame(
        [
            _column[DType.float32](
                "f", [1, 2, 3, 4, 5, 6, 0, 8, -1], fvalid, layout, 2
            ),
            _column[DType.int32](
                "i", [3, -2, 6, 4, 9, 0, 10, 11, -3], ivalid, layout, 4
            ),
            _column[DType.int64]("w", wide, wvalid, layout, 6),
            _column[DType.int32](
                "p", [1, 1, 1, 0, 1, 1, 1, 1, 1], pvalid, layout, 7
            ),
        ]
    )


def _finish(bundle: Composition, scan: ComposedScan) raises -> DataFrame:
    return finish_composition(
        bundle,
        (scan.integers.copy(), scan.floating.copy(), scan.counts.copy()),
        scan.extrema,
    )


def field(
    expression: Expr, frame: DataFrame, names: List[String], conditional: Bool
) raises -> ValueField:
    var result: ValueField
    if conditional:
        var compiled = compile_conditional(expression, frame)
        assert_true(Bool(compiled))
        var value = compiled.take()
        result = ValueField(
            value.seed.copy(),
            value.seed.copy(),
            value.dtype,
            TREE_OP,
            0,
            0,
            0,
            True,
            False,
            -1,
            -1,
            value.nodes.copy(),
            value.conditions.copy(),
        )
    else:
        var compiled = compile_typed_expression(expression, frame)
        assert_true(Bool(compiled))
        var value = compiled.take()
        result = ValueField(
            value.seed.copy(),
            value.seed.copy(),
            value.dtype,
            TREE_OP,
            0,
            0,
            0,
            True,
            False,
            -1,
            -1,
            value.nodes.copy(),
            List[PredicateProgram](),
        )
    for node in range(len(result.tree)):
        if result.tree[node].op == COL:
            result.tree[node].input = names.index(result.tree[node].column)
    var bound_names = names.copy()
    for condition in range(len(result.conditions)):
        assert_true(
            bind_predicate_inputs(result.conditions[condition], bound_names)
        )
    assert_equal(bound_names, names)
    return result^
