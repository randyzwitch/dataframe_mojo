"""Admission for a scalar-left, integer-column-right shift projection."""
from dataframe import Column, DataType, LazyFrame, Series
from dataframe.expr import COL, LIT_INT, SHIFT_LEFT, SHIFT_RIGHT
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


comptime WIDTHS: Array[DType, 8] = [
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
]


@fieldwise_init
struct ReverseShiftPlan(Copyable, Movable):
    var column: String
    var dtype: DataType
    var output: String
    var rows: Int
    var op: Int
    var literal: Int64


def _native_shift_count_input(column: Series, dtype: DataType) -> Bool:
    if column.dtype() != dtype:
        return False
    comptime for i in range(8):
        comptime D = WIDTHS[i]
        if dtype == DataType.of(D):
            for part in column.chunks():
                if not len(part):
                    continue
                if not part._data.isa[Column[Scalar[D]]]():
                    return False
                ref values = part._data[Column[Scalar[D]]]
                if values._data.repeats() or values._bits.repeats():
                    return False
            return True
    return False


def plan_reverse_shift(region: LazyFrame) raises -> Optional[ReverseShiftPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[1]
    if root.kind != SELECT or root.left != 0 or len(root.exprs) != 1:
        return None
    ref expr = root.exprs[0]
    if len(expr._nodes) != 3:
        return None
    ref literal = expr._nodes[0]
    ref source = expr._nodes[1]
    ref operation = expr._nodes[2]
    if (
        literal.op != LIT_INT
        or source.op != COL
        or operation.left != 0
        or operation.right != 1
        or operation.op not in [SHIFT_LEFT, SHIFT_RIGHT]
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max) or source.text not in frame.columns():
        return None
    # Bare integer shift operands default to Int64 in the CPU binder.
    if len(literal.dtypes):
        return None
    var dtype = frame.column(source.text).dtype()
    var column = frame.column(source.text)
    if not _native_shift_count_input(column, dtype):
        return None
    return ReverseShiftPlan(
        source.text.copy(),
        dtype,
        expr._name.copy(),
        frame.height(),
        operation.op,
        literal.integer,
    )


def reverse_shift_key(plan: ReverseShiftPlan) -> String:
    return (
        String("reverse_scalar_shift_int64:v1:count=")
        + plan.dtype.name()
        + ":op="
        + String(plan.op)
    )
