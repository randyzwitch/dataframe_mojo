"""Admission for direct, ungrouped native row shifts, differences and reversals."""
from dataframe import Column, LazyFrame, DataType, Series
from dataframe.expr import COL, SUB, SHIFT as EXPR_SHIFT, EXPR_REVERSE
from dataframe.lazy import SCAN_FRAME, SHIFT, SELECT, REVERSE
from .row_selection_layout import row_scan_frame


# Reversal copies payloads without arithmetic. Metal natively supports
# these widths, with packed Bool and Float64 left to the CPU.
comptime ROW_MOVE_TYPES: Array[DType, 10] = [
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
    DType.float16,
    DType.float32,
]


def _native_rows(column: Series) -> Bool:
    comptime for i in range(len(ROW_MOVE_TYPES)):
        comptime D = ROW_MOVE_TYPES[i]
        if column.dtype() == DataType.of(D):
            for part in column.chunks():
                if not len(part):
                    continue
                if not part._data.isa[Column[Scalar[D]]]():
                    return False
                ref physical = part._data[Column[Scalar[D]]]
                if physical._data.repeats() or physical._bits.repeats():
                    return False
            return True
    return False


@fieldwise_init
struct RowShiftPlan(Copyable, Movable):
    var rows: Int
    var period: Int32
    var columns: List[String]
    var outputs: List[String]
    var difference: Bool
    var reverse: Bool


def plan_row_shift(region: LazyFrame) raises -> Optional[RowShiftPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref node = nodes[1]
    if node.left != 0:
        return None
    var frame = row_scan_frame(region, 0)
    var rows = frame.height()
    if rows >= Int(Int32.max) or not frame.width():
        return None
    var columns = List[String]()
    var outputs = List[String]()
    var n: Int
    var difference = False
    var reverse = node.kind == REVERSE
    if reverse:
        n = 0
        columns = frame.columns()
        outputs = columns.copy()
    elif node.kind == SHIFT and not node.exprs:
        n = node.shift_count()
        columns = frame.columns()
        outputs = columns.copy()
    elif (
        node.kind == SELECT
        and len(node.exprs) > 0
        and len(node.exprs[0]._nodes) == 2
        and node.exprs[0]._nodes[1].op == EXPR_REVERSE
    ):
        reverse = True
        n = 0
        for expression in node.exprs:
            ref tree = expression._nodes
            if (
                len(tree) != 2
                or tree[0].op != COL
                or tree[1].op != EXPR_REVERSE
                or tree[1].left != 0
                or expression._name in outputs
            ):
                return None
            columns.append(tree[0].text.copy())
            outputs.append(expression._name.copy())
    elif node.kind == SELECT and len(node.exprs) == 1:
        ref expr = node.exprs[0]
        if len(expr._nodes) == 4:
            ref current = expr._nodes[0]
            ref previous = expr._nodes[1]
            ref shift = expr._nodes[2]
            ref subtract = expr._nodes[3]
            if (
                current.op != COL
                or previous.op != COL
                or current.text != previous.text
                or shift.op != EXPR_SHIFT
                or shift.left != 1
                or shift.min_count != 0
                or subtract.op != SUB
                or subtract.left != 0
                or subtract.right != 2
            ):
                return None
            n = Int(shift.integer)
            difference = True
            columns.append(current.text.copy())
            outputs.append(expr._name.copy())
        elif len(expr._nodes) == 2 and expr._nodes[0].op == COL:
            ref shift = expr._nodes[1]
            if (
                shift.op != EXPR_SHIFT
                or shift.left != 0
                or shift.min_count != 0
            ):
                return None
            n = Int(shift.integer)
            columns.append(expr._nodes[0].text.copy())
            outputs.append(expr._name.copy())
        else:
            return None
    else:
        return None
    var names = frame.columns()
    for name in columns:
        if name not in names:
            return None
        var column = frame.column(name)
        if not reverse and column.dtype() not in [
            DataType.INT32,
            DataType.INT64,
            DataType.FLOAT32,
        ]:
            return None
        if difference and column.dtype() == DataType.FLOAT32:
            return None
        if not _native_rows(column):
            return None
    if n == 0 and not difference and not reverse:
        return None
    var period = Int32(rows if n >= rows else (-rows if n <= -rows else n))
    return RowShiftPlan(rows, period, columns^, outputs^, difference, reverse)


def row_shift_key(plan: RowShiftPlan) -> String:
    if plan.reverse:
        return (
            String("row_reverse_values:v1:rows=")
            + String(plan.rows)
            + ":columns="
            + String(len(plan.columns))
        )
    return (
        String(
            "row_diff_values:v1:rows=" if plan.difference else "row_shift_values:v1:rows="
        )
        + String(plan.rows)
        + ":period="
        + String(plan.period)
        + ":columns="
        + String(len(plan.columns))
    )
