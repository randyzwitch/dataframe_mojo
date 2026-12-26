"""Admission for direct, ungrouped Int32, Int64 and Float32 row shifts."""
from dataframe import LazyFrame, DataType
from dataframe.expr import COL, SUB, SHIFT as EXPR_SHIFT
from dataframe.lazy import SCAN_FRAME, SHIFT, SELECT
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct RowShiftPlan(Copyable, Movable):
    var rows: Int
    var period: Int32
    var columns: List[String]
    var outputs: List[String]
    var difference: Bool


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
    if node.kind == SHIFT and not node.exprs:
        n = node.shift_count()
        columns = frame.columns()
        outputs = columns.copy()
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
    for name in columns:
        if name not in frame.columns():
            return None
        var column = frame.column(name)
        if column.dtype() not in [
            DataType.INT32,
            DataType.INT64,
            DataType.FLOAT32,
        ]:
            return None
        if difference and column.dtype() == DataType.FLOAT32:
            return None
        for part in column.chunks():
            if len(part) and not _physical_predicate_buffers(part):
                return None
    if n == 0 and not difference:
        return None
    var period = Int32(rows if n >= rows else (-rows if n <= -rows else n))
    return RowShiftPlan(rows, period, columns^, outputs^, difference)


def row_shift_key(plan: RowShiftPlan) -> String:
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
