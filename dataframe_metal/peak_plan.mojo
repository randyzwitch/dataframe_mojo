"""Admission for direct ungrouped Int32 peak projections."""
from dataframe import LazyFrame, DataType
from dataframe.expr import COL, PEAK_MAX, PEAK_MIN
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct PeakPlan(Copyable, Movable):
    var rows: Int
    var column: String
    var output: String
    var maximum: Bool


def plan_peak(region: LazyFrame) raises -> Optional[PeakPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref node = nodes[1]
    if node.kind != SELECT or node.left != 0 or len(node.exprs) != 1:
        return None
    ref expr = node.exprs[0]
    if len(expr._nodes) != 2 or expr._nodes[0].op != COL:
        return None
    ref input = expr._nodes[0]
    ref peak = expr._nodes[1]
    if peak.left != 0 or (peak.op != PEAK_MAX and peak.op != PEAK_MIN):
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max) or input.text not in frame.columns():
        return None
    var source = frame.column(input.text)
    if source.dtype() != DataType.INT32:
        return None
    for part in source.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return None
    return PeakPlan(
        frame.height(),
        input.text.copy(),
        expr._name.copy(),
        peak.op == PEAK_MAX,
    )


def peak_key(plan: PeakPlan) -> String:
    return (
        String("peak_mask:v1:rows=")
        + String(plan.rows)
        + ":maximum="
        + String(Int(plan.maximum))
    )
