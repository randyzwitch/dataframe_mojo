"""Admission for direct ungrouped Int32 entropy projections."""
from std.math import isfinite
from dataframe import LazyFrame, DataType
from dataframe.expr import COL, ENTROPY
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct EntropyPlan(Copyable, Movable):
    var rows: Int
    var column: String
    var output: String
    var base: Float64


def plan_entropy(region: LazyFrame) raises -> Optional[EntropyPlan]:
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
    ref entropy = expr._nodes[1]
    # Without normalization the CPU logarithms alone determine the answer.
    if entropy.left != 0 or entropy.op != ENTROPY or not entropy.integer:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() > 1048576 or input.text not in frame.columns():
        return None
    var source = frame.column(input.text)
    if source.dtype() != DataType.INT32:
        return None
    for part in source.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return None
        var column = part.int32()
        for i in range(len(part)):
            if not column.is_null(i) and column._get(i) < 0:
                return None
    if (
        entropy.floating <= 0
        or entropy.floating == 1
        or not isfinite(entropy.floating)
    ):
        return None
    return EntropyPlan(
        frame.height(),
        input.text.copy(),
        expr._name.copy(),
        entropy.floating,
    )


def entropy_key(plan: EntropyPlan) -> String:
    return String("entropy_sum:v1:rows=") + String(plan.rows)
