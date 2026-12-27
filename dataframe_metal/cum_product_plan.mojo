"""Admission for direct checked Int32/Int64 cumulative-product projections."""
from dataframe import DataType, LazyFrame
from .row_filter_plan import _physical_predicate_buffers
from dataframe.expr import COL, CUM_PROD
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct CumProductPlan(Copyable, Movable):
    var column: String
    var dtype: DataType
    var output: String
    var rows: Int
    var reverse: Bool


def plan_cum_product(region: LazyFrame) raises -> Optional[CumProductPlan]:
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
    if len(expr._nodes) != 2:
        return None
    ref source = expr._nodes[0]
    ref operation = expr._nodes[1]
    if source.op != COL or operation.op != CUM_PROD or operation.left != 0:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return None
    if source.text not in frame.columns():
        return None
    var column = frame.column(source.text)
    var dtype = column.dtype()
    if dtype not in [DataType.INT32, DataType.INT64]:
        return None
    for part in column.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return None
    return CumProductPlan(
        source.text.copy(),
        dtype,
        expr._name.copy(),
        frame.height(),
        operation.min_count != 0,
    )


def cum_product_key(plan: CumProductPlan) -> String:
    return (
        String("checked_cum_product_int64:v1:input=")
        + plan.dtype.name()
        + (":reverse" if plan.reverse else ":forward")
    )
