"""One-column native integer run projections."""
from dataframe import DataType, LazyFrame
from dataframe.expr import COL, RLE_ID, EXPR_RLE
from dataframe.lazy import SCAN_FRAME, SELECT, WITH_COLUMNS
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct RunProjection(Copyable, Movable):
    var source: String
    var output: String
    var rle: Bool
    var with_columns: Bool
    var dtype: DataType


def plan_run_projection(region: LazyFrame) raises -> Optional[RunProjection]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[1]
    if root.kind not in [SELECT, WITH_COLUMNS] or root.left != 0:
        return None
    if len(root.exprs) != 1:
        return None
    ref expr = root.exprs[0]
    if len(expr._nodes) != 2:
        return None
    ref leaf = expr._nodes[0]
    ref op = expr._nodes[1]
    if leaf.op != COL or op.left != 0 or op.op not in [RLE_ID, EXPR_RLE]:
        return None
    if op.op == EXPR_RLE and root.kind != SELECT:
        return None
    var frame = row_scan_frame(region, 0)
    if leaf.text not in frame.columns():
        return None
    if frame.height() > Int(UInt32.max):
        return None
    var dtype = frame.column(leaf.text).dtype()
    if dtype not in [DataType.INT32, DataType.INT64]:
        return None
    return RunProjection(
        leaf.text.copy(),
        expr._name.copy(),
        op.op == EXPR_RLE,
        root.kind == WITH_COLUMNS,
        dtype,
    )
