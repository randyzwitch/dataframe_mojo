"""Admission for direct fixed-width Array.dot projections."""
from dataframe import DataType, LazyFrame, Series
from dataframe.expr import ARR_TO_LIST, COL, LIST_PRODUCT, LIST_SUM
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.storage.column import Column
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ArrayDotPlan(Copyable, Movable):
    var left: String
    var right: String
    var output: String
    var width: Int
    var dtype: DataType


def _eligible_dot_array(
    series: Series, width: Int, dtype: DataType
) raises -> Bool:
    if series.is_chunked() or not series.dtype().is_array():
        return False
    var array = series.list_column()
    if len(array) == 0:
        return True
    var start = array._start(0)
    var child = array.child()
    if (
        child.is_chunked()
        or start < 0
        or start + len(array) * width > len(child)
    ):
        return False
    if child.dtype() != dtype:
        return False
    for row in range(len(array)):
        if array._physical_count(row) != width:
            return False
        if array._start(row) != start + row * width:
            return False
    if dtype == DataType.INT32:
        if not child._data.isa[Column[Int32]]():
            return False
        ref values = child._data[Column[Int32]]
        return not values._data.repeats() and not values._bits.repeats()
    if not child._data.isa[Column[Float32]]():
        return False
    ref values = child._data[Column[Float32]]
    return not values._data.repeats() and not values._bits.repeats()


def plan_array_dot(region: LazyFrame) raises -> Optional[ArrayDotPlan]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.kind != SELECT
        or root.left != 0
        or len(root.exprs) != 1
    ):
        return None
    ref expression = root.exprs[0]
    ref nodes = expression._nodes
    if len(nodes) != 6:
        return None
    ref left = nodes[0]
    ref left_view = nodes[1]
    ref right = nodes[2]
    ref right_view = nodes[3]
    ref product = nodes[4]
    ref total = nodes[5]
    if (
        left.op != COL
        or right.op != COL
        or left_view.op != ARR_TO_LIST
        or left_view.left != 0
        or right_view.op != ARR_TO_LIST
        or right_view.left != 2
        or product.op != LIST_PRODUCT
        or product.left != 1
        or product.right != 3
        or total.op != LIST_SUM
        or total.left != 4
        or total.right >= 0
        or total.extra >= 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if left.text not in frame.columns() or right.text not in frame.columns():
        return None
    var a = frame.column(left.text)
    var b = frame.column(right.text)
    if (
        not a.dtype().is_array()
        or not b.dtype().is_array()
        or a.dtype().width() != b.dtype().width()
        or a.dtype().width() <= 0
        or a.dtype().width() > 4096
        or len(a) != len(b)
        or a.dtype().inner() != b.dtype().inner()
        or a.dtype().inner() not in [DataType.INT32, DataType.FLOAT32]
    ):
        return None
    var inner = a.dtype().inner()
    if not _eligible_dot_array(a, a.dtype().width(), inner):
        return None
    if not _eligible_dot_array(b, b.dtype().width(), inner):
        return None
    return ArrayDotPlan(
        left.text.copy(),
        right.text.copy(),
        expression._name.copy(),
        a.dtype().width(),
        inner,
    )
