"""Standalone fixed-width Float32 array metric admission."""
from dataframe import DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    VECTOR_FOLD,
    VECTOR_INNER_PRODUCT,
    VECTOR_DISTANCE,
    VECTOR_COSINE_SIMILARITY,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.storage.column import Column
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ArrayMetricPlan(Copyable, Movable):
    var left: String
    var right: String
    var output: String
    var width: Int
    var kind: Int


def _eligible_array(series: Series, width: Int) raises -> Bool:
    if series.is_chunked() or series.dtype().inner() != DataType.FLOAT32:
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
    for row in range(len(array)):
        if array._physical_count(row) != width:
            return False
        if array._start(row) != start + row * width:
            return False
    var elements = child.slice(start, len(array) * width)
    if elements.dtype() != DataType.FLOAT32 or elements.null_count() != 0:
        return False
    if elements.is_chunked():
        return False
    if not elements._data.isa[Column[Float32]]():
        return False
    ref physical = elements._data[Column[Float32]]
    return not physical._data.repeats() and not physical._bits.repeats()


def plan_array_metrics(region: LazyFrame) raises -> Optional[ArrayMetricPlan]:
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
    if len(expression._nodes) != 3:
        return None
    ref left = expression._nodes[0]
    ref right = expression._nodes[1]
    ref fold = expression._nodes[2]
    if (
        left.op != COL
        or right.op != COL
        or fold.op != VECTOR_FOLD
        or fold.left != 0
        or fold.right != 1
        or fold.min_count not in [0, 1]
        or Int(fold.integer)
        not in [
            VECTOR_INNER_PRODUCT,
            VECTOR_DISTANCE,
            VECTOR_COSINE_SIMILARITY,
        ]
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if (
        left.text not in frame.columns()
        or right.text not in frame.columns()
        or frame.height() > Int(Int32.max)
    ):
        return None
    var a = frame.column(left.text)
    var b = frame.column(right.text)
    if (
        not a.dtype().is_list_like()
        or a.dtype() != b.dtype()
        or (fold.min_count == 1 and not a.dtype().is_array())
        or a.is_chunked()
        or b.is_chunked()
    ):
        return None
    # The schema probe has no list rows. The execution probe validates
    # every span before accepting a uniform list as a fixed-width matrix.
    var width = 1
    if a.dtype().is_array():
        width = a.dtype().width()
    elif frame.height():
        width = a.list_column()._physical_count(0)
    if (
        width < 1
        or width > 4096
        or not _eligible_array(a, width)
        or not _eligible_array(b, width)
    ):
        return None
    return ArrayMetricPlan(
        left.text.copy(),
        right.text.copy(),
        expression._name.copy(),
        width,
        Int(fold.integer),
    )
