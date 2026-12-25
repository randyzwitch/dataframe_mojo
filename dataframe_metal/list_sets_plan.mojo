"""Bounded pairwise integer list membership plans."""
from dataframe import Column, DataFrame, DataType, LazyFrame, ListColumn, Series
from dataframe.expr import (
    COL,
    LIST_SET_UNION,
    LIST_SET_INTERSECTION,
    LIST_SET_DIFFERENCE,
    LIST_SET_SYMMETRIC_DIFFERENCE,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ListSetsPlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var rows: Int
    var other: String
    var mode: Int


def plan_list_sets(region: LazyFrame) raises -> Optional[ListSetsPlan]:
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

    ref tree = expr._nodes
    if len(tree) != 3 or tree[0].op != COL or tree[1].op != COL:
        return None
    if tree[2].left != 0 or tree[2].right != 1:
        return None
    var mode = 0
    if tree[2].op == LIST_SET_INTERSECTION:
        mode = 1
    elif tree[2].op == LIST_SET_DIFFERENCE:
        mode = 2
    elif tree[2].op == LIST_SET_SYMMETRIC_DIFFERENCE:
        mode = 3
    elif tree[2].op != LIST_SET_UNION:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() > 1_048_576:
        return None
    for side in range(2):
        if tree[side].text not in frame.columns():
            return None
        var source = frame.column(tree[side].text)
        var dtype = source.dtype()
        if not dtype.is_list() or dtype.inner() != DataType.INT32:
            return None
        if source.is_chunked() or not source._data.isa[ListColumn]():
            return None
        ref lists = source._data[ListColumn]
        if lists._offsets.repeats():
            return None
        var child = lists.child()
        if (
            child.dtype() != DataType.INT32
            or child.is_chunked()
            or not child._data.isa[Column[Int32]]()
            or len(child) >= Int(UInt32.max)
            or len(source) >= Int(UInt32.max)
        ):
            return None
        ref physical = child._data[Column[Int32]]
        if physical._data.repeats() or physical._bits.repeats():
            return None

    var lhs = frame.column(tree[0].text)
    var rhs = frame.column(tree[1].text)
    ref a = lhs._data[ListColumn]
    ref b = rhs._data[ListColumn]
    var total = 0
    for i in range(len(lhs)):
        var width = (a._end(i) - a._start(i)) + (b._end(i) - b._start(i))
        total += width
        if width > 64 or total > 4194304:
            return None
    return ListSetsPlan(
        tree[0].text.copy(),
        expr._name.copy(),
        lhs.dtype(),
        len(lhs),
        tree[1].text.copy(),
        mode,
    )
