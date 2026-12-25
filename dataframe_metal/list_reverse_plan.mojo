"""Admission for direct List/Array reverse with contiguous Int32 children."""
from dataframe import Column, DataFrame, DataType, LazyFrame, ListColumn, Series
from dataframe.expr import ARR_FROM_LIST, ARR_TO_LIST, COL, LIST_REVERSE
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ListReversePlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var rows: Int


def plan_list_reverse(region: LazyFrame) raises -> Optional[ListReversePlan]:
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
    var array = False
    if len(tree) == 2:
        if tree[0].op != COL or tree[1].op != LIST_REVERSE or tree[1].left != 0:
            return None
    elif len(tree) == 5:
        if (
            tree[0].op != COL
            or tree[1].op != ARR_TO_LIST
            or tree[1].left != 0
            or tree[2].op != LIST_REVERSE
            or tree[2].left != 1
            or tree[3].op != COL
            or tree[3].text != tree[0].text
            or tree[4].op != ARR_FROM_LIST
            or tree[4].left != 2
            or tree[4].right != 3
        ):
            return None
        array = True
    else:
        return None
    var frame = row_scan_frame(region, 0)
    var name = tree[0].text
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    if array:
        if not dtype.is_array() or dtype.inner() != DataType.INT32:
            return None
    elif not dtype.is_list() or dtype.inner() != DataType.INT32:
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
    return ListReversePlan(name.copy(), expr._name.copy(), dtype, len(source))


def list_reverse_key(plan: ListReversePlan) -> String:
    return String("list_reverse_int32:v2:") + plan.dtype.name()
