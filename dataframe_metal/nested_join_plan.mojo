"""Admission for direct List/Array join with contiguous UTF-8 children."""
from dataframe import StringColumn, DataType, LazyFrame, ListColumn, Series
from dataframe.expr import ARR_TO_LIST, COL, LIST_JOIN
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct NestedJoinPlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var rows: Int
    var separator: String
    var strict: Bool


def plan_nested_join(region: LazyFrame) raises -> Optional[NestedJoinPlan]:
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
    if len(tree) not in [2, 3] or tree[0].op != COL:
        return None
    var array = len(tree) == 3
    if array and (tree[1].op != ARR_TO_LIST or tree[1].left != 0):
        return None
    ref join = tree[len(tree) - 1]
    if join.op != LIST_JOIN or join.left != len(tree) - 2:
        return None
    var frame = row_scan_frame(region, 0)
    var name = tree[0].text
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    if array:
        if not dtype.is_array() or dtype.inner() != DataType.STRING:
            return None
    elif not dtype.is_list() or dtype.inner() != DataType.STRING:
        return None
    if source.is_chunked() or not source._data.isa[ListColumn]():
        return None
    ref lists = source._data[ListColumn]
    if lists._offsets.repeats():
        return None
    var child = lists.child()
    if (
        child.dtype() != DataType.STRING
        or child.is_chunked()
        or not child._data.isa[StringColumn]()
        or len(child) >= Int(UInt32.max)
        or len(source) >= Int(UInt32.max)
    ):
        return None
    ref text = child._data[StringColumn]
    if (
        text._is_view_storage()
        or text._codes
        or text._offsets.repeats()
        or text._bytes.repeats()
        or text._bits.repeats()
        or len(text._bytes) > 67108864
        or len(child) > 4194304
        or len(source) > 1048576
        or len(join.text.as_bytes()) > 256
    ):
        return None
    var bound = len(text._bytes)
    for i in range(len(source)):
        var width = lists._end(i) - lists._start(i)
        if width > 4096:
            return None
        bound += max(width - 1, 0) * len(join.text.as_bytes())
        if bound > 67108864:
            return None
    return NestedJoinPlan(
        name.copy(),
        expr._name.copy(),
        dtype,
        len(source),
        join.text.copy(),
        join.integer == 1,
    )
