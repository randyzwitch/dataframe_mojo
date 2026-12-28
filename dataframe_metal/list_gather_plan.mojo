"""Admission for direct List gather with contiguous Int32 children."""
from dataframe import Column, DataFrame, DataType, LazyFrame, ListColumn, Series
from dataframe.expr import split_names, COL, LIST_GATHER
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ListGatherPlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var rows: Int
    var indices: List[Int]
    var nullable: Bool


def plan_list_gather(region: LazyFrame) raises -> Optional[ListGatherPlan]:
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
    if (
        len(tree) != 2
        or tree[0].op != COL
        or tree[1].op != LIST_GATHER
        or tree[1].left != 0
    ):
        return None
    var indices = List[Int]()
    if tree[1].min_count > 1024:
        return None
    if tree[1].min_count > 0:
        for item in split_names(tree[1].text):
            indices.append(Int(item))
    if len(indices) != tree[1].min_count:
        return None
    var frame = row_scan_frame(region, 0)
    var name = tree[0].text
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    if not dtype.is_list() or dtype.inner() != DataType.INT32:
        return None
    if source.is_chunked() or not source._data.isa[ListColumn]():
        return None
    ref lists = source._data[ListColumn]
    if lists._offsets.repeats() or lists._bits.repeats():
        return None
    var child = lists.child()
    if (
        child.dtype() != DataType.INT32
        or child.is_chunked()
        or not child._data.isa[Column[Int32]]()
        or len(child) > 4194304
        or len(source) > 1048576
    ):
        return None
    if len(source) * len(indices) > 4194304:
        return None
    ref physical = child._data[Column[Int32]]
    if physical._data.repeats() or physical._bits.repeats():
        return None
    return ListGatherPlan(
        name.copy(),
        expr._name.copy(),
        dtype,
        len(source),
        indices^,
        tree[1].integer != 0,
    )


def list_gather_key(plan: ListGatherPlan) -> String:
    return String("list_gather_int32:v2:") + plan.dtype.name()
