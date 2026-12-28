"""Pack two independently materialized Float32 features on the host."""
from dataframe import DataFrame, LazyFrame, Expr, Series
from dataframe.lazy import SELECT, SCAN_FRAME
from dataframe.expr import (
    STRUCT_PACK,
    STRUCT_RENAME,
    struct_pack_children,
    struct_pack_names,
    _append_shifted,
    Node,
)
from dataframe.storage.nested import StructColumn
from .materialize_projection import (
    plan_projection,
    execute_projection,
    projection_key,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings


def record_fields(region: LazyFrame) raises -> List[LazyFrame]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return []
    ref parts = nodes[1].exprs[0]._nodes
    var end = len(parts) - 1
    if end < 4:
        return []
    if parts[end].op == STRUCT_RENAME:
        if parts[end].left != end - 1:
            return []
        end -= 1
    if parts[end].op != STRUCT_PACK:
        return []
    var roots = struct_pack_children(parts[end])
    var names = struct_pack_names(parts[end])
    if (
        len(roots) != 2
        or len(names) != 2
        or names[0] == names[1]
        or roots[1] != end - 1
    ):
        return []
    if end != len(parts) - 1:
        names = struct_pack_names(parts[end + 1])
        if len(names) != 2 or names[0] == names[1]:
            return []
    var fields = List[LazyFrame]()
    var start = 0
    for i in range(2):
        if roots[i] <= start or roots[i] >= end:
            return []
        var child = List[Node]()
        var sub = List[Node]()
        for j in range(start, roots[i] + 1):
            sub.append(parts[j].copy())
        _append_shifted(child, sub, -start)
        var query = region.copy()
        query._plan._nodes[1].exprs[0] = Expr(child^, names[i].copy())
        if not plan_projection(query):
            return []
        fields.append(query^)
        start = roots[i] + 1
    return fields^


def record_key(region: LazyFrame) raises -> String:
    var key = String("struct_pack:v1")
    for field in record_fields(region):
        var tree = plan_projection(field)
        key += "/" + projection_key(tree.value())
    return key^


def execute_record(
    region: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var fields = List[Series]()
    var times = HandoffTimings()
    for field in record_fields(region):
        var tree = plan_projection(field)
        var result = execute_projection(field, tree.value(), zero_copy)
        fields.append(result[0].column(field._plan._nodes[1].exprs[0]._name))
        times.context_ns += result[1].context_ns
        times.upload_ns += result[1].upload_ns
        times.kernel_ns += result[1].kernel_ns
        times.finish_ns += result[1].finish_ns
    ref name = region._plan._nodes[1].exprs[0]._name
    return (DataFrame([Series(name, StructColumn(fields^))]), times^)
