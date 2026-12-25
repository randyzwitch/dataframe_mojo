"""Bounded grouping sets using one native reduction per level."""
from dataframe import Series, Column, DataFrame, DataType, Expr, LazyFrame
from dataframe.expr import COL, COUNT, SUM, is_grouping, grouping_value
from dataframe.planning.model import GROUPING_SETS, SCAN_FRAME
from dataframe.planning.properties import _set_members
from dataframe.frame import concat
from .group_plan import plan_grouped
from .group_reduce import execute_grouped
from .multi_plan import plan_bundle
from .multi_reduce import execute_bundle
from .accelerator.gpu.reduction_inputs import HandoffTimings


def grouping_levels(region: LazyFrame) raises -> List[LazyFrame]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return []
    ref root = nodes[1]
    if root.kind != GROUPING_SETS or root.left != 0:
        return []
    var width = len(root.group_keys())
    var size = len(root.grouping_membership())
    if width < 1 or width > 2 or size == 0 or size > width * 4 or size % width:
        return []
    var source = region._plan._frames[nodes[0].source_slot()].copy()
    if source.height() > 262144 or len(root.exprs) > 16:
        return []
    var names = root.group_keys().copy()
    for key in root.group_keys():
        if (
            key not in source.columns()
            or source.column(key).dtype() != DataType.INT32
        ):
            return []
    var reductions = List[Expr]()
    for e in root.exprs:
        if e._name in names:
            return []
        names.append(e._name.copy())
        if is_grouping(e):
            continue
        if (
            len(e._nodes) != 2
            or e._nodes[0].op != COL
            or e._nodes[1].left != 0
            or e._nodes[1].op not in [SUM, COUNT]
            or e._nodes[0].text not in source.columns()
            or source.column(e._nodes[0].text).dtype() != DataType.INT32
        ):
            return []
        reductions.append(e.copy())
    if len(reductions) != 1:
        return []
    var levels = List[LazyFrame]()
    # Retain observation and budget while replacing the grouping-sets node.
    var scan = region.copy()
    _ = scan._plan._nodes.pop()
    for keys in _set_members(root):
        if len(keys):
            var grouped = scan.group_by(keys).agg(reductions)
            if not plan_grouped(grouped):
                return []
            levels.append(grouped^)
        else:
            var total = scan.select_exprs(reductions)
            if not plan_bundle(total):
                return []
            levels.append(total^)
    return levels^


def execute_levels(
    region: LazyFrame, levels: List[LazyFrame], zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    ref root = region._plan._nodes[1]
    var members = _set_members(root)
    var parts = List[DataFrame]()
    var timings = HandoffTimings()
    for i in range(len(levels)):
        var result = execute_grouped(levels[i], zero_copy) if len(
            members[i]
        ) else execute_bundle(levels[i], zero_copy)
        timings.context_ns += result[1].context_ns
        timings.upload_ns += result[1].upload_ns
        timings.kernel_ns += result[1].kernel_ns
        timings.finish_ns += result[1].finish_ns
        # Produce the same column order and subtotal masks as the CPU
        # grouping-sets operator without evaluating a new host query.
        var height = result[0].height()
        var columns = List[Series]()
        for key in root.group_keys():
            if key in members[i]:
                columns.append(result[0].column(key))
            else:
                columns.append(Series.full_null(key, DataType.INT32, height))
        for expr in root.exprs:
            if is_grouping(expr):
                var mask = grouping_value(expr, members[i])
                columns.append(
                    Series(
                        expr._name,
                        Column[Int64](List[Int64](length=height, fill=mask)),
                    )
                )
            else:
                columns.append(result[0].column(expr._name))
        parts.append(DataFrame(columns^, height=height))
    return (concat(parts), timings^)
