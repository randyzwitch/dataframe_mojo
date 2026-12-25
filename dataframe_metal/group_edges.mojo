"""Stable Metal ticket selection for the rows at each group edge."""
from dataframe import DataFrame, LazyFrame, Series, col
from dataframe.expr import COL, CUM_COUNT, LE, LIT_INT, OVER, split_names
from dataframe.lazy import (
    FILTER,
    ROW_INDEX,
    SCAN_FRAME,
    SELECT,
    SORT,
    WITH_COLUMNS,
)
from dataframe.planning.properties import _same_expr
from .general_sort_plan import GeneralSort, plan_general_sort
from .general_sort_reduce import _sorted_rows
from .rank_ordinal import _same_key
from .row_selection import gather_row_tickets
from .row_selection_layout import row_scan_frame
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from std.time import perf_counter_ns


@fieldwise_init
struct GroupEdgesPlan(Copyable, Movable):
    var keys: List[String]
    var count: Int
    var tail: Bool
    var sort: GeneralSort


def _same_plan_shape(actual: LazyFrame, expected: LazyFrame) -> Bool:
    if len(actual._plan._nodes) != len(expected._plan._nodes):
        return False
    for i in range(len(actual._plan._nodes)):
        ref a = actual._plan._nodes[i]
        ref b = expected._plan._nodes[i]
        if (
            a.kind != b.kind
            or a.left != b.left
            or a.right != b.right
            or a.names != b.names
            or a.names2 != b.names2
            or a.flags != b.flags
            or a.text != b.text
            or a.offset != b.offset
            or a.length != b.length
            or a.maintain_order != b.maintain_order
            or len(a.exprs) != len(b.exprs)
        ):
            return False
        for j in range(len(a.exprs)):
            if not _same_expr(a.exprs[j], b.exprs[j]):
                return False
    return True


def plan_group_edges(region: LazyFrame) raises -> Optional[GroupEdgesPlan]:
    if len(region._plan._nodes) != 6:
        return None
    ref scan = region._plan._nodes[0]
    ref row_index = region._plan._nodes[1]
    ref windows = region._plan._nodes[2]
    ref filter = region._plan._nodes[3]
    ref sort_node = region._plan._nodes[4]
    ref select = region._plan._nodes[5]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or row_index.kind != ROW_INDEX
        or row_index.left != 0
        or windows.kind != WITH_COLUMNS
        or windows.left != 1
        or len(windows.exprs) != 2
        or filter.kind != FILTER
        or filter.left != 2
        or len(filter.exprs) != 1
        or sort_node.kind != SORT
        or sort_node.left != 3
        or select.kind != SELECT
        or select.left != 4
    ):
        return None
    ref predicate = filter.exprs[0]
    if (
        len(predicate._nodes) != 3
        or predicate._nodes[2].op != LE
        or predicate._nodes[2].left != 0
        or predicate._nodes[2].right != 1
        or predicate._nodes[0].op != COL
        or predicate._nodes[1].op != LIT_INT
        or predicate._nodes[1].integer < 0
    ):
        return None
    var count_name = predicate._nodes[0].text.copy()
    var n = Int(predicate._nodes[1].integer)
    var row_name = row_index.names[0].copy() if row_index.names else String()
    if not row_name:
        return None
    ref count_expr = windows.exprs[1]
    if count_expr._name != count_name or len(count_expr._nodes) != 3:
        return None
    ref cumulative = count_expr._nodes[1]
    ref over = count_expr._nodes[2]
    if cumulative.op != CUM_COUNT or over.op != OVER or not over.text2:
        return None
    var tail = cumulative.min_count != 0
    var keys = split_names(over.text2)
    var frame = row_scan_frame(region, 0)
    var names = frame.columns()
    var first = windows.exprs[0]._name.copy()
    for added in [row_name.copy(), first.copy(), count_name.copy()]:
        if not added or added in names:
            return None
        names.append(added.copy())
    if not keys:
        return None
    var checked = List[String]()
    for key in keys:
        if key not in frame.columns() or key in checked:
            return None
        checked.append(key.copy())
    # Rebuild the exact expansion on the original scan, including order and
    # mapping flags. Do not register a second runtime or evaluate a scan.
    var prefix = region.copy()
    for _ in range(5):
        _ = prefix._plan._nodes.pop()
    var expected = (
        prefix.with_row_index(row_name)
        .with_columns(
            [
                col(row_name).first().over(keys).alias(first),
                col(row_name).cum_count(tail).over(keys).alias(count_name),
            ]
        )
        .filter(col(count_name) <= n)
        .sort([first.copy(), row_name.copy()])
        .select(frame.columns())
    )
    if not _same_plan_shape(region, expected):
        return None
    var sort = plan_general_sort(
        prefix.sort(keys, nulls_last=True, maintain_order=True)
    )
    if not sort:
        return None
    return GroupEdgesPlan(keys^, n, tail, sort.take())


def execute_group_edges(
    region: LazyFrame, plan: GroupEdgesPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal group edge selection requires an Apple compilation target"
        )
    else:
        var frame = row_scan_frame(region, 0)
        var times = HandoffTimings()
        var tickets = List[UInt32]()
        if frame.height() > Int(UInt32.max):
            raise Error("Metal group edge selection exceeds UInt32 row tickets")
        if frame.height() > 0 and plan.count > 0:
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var started = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            var sorted = List[UInt32]()
            if plan.sort.compact:
                sorted = _sorted_rows[DType.uint32](
                    scope, frame, plan.sort, frame.height(), zero_copy, times
                )
            else:
                sorted = _sorted_rows[DType.uint64](
                    scope, frame, plan.sort, frame.height(), zero_copy, times
                )
            scope.mark_success()
            started = Int(perf_counter_ns())
            var keys = List[Series]()
            for name in plan.keys:
                var source = frame.column(name)
                keys.append(
                    source.rechunk() if source.is_chunked() else source^
                )
            # The first stable ticket in each run gives the group's encounter
            # order. Storing its span there avoids a second sort or one
            # allocation per group, including for singletons.
            var starts = List[UInt32](length=len(sorted), fill=0)
            var sizes = List[UInt32](length=len(sorted), fill=0)
            var start = 0
            while start < len(sorted):
                var end = start + 1
                while end < len(sorted) and _same_key(
                    keys, Int(sorted[start]), Int(sorted[end])
                ):
                    end += 1
                var take = min(plan.count, end - start)
                var first = Int(sorted[start])
                starts[first] = UInt32(end - take if plan.tail else start)
                sizes[first] = UInt32(take)
                start = end
            for row in range(len(sizes)):
                for j in range(Int(sizes[row])):
                    tickets.append(sorted[Int(starts[row]) + j])
            times.finish_ns += Int(perf_counter_ns()) - started
        var finish = Int(perf_counter_ns())
        var result = gather_row_tickets(frame, tickets, False)
        times.finish_ns += Int(perf_counter_ns()) - finish
        return (result^, times^)
