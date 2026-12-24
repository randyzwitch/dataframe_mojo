"""Stable Metal tickets for direct sorted values, positions and ordinal ranks."""
from dataframe import Column, DataFrame, LazyFrame, Series
from dataframe.expr import COL, RANK, EXPR_SORT, EXPR_ARG_SORT
from dataframe.lazy import SCAN_FRAME, SELECT
from .general_sort_plan import GeneralSort, plan_general_sort
from .general_sort_reduce import _sorted_rows
from .row_selection_layout import row_scan_frame
from .row_selection import gather_row_tickets
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from std.time import perf_counter_ns


@fieldwise_init
struct OrdinalRankPlan(Copyable, Movable):
    var column: String
    var output: String
    var op: Int
    var sort: GeneralSort


def plan_rank_ordinal(region: LazyFrame) raises -> Optional[OrdinalRankPlan]:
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
    if len(expression._nodes) != 2:
        return None
    ref source = expression._nodes[0]
    ref rank = expression._nodes[1]
    var nulls_last = rank.op == RANK or rank.integer != 0
    if (
        source.op != COL
        or rank.op not in [RANK, EXPR_SORT, EXPR_ARG_SORT]
        or (rank.op == RANK and rank.text != "ordinal")
        or rank.left != 0
        or rank.right >= 0
        or rank.extra >= 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if source.text not in frame.columns() or frame.height() > Int(UInt32.max):
        return None
    var descending = rank.min_count != 0
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var sorted = prefix.sort(
        source.text,
        descending=descending,
        nulls_last=nulls_last,
        maintain_order=True,
    )
    var offered = plan_general_sort(sorted)
    if not offered:
        return None
    return OrdinalRankPlan(
        source.text.copy(), expression._name.copy(), rank.op, offered.take()
    )


def execute_rank_ordinal(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal ordinal rank requires an Apple compilation target")
    else:
        var accepted = plan_rank_ordinal(region)
        if not accepted:
            raise Error(
                "Metal unsupported [rank]: ordinal rank was not accepted"
            )
        var plan = accepted.take()
        var frame = row_scan_frame(region, 0)
        var rows = frame.height()
        var times = HandoffTimings()
        var sorted_rows = List[UInt32]()
        if rows:
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var started = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            if plan.sort.compact:
                sorted_rows = _sorted_rows[DType.uint32](
                    scope, frame, plan.sort, rows, zero_copy, times
                )
            else:
                sorted_rows = _sorted_rows[DType.uint64](
                    scope, frame, plan.sort, rows, zero_copy, times
                )
            scope.mark_success()
        var finish = Int(perf_counter_ns())
        var result: DataFrame
        if plan.op == EXPR_SORT:
            var selected = DataFrame(
                [frame.column(plan.column).rename(plan.output)]
            )
            result = gather_row_tickets(selected, sorted_rows, False)
        elif plan.op == EXPR_ARG_SORT:
            var indices = List[Int64](capacity=rows)
            for ticket in sorted_rows:
                indices.append(Int64(ticket))
            result = DataFrame(
                [Series(plan.output.copy(), Column[Int64](indices^))]
            )
        else:
            var values = List[Int64](length=rows, fill=0)
            var valid = List[Bool](length=rows, fill=False)
            # NULLS LAST leaves exactly the non-null prefix to scatter.
            var count = rows - frame.column(plan.column).null_count()
            for i in range(count):
                var at = Int(sorted_rows[i])
                values[at] = Int64(i + 1)
                valid[at] = True
            result = DataFrame(
                [Series(plan.output.copy(), Column[Int64](values^, valid))]
            )
        times.finish_ns += Int(perf_counter_ns()) - finish
        return (result^, times^)
