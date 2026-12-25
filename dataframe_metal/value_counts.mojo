"""Direct integer Expr.value_counts from stable Metal sort tickets."""
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StructColumn,
)
from dataframe.expr import COL, VALUE_COUNTS, split_names
from dataframe.lazy import SCAN_FRAME, SELECT
from std.time import perf_counter_ns
from dataframe.kernels.partition import _same_value
from .general_sort_plan import GeneralSort, plan_general_sort
from .general_sort_reduce import _sorted_rows
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ValueCountsPlan(Copyable, Movable):
    var source: String
    var value_name: String
    var count_name: String
    var output: String
    var by_count: Bool
    var normalize: Bool
    var sort: GeneralSort


@fieldwise_init
struct _CountedValue(Copyable, ImplicitlyCopyable, Movable):
    var first: UInt32
    var count: UInt32
    var position: Int


def _frequency(a: _CountedValue, b: _CountedValue) -> Bool:
    # Ties preserve the device's ascending value order with nulls last.
    return a.count > b.count if a.count != b.count else a.position < b.position


def plan_value_counts(region: LazyFrame) raises -> Optional[ValueCountsPlan]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref select = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or select.kind != SELECT
        or select.left != 0
        or len(select.exprs) != 1
    ):
        return None
    ref expression = select.exprs[0]
    if len(expression._nodes) != 2 or expression._nodes[0].op != COL:
        return None
    ref node = expression._nodes[1]
    if (
        node.op != VALUE_COUNTS
        or node.left != 0
        or node.right >= 0
        or node.extra >= 0
    ):
        return None
    var names = split_names(node.text)
    if len(names) != 2 or names[0] == names[1]:
        # Binding reports a count/value field name collision. Decline here
        # so the normal CPU validation keeps reporting it.
        return None
    var frame = row_scan_frame(region, 0)
    var source_name = expression._nodes[0].text.copy()
    if source_name not in frame.columns():
        return None
    var source = frame.column(source_name)
    if not source.dtype().is_integer() or source.dtype().bit_width() > 64:
        return None
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var accepted = plan_general_sort(
        prefix.sort([source_name], nulls_last=True, maintain_order=True)
    )
    if not accepted:
        return None
    return ValueCountsPlan(
        source_name.copy(),
        names[0].copy(),
        names[1].copy(),
        expression._name.copy(),
        (node.integer & 1) != 0,
        (node.integer & 2) != 0,
        accepted.take(),
    )


def value_counts_key(plan: ValueCountsPlan) -> String:
    return (
        String("value_counts:v1:")
        + plan.sort.fields[0].dtype.name()
        + ":"
        + String(Int(plan.by_count))
        + ":"
        + String(Int(plan.normalize))
    )


def execute_value_counts(
    region: LazyFrame, plan: ValueCountsPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal value_counts requires an Apple compilation target")
    else:
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        if source.is_chunked():
            source = source.rechunk()
        var groups = List[_CountedValue]()
        var times = HandoffTimings()
        if len(source) > 0:
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var started = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            var sorted_tickets = List[UInt32]()
            if plan.sort.compact:
                sorted_tickets = _sorted_rows[DType.uint32](
                    scope,
                    frame,
                    plan.sort,
                    frame.height(),
                    zero_copy,
                    times,
                )
            else:
                sorted_tickets = _sorted_rows[DType.uint64](
                    scope,
                    frame,
                    plan.sort,
                    frame.height(),
                    zero_copy,
                    times,
                )
            scope.mark_success()
            var started_finish = Int(perf_counter_ns())
            var start = 0
            while start < len(sorted_tickets):
                var end = start + 1
                while end < len(sorted_tickets) and _same_value(
                    source, Int(sorted_tickets[start]), Int(sorted_tickets[end])
                ):
                    end += 1
                groups.append(
                    _CountedValue(
                        sorted_tickets[start], UInt32(end - start), start
                    )
                )
                start = end
            if plan.by_count:
                sort(groups, _frequency)
            times.finish_ns += Int(perf_counter_ns()) - started_finish
        var finish_started = Int(perf_counter_ns())
        var picked_rows = List[Int](capacity=len(groups))
        var counts = List[UInt32]()
        var proportions = List[Float64]()
        for group in groups:
            picked_rows.append(Int(group.first))
            if plan.normalize:
                proportions.append(Float64(group.count) / Float64(len(source)))
            else:
                counts.append(group.count)
        var values = source.take(picked_rows).rename(plan.value_name.copy())
        var tally = Series(
            plan.count_name.copy(), Column[Float64](proportions^)
        ) if plan.normalize else Series(
            plan.count_name.copy(), Column[UInt32](counts^)
        )
        var fields: List[Series] = [values^, tally^]
        var result = DataFrame(
            [Series(plan.output.copy(), StructColumn(fields^))]
        )
        times.finish_ns += Int(perf_counter_ns()) - finish_started
        return (result^, times^)
