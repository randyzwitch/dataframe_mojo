"""Grouped Int32 quantiles from stable Metal key/value sort tickets."""
from dataframe.aggregation.reducer import quantile_of
from .quantile import QuantilePlan, _column, _ranks
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.kernels.partition import _same_value
from dataframe.lazy import AGG, SCAN_FRAME
from .general_sort_plan import GeneralSort, plan_general_sort
from .general_sort_reduce import _sorted_rows
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct GroupedQuantilePlan(Copyable, Movable):
    var key: String
    var field: QuantilePlan
    var sort: GeneralSort


@fieldwise_init
struct _GroupQuantile(Movable):
    var key: Int32
    var key_valid: Bool
    var value: Float64
    var value_valid: Bool


def plan_grouped_quantile(
    region: LazyFrame,
) raises -> Optional[GroupedQuantilePlan]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.kind != AGG
        or root.left != 0
        or len(root.group_keys()) != 1
        or len(root.exprs) != 1
    ):
        return None
    ref expression = root.exprs[0]
    var frame = row_scan_frame(region, 0)
    var key = root.group_keys()[0].copy()
    var field = _column(frame, expression)
    if (
        not field
        or field.value().dtype != DataType.INT32
        or key == field.value().name
        or field.value().output == key
        or key not in frame.columns()
        or frame.column(key).dtype() != DataType.INT32
    ):
        return None
    var value = field.value().name.copy()
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var sorted = plan_general_sort(
        prefix.sort([key, value], nulls_last=True, maintain_order=True)
    )
    if not sorted:
        return None
    return GroupedQuantilePlan(key^, field.take(), sorted.take())


def grouped_quantile_key(plan: GroupedQuantilePlan) -> String:
    return (
        String("grouped_quantile:v1:")
        + plan.field.method
        + ":"
        + String(plan.field.q)
        + ":int32"
    )


def execute_grouped_quantile(
    region: LazyFrame, plan: GroupedQuantilePlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal grouped quantiles require an Apple compilation target"
        )
    else:
        var frame = row_scan_frame(region, 0)
        var keys = frame.column(plan.key)
        if keys.is_chunked():
            keys = keys.rechunk()
        var values = frame.column(plan.field.name)
        if values.is_chunked():
            values = values.rechunk()
        ref key_column = keys._data[Column[Int32]]
        ref value_column = values._data[Column[Int32]]
        var groups = List[_GroupQuantile]()
        var group_at = List[Int](length=frame.height(), fill=-1)
        var times = HandoffTimings()
        if frame.height() > 0:
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var started = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            var sorted_rows = List[UInt32]()
            if plan.sort.compact:
                sorted_rows = _sorted_rows[DType.uint32](
                    scope,
                    frame,
                    plan.sort,
                    frame.height(),
                    zero_copy,
                    times,
                )
            else:
                sorted_rows = _sorted_rows[DType.uint64](
                    scope,
                    frame,
                    plan.sort,
                    frame.height(),
                    zero_copy,
                    times,
                )
            scope.mark_success()
            var finish_started = Int(perf_counter_ns())
            var start = 0
            while start < len(sorted_rows):
                var end = start + 1
                while end < len(sorted_rows) and _same_value(
                    keys, Int(sorted_rows[start]), Int(sorted_rows[end])
                ):
                    end += 1
                var first = sorted_rows[start]
                var present = 0
                for i in range(start, end):
                    var row = Int(sorted_rows[i])
                    if sorted_rows[i] < first:
                        first = sorted_rows[i]
                    if value_column._valid(row):
                        present += 1
                # The secondary value key puts nulls last in each group.
                # Read only the one or two ranks used by CPU interpolation.
                var result = Optional[Float64]()
                if present:
                    var interval = _ranks(plan.field, present)
                    var endpoints = List[Float64]()
                    for rank in range(interval[0], interval[1] + 1):
                        var at = Int(sorted_rows[start + rank])
                        endpoints.append(Float64(value_column._get(at)))
                    result = quantile_of(
                        endpoints^, interval[2], plan.field.method
                    )
                var key_valid = key_column._valid(Int(first))
                var key_value = key_column._get(
                    Int(first)
                ) if key_valid else Int32(0)
                group_at[Int(first)] = len(groups)
                groups.append(
                    _GroupQuantile(
                        key_value,
                        key_valid,
                        result.value() if result else Float64(0),
                        Bool(result),
                    )
                )
                start = end
            times.finish_ns += Int(perf_counter_ns()) - finish_started
        var key_values = List[Int32](capacity=len(groups))
        var key_validity = List[Bool](capacity=len(groups))
        var quantiles = List[Float64](capacity=len(groups))
        var quantile_validity = List[Bool](capacity=len(groups))
        if frame.height() > 0:
            for row in range(frame.height()):
                var group_index = group_at[row]
                if group_index < 0:
                    continue
                ref group = groups[group_index]
                key_values.append(group.key)
                key_validity.append(group.key_valid)
                quantiles.append(group.value)
                quantile_validity.append(group.value_valid)
        var result = DataFrame(
            [
                Series(
                    plan.key.copy(),
                    Column[Int32](key_values^, key_validity),
                ),
                Series(
                    plan.field.output.copy(),
                    Column[Float64](quantiles^, quantile_validity),
                ),
            ]
        )
        return (result^, times^)
