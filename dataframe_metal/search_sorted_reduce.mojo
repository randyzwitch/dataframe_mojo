"""Metal binary search for direct integer search_sorted expressions."""
from std.time import perf_counter_ns
from std.sys import size_of
from .accelerator.gpu.target import MetalContext, METAL_TARGET
from dataframe import (
    StringColumn,
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
)
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.search_sorted import search_sorted_int
from .accelerator.gpu.typed_storage import _NativeReservation
from .search_sorted_plan import SearchSortedPlan, plan_search_sorted
from .text_insertion import search_text
from .row_selection_layout import row_scan_frame


def _search_column[
    dtype: DType
](
    ctx: MetalContext,
    scope: Scope,
    source: Series,
    targets: Series,
    plan: SearchSortedPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    # Only the sorted column needs to stay in memory across target
    # windows. Locate the null run once, outside schema-only planning.
    var nulls = source.null_count()
    var last = nulls > 0 and not source.get(0).is_null()
    var lo = 0 if last else nulls
    var hi = len(source) - nulls if last else len(source)
    var null_at = hi if last else 0
    if plan.side == 2:
        null_at += nulls
    var sorted_input = _place[dtype](
        scope, source, zero_copy and scope.info()[2] < 0
    )
    var memory = scope.info()
    var tile = 65536
    if memory[2] >= 0:
        tile = max(1, min(tile, (memory[2] - memory[0] - 1) // 32))
    timings.upload_ns += Int(perf_counter_ns()) - started
    var parts = List[Series]()
    for first in range(0, plan.target_rows, tile):
        started = Int(perf_counter_ns())
        var rows = min(plan.target_rows - first, tile)
        var portion = targets.slice(first, rows)
        var target_input = _place[dtype](
            scope, portion, zero_copy and memory[2] < 0
        )
        var target_validity = target_input.validity()
        var target_bits = target_validity.take() if target_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](
            1
        )
        var bytes = checked_mul(rows, size_of[UInt32]())
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
        )
        var output = ctx.enqueue_create_buffer[DType.uint32](rows)
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var host = List[UInt32](length=rows, fill=0)
        try:
            if rows > 0:
                ctx.enqueue_function[search_sorted_int[dtype]](
                    sorted_input.values(),
                    target_input.values(),
                    target_bits,
                    UInt64(sorted_input.value_offset),
                    UInt64(target_input.value_offset),
                    UInt64(target_input.validity_bit_offset),
                    UInt32(target_input.has_validity()),
                    UInt32(lo),
                    UInt32(hi),
                    UInt32(null_at),
                    UInt32(plan.side == 2),
                    UInt32(plan.descending),
                    UInt32(rows),
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
                ctx.enqueue_copy(host.unsafe_ptr(), output)
                scope.synchronize()
                scope.record_download(bytes)
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                sorted_input^,
                target_input^,
                target_bits^,
                output^,
                host^,
                reservation^,
            )
            raise error^
        timings.kernel_ns += Int(perf_counter_ns()) - started
        _ = (target_input^, target_bits^, output^, reservation^)
        parts.append(Series(plan.output, Column[UInt32](host^)))
    _ = sorted_input^
    return Series._from_chunks(parts)


def execute_search_sorted(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal search_sorted requires an Apple compilation target")
    else:
        var offered = plan_search_sorted(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: search_sorted was not accepted"
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        var targets: Series
        if plan.has_literal:
            if plan.dtype == DataType.STRING:
                targets = Series("", StringColumn([plan.text.copy()]))
            elif plan.literal_null:
                if plan.dtype == DataType.INT32:
                    targets = Series("", Column[Int32]([0], [False]))
                else:
                    targets = Series("", Column[Int64]([0], [False]))
            elif plan.dtype == DataType.INT32:
                targets = Series("", Column[Int32]([Int32(plan.literal)]))
            else:
                targets = Series("", Column[Int64]([plan.literal]))
        else:
            targets = frame.column(plan.target)
        var timings = HandoffTimings()
        if not len(source):
            var positions = List[UInt32](length=plan.target_rows, fill=0)
            return (
                DataFrame([Series(plan.output, Column[UInt32](positions^))]),
                timings^,
            )
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        var result: Series
        if plan.dtype == DataType.STRING:
            result = search_text(ctx, scope, source, targets, plan, timings)
        elif plan.dtype == DataType.INT32:
            result = _search_column[DType.int32](
                ctx, scope, source, targets, plan, zero_copy, timings
            )
        else:
            result = _search_column[DType.int64](
                ctx, scope, source, targets, plan, zero_copy, timings
            )
        scope.mark_success()
        return (DataFrame([result^], height=plan.target_rows), timings^)
