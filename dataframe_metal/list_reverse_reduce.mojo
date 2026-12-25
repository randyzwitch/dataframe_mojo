"""Metal binary parent lookup and child gather for Int32 list transforms."""
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    ListColumn,
    Series,
)
from dataframe.checked import OVERFLOW
from dataframe.storage.column import _pack_bits
from dataframe.kernels.list_transforms import _slice_bounds
from .accelerator.gpu.target import MetalContext, METAL_TARGET
from .accelerator.gpu.list_reverse import list_gather_int32
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from dataframe.storage.boolean import BoolColumn
from .list_compact import compact_list_children
from .list_reverse_plan import ListReversePlan, plan_list_reverse
from .row_selection_layout import row_scan_frame


def _gather_child(
    ctx: MetalContext,
    scope: Scope,
    source: ListColumn,
    child: Series,
    offsets: List[Int64],
    child_rows: Int,
    plan: ListReversePlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var input = _place[DType.int32](scope, child, zero_copy)
    var offset_bytes = checked_mul(len(offsets), size_of[Int64]())
    var child_bytes = checked_mul(child_rows, size_of[Int32]())
    var validity_bytes = checked_mul(child_rows, size_of[UInt8]())
    var result_bytes = checked_add(child_bytes, validity_bytes)
    var dummy_validity_bytes = size_of[
        UInt8
    ]() if not input.has_validity() else 0
    var device_bytes = checked_add(
        checked_add(checked_mul(offset_bytes, 2), result_bytes),
        dummy_validity_bytes,
    )
    var staging_bytes = checked_add(offset_bytes, result_bytes)
    var total_bytes = checked_add(device_bytes, staging_bytes)
    var reservation = _NativeReservation(
        scope,
        total_bytes,
        owned=device_bytes,
        staging=staging_bytes,
    )
    var source_offsets = ctx.enqueue_create_buffer[DType.int64](len(offsets))
    var output_offsets = ctx.enqueue_create_buffer[DType.int64](len(offsets))
    var output_values = ctx.enqueue_create_buffer[DType.int32](child_rows)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](child_rows)
    var child_validity = input.validity()
    var child_bits = (
        child_validity.take() if child_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    var source_base = source._offset
    var host_values = List[Int32](length=child_rows, fill=0)
    var host_validity = List[UInt8](length=child_rows, fill=0)
    try:
        scope.enqueue_upload(
            ctx,
            source_offsets,
            source._offsets[].span().unsafe_ptr().unsafe_offset(source_base),
        )
        scope.enqueue_upload(ctx, output_offsets, offsets.unsafe_ptr())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[list_gather_int32](
            source_offsets,
            output_offsets,
            input.values(),
            child_bits,
            UInt64(input.value_offset),
            UInt64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(len(offsets) - 1),
            UInt32(child_rows),
            UInt32(plan.step),
            # A zero shift bounds-checks each fixed slot, including null
            # parents with fewer physical children than the requested width.
            UInt32(plan.shifted or plan.to_array),
            UInt32(plan.differenced),
            Int64(plan.offset),
            Int32(plan.sort_flags),
            output_values,
            output_validity,
            grid_dim=(child_rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(host_values.unsafe_ptr(), output_values)
        ctx.enqueue_copy(host_validity.unsafe_ptr(), output_validity)
        scope.synchronize()
        scope.record_download(result_bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            source_offsets^,
            output_offsets^,
            output_values^,
            output_validity^,
            child_bits^,
            host_values^,
            host_validity^,
            reservation^,
        )
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](capacity=child_rows)
    for bit in host_validity:
        if plan.differenced and bit == 2:
            raise Error(String(DType.int32) + " subtraction" + OVERFLOW)
        if bit > 1:
            raise Error("Invalid Metal list gather validity")
        valid.append(bit != 0)
    _ = (
        input^,
        source_offsets^,
        output_offsets^,
        output_values^,
        output_validity^,
        child_bits^,
        host_validity^,
        reservation^,
    )
    timings.finish_ns += Int(perf_counter_ns()) - started
    return Series("item", Column[Int32](host_values^, valid))


def execute_list_reverse(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal list gather requires an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var offered = plan_list_reverse(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: list gather was not accepted"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var source_series = frame.column(plan.source)
        ref lists = source_series._data[ListColumn]
        var child = lists.child()
        var offsets = List[Int64](capacity=plan.rows + 1)
        var parent_valid = List[Bool](capacity=plan.rows)
        var child_rows = 0
        offsets.append(0)
        for row in range(plan.rows):
            var valid = lists._valid(row)
            parent_valid.append(valid)
            if plan.to_array:
                child_rows = checked_add(child_rows, plan.length)
            elif valid:
                var count = lists._end(row) - lists._start(row)
                if plan.sliced:
                    # The CPU clips the original start and end independently.
                    # A range starting before zero can therefore be shorter
                    # than its requested length, even if the row is long.
                    var bounds = _slice_bounds(plan.offset, plan.length, count)
                    count = bounds[1] - bounds[0]
                elif plan.step:
                    # Count i = offset + j * step with i strictly below count.
                    # Subtract first so a large step never overflows a sum.
                    if plan.offset >= count:
                        count = 0
                    else:
                        count = 1 + (count - 1 - plan.offset) // plan.step
                child_rows = checked_add(child_rows, count)
            offsets.append(Int64(child_rows))
        var timings = HandoffTimings()
        var out_child: Series
        if child_rows == 0:
            if plan.evaluate:
                out_child = Series("item", BoolColumn(List[Bool]()))
            else:
                out_child = Series("item", Column[Int32]([]))
        else:
            var started = Int(perf_counter_ns())
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var ctx = scope.context()
            timings.context_ns = Int(perf_counter_ns()) - started
            if plan.compact:
                out_child = compact_list_children(
                    scope, lists, offsets, zero_copy, timings, plan
                )
            else:
                out_child = _gather_child(
                    ctx,
                    scope,
                    lists,
                    child,
                    offsets,
                    child_rows,
                    plan,
                    zero_copy,
                    timings,
                )
            scope.mark_success()
        var parent_bits = _pack_bits(parent_valid)
        var output = Series(
            plan.output,
            ListColumn(offsets^, out_child^, parent_bits^),
        )
        if plan.to_array:
            output = output.with_dtype(plan.dtype)
        elif plan.dtype.is_array():
            output = output.cast(plan.dtype)
        return (DataFrame([output^], height=plan.rows), timings^)
