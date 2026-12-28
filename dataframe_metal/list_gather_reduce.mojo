"""Metal binary parent lookup and child gather for Int32 List gather."""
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
from dataframe.storage.column import _pack_bits
from .accelerator.gpu.target import MetalContext, METAL_TARGET
from .accelerator.gpu.list_gather import list_gather_int32
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from .list_gather_plan import ListGatherPlan, plan_list_gather
from .row_selection_layout import row_scan_frame


def _gather_child(
    ctx: MetalContext,
    scope: Scope,
    source: ListColumn,
    child: Series,
    offsets: List[Int64],
    child_rows: Int,
    indices: List[Int],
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
    device_bytes = checked_add(device_bytes, checked_mul(len(indices), 8))
    var staging_bytes = checked_add(
        checked_add(offset_bytes, result_bytes), checked_mul(len(indices), 8)
    )
    var positions64 = List[Int64](capacity=len(indices))
    for i in indices:
        positions64.append(Int64(i))
    var total_bytes = checked_add(device_bytes, staging_bytes)
    var reservation = _NativeReservation(
        scope,
        total_bytes,
        owned=device_bytes,
        staging=staging_bytes,
    )
    var source_offsets = ctx.enqueue_create_buffer[DType.int64](len(offsets))
    var output_offsets = ctx.enqueue_create_buffer[DType.int64](len(offsets))
    var positions = ctx.enqueue_create_buffer[DType.int64](len(indices))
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
        scope.enqueue_upload(ctx, positions, positions64.unsafe_ptr())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[list_gather_int32](
            source_offsets,
            output_offsets,
            positions,
            input.values(),
            child_bits,
            UInt64(input.value_offset),
            UInt64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(len(offsets) - 1),
            UInt32(child_rows),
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
            positions^,
            output_offsets^,
            output_values^,
            output_validity^,
            child_bits^,
            host_values^,
            host_validity^,
            positions64^,
            reservation^,
        )
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](capacity=child_rows)
    for bit in host_validity:
        if bit > 1:
            raise Error("Invalid Metal list gather validity")
        valid.append(bit != 0)
    _ = (
        input^,
        source_offsets^,
        positions^,
        output_offsets^,
        output_values^,
        output_validity^,
        child_bits^,
        host_validity^,
        positions64^,
        reservation^,
    )
    timings.finish_ns += Int(perf_counter_ns()) - started
    return Series("item", Column[Int32](host_values^, valid))


def execute_list_gather(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal list gather requires an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var offered = plan_list_gather(region)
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
            if valid:
                var count = lists._end(row) - lists._start(row)
                if not plan.nullable:
                    for index in plan.indices:
                        if index < -count or index >= count:
                            raise Error(
                                "list.gather index "
                                + String(index)
                                + " is out of bounds for a list of length "
                                + String(count)
                            )
                child_rows += len(plan.indices)
            offsets.append(Int64(child_rows))
        var timings = HandoffTimings()
        var out_child: Series
        if len(child) == 0:
            out_child = Series(
                "item",
                Column[Int32](
                    List[Int32](length=child_rows, fill=0),
                    List[Bool](length=child_rows, fill=False),
                ),
            )
        elif child_rows == 0:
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
            out_child = _gather_child(
                ctx,
                scope,
                lists,
                child,
                offsets,
                child_rows,
                plan.indices,
                zero_copy,
                timings,
            )
            scope.mark_success()
        var parent_bits = _pack_bits(parent_valid)
        var output = Series(
            plan.output,
            ListColumn(offsets^, out_child^, parent_bits^),
        )
        return (DataFrame([output^], height=plan.rows), timings^)
