"""Emit stable merge tickets and gather rows from two sorted frame inputs."""
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import Column, DataFrame, DataType, LazyFrame, Series, concat
from .accelerator.gpu.merge_ordered import merge_ordered_tickets
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .merge_ordered_plan import MergeOrderedPlan, plan_merge_ordered
from .row_selection import gather_row_tickets
from .row_selection_layout import row_scan_frame


comptime WIDTHS: Array[DType, 8] = [
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
]


def execute_merge_ordered(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal ordered merge requires an Apple compilation target")
    else:
        var offered = plan_merge_ordered(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: sorted merge was not accepted"
            )
        var plan = offered.take()
        var left = row_scan_frame(region, 0)
        var right = row_scan_frame(region, 1)
        var combined = concat([left.copy(), right.copy()])
        var timings = HandoffTimings()
        if plan.rows == 0:
            return (combined^, timings^)
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        comptime for i in range(len(WIDTHS)):
            comptime D = WIDTHS[i]
            if plan.dtype == DataType.of(D):
                var tickets = _merge_ordered_width[D](
                    scope, left, right, plan, zero_copy, timings
                )
                var output = gather_row_tickets(combined, tickets, False)
                scope.mark_success()
                return (output^, timings^)
        raise Error("Invalid Metal ordered merge key width")


def _merge_ordered_width[
    D: DType
](
    scope: Scope,
    left: DataFrame,
    right: DataFrame,
    plan: MergeOrderedPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> List[UInt32]:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var left_key = _place[D](scope, left.column(plan.key), zero_copy)
    var right_key = _place[D](scope, right.column(plan.key), zero_copy)
    var ticket_bytes = checked_mul(plan.rows, size_of[UInt32]())
    var reservation = _NativeReservation(
        scope,
        checked_mul(ticket_bytes, 2) + 2,
        owned=ticket_bytes + 2,
        staging=ticket_bytes,
    )
    var output = ctx.enqueue_create_buffer[DType.uint32](plan.rows)
    var left_bits_opt = left_key.validity()
    var right_bits_opt = right_key.validity()
    var left_bits = (
        left_bits_opt.take() if left_bits_opt else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    var right_bits = (
        right_bits_opt.take() if right_bits_opt else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var tickets = List[UInt32](unsafe_uninit_length=plan.rows)
    try:
        ctx.enqueue_function[merge_ordered_tickets[D]](
            left_key.values(),
            left_bits,
            UInt64(left_key.value_offset),
            UInt64(left_key.validity_bit_offset),
            UInt32(left_key.has_validity()),
            UInt32(plan.left_rows),
            right_key.values(),
            right_bits,
            UInt64(right_key.value_offset),
            UInt64(right_key.validity_bit_offset),
            UInt32(right_key.has_validity()),
            UInt32(plan.right_rows),
            UInt32(plan.rows),
            output,
            grid_dim=(plan.rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(tickets.unsafe_ptr(), output)
        scope.synchronize()
        scope.record_download(ticket_bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            left_key^,
            right_key^,
            left_bits^,
            right_bits^,
            output^,
            tickets^,
            reservation^,
        )
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    _ = (left_key^, right_key^, left_bits^, right_bits^, output^, reservation^)
    return tickets^
