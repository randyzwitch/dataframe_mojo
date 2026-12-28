"""Execute reflected scalar-left shifts over native integer columns."""
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import SHIFT_LEFT, SHIFT_RIGHT
from .accelerator.faults import data_fault
from .accelerator.gpu.reverse_shift import reverse_shift
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .reverse_shift_plan import ReverseShiftPlan, plan_reverse_shift, WIDTHS
from .row_selection_layout import row_scan_frame


def execute_reverse_shift(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal reflected shifts require an Apple compilation target"
        )
    else:
        var offered = plan_reverse_shift(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: reflected shift was not accepted"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var timings = HandoffTimings()
        if plan.rows == 0:
            return (
                DataFrame([Series.full_null(plan.output, DataType.INT64, 0)]),
                timings^,
            )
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
                var parts = List[Series]()
                var source = frame.column(plan.column)
                var window = 65536
                var budget = scope.info()[2]
                if budget >= 0:
                    window = min(window, max(1, (budget - 1) // 40))
                for offset in range(0, plan.rows, window):
                    var tile = plan.copy()
                    tile.rows = min(window, plan.rows - offset)
                    parts.append(
                        _execute_reverse_shift_width[D](
                            scope,
                            source.slice(offset, tile.rows),
                            tile,
                            zero_copy,
                            timings,
                        )
                    )
                var result = Series._from_chunks(parts)
                scope.mark_success()
                return (DataFrame([result^], height=plan.rows), timings^)
        raise Error("Invalid reflected shift input width")


def _execute_reverse_shift_width[
    D: DType
](
    scope: Scope,
    source: Series,
    plan: ReverseShiftPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var input = _place[D](scope, source, zero_copy)
    var bytes = checked_mul(plan.rows, size_of[Int64]() + 1)
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
    )
    var output = ctx.enqueue_create_buffer[DType.int64](plan.rows)
    var validity = ctx.enqueue_create_buffer[DType.uint8](plan.rows)
    var bits_opt = input.validity()
    var input_bits = bits_opt.take() if bits_opt else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var values = List[Int64](unsafe_uninit_length=plan.rows)
    var valid_bytes = List[UInt8](unsafe_uninit_length=plan.rows)
    try:
        if plan.op == SHIFT_LEFT:
            ctx.enqueue_function[reverse_shift[D, SHIFT_LEFT]](
                input.values(),
                input_bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(plan.rows),
                plan.literal,
                output,
                validity,
                grid_dim=(plan.rows + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[reverse_shift[D, SHIFT_RIGHT]](
                input.values(),
                input_bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(plan.rows),
                plan.literal,
                output,
                validity,
                grid_dim=(plan.rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.enqueue_download(ctx, validity, valid_bytes.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            input_bits^,
            output^,
            validity^,
            values^,
            valid_bytes^,
            reservation^,
        )
        raise error^
    _ = (input^, input_bits^, output^, validity^)
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](capacity=plan.rows)
    for row in range(plan.rows):
        if valid_bytes[row] == 2:
            raise data_fault(
                "cannot shift by a negative number of places: "
                + String(values[row])
            )
        valid.append(valid_bytes[row] != 0)
    _ = (valid_bytes^, reservation^)
    var result = Series(plan.output, Column[Int64](values^, valid))
    timings.finish_ns += Int(perf_counter_ns()) - started
    return result^
