"""Execute checked direct Int32/Int64 power projections on Metal."""
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.faults import data_fault
from .accelerator.gpu.integer_power import integer_power
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET, MetalContext
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumn
from .integer_power_plan import IntegerPowerPlan, plan_integer_power
from .row_selection_layout import row_scan_frame


def execute_integer_power(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal integer powers require an Apple compilation target")
    else:
        var offered = plan_integer_power(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: integer power was not accepted"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var timings = HandoffTimings()
        if plan.rows == 0:
            return (
                DataFrame([Series.full_null(plan.output, plan.dtype, 0)]),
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
        var left_source = frame.column(
            plan.left_column
        ) if not plan.left_is_literal else frame.column(plan.right_column)
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var parts = List[Series]()
        var window = 65536
        var budget = scope.info()[2]
        if budget >= 0:
            window = min(window, max(1, (budget - 4) // 40))
        var right_source = left_source.copy()
        if not plan.left_is_literal and not plan.right_is_literal:
            right_source = frame.column(plan.right_column)
        for start in range(0, plan.rows, window):
            var tile = plan.copy()
            tile.rows = min(window, plan.rows - start)
            var left = left_source.slice(start, tile.rows)
            var right = right_source.slice(start, tile.rows)
            if plan.dtype == DataType.INT32:
                parts.append(
                    _execute_power_width[DType.int32](
                        ctx, scope, right, left, tile, zero_copy, timings
                    )
                )
            else:
                parts.append(
                    _execute_power_width[DType.int64](
                        ctx, scope, right, left, tile, zero_copy, timings
                    )
                )
        var result = Series._from_chunks(parts)
        scope.mark_success()
        return (DataFrame([result^], height=plan.rows), timings^)


def _execute_power_width[
    D: DType
](
    ctx: MetalContext,
    scope: Scope,
    secondary: Series,
    primary: Series,
    plan: IntegerPowerPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var left = _place[D](scope, primary, zero_copy)
    var right = left.copy()
    if not plan.left_is_literal and not plan.right_is_literal:
        right = _place[D](scope, secondary, zero_copy)
    var output_bytes = checked_mul(plan.rows, size_of[Scalar[D]]() + 2)
    var reservation = _NativeReservation(
        scope,
        checked_mul(output_bytes, 2) + 1 + plan.rows,
        owned=output_bytes + 1,
        staging=output_bytes + plan.rows,
    )
    var output = ctx.enqueue_create_buffer[D](plan.rows)
    var validity = ctx.enqueue_create_buffer[DType.uint8](plan.rows)
    var status = ctx.enqueue_create_buffer[DType.uint8](plan.rows)
    var left_bits_opt = left.validity()
    var right_bits_opt = right.validity()
    var bits = ctx.enqueue_create_buffer[DType.uint8](1)
    var left_bits = left_bits_opt.take() if left_bits_opt else bits.copy()
    var right_bits = right_bits_opt.take() if right_bits_opt else bits.copy()
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var values = List[Scalar[D]](length=plan.rows, fill=0)
    var valid_bytes = List[UInt8](length=plan.rows, fill=0)
    var statuses = List[UInt8](length=plan.rows, fill=0)
    try:
        ctx.enqueue_function[integer_power[D]](
            left.values(),
            left_bits,
            right.values(),
            right_bits,
            UInt64(left.value_offset),
            UInt64(left.validity_bit_offset),
            UInt32(left.has_validity()),
            UInt64(right.value_offset),
            UInt64(right.validity_bit_offset),
            UInt32(right.has_validity()),
            UInt32(plan.left_is_literal),
            UInt32(plan.right_is_literal),
            plan.left_literal,
            plan.right_literal,
            UInt32(plan.rows),
            output,
            validity,
            status,
            grid_dim=(plan.rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(values.unsafe_ptr(), output)
        ctx.enqueue_copy(valid_bytes.unsafe_ptr(), validity)
        ctx.enqueue_copy(statuses.unsafe_ptr(), status)
        scope.synchronize()
        scope.record_download(output_bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            left^,
            right^,
            left_bits^,
            right_bits^,
            bits^,
            output^,
            validity^,
            status^,
            values^,
            valid_bytes^,
            statuses^,
            reservation^,
        )
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    var valid = List[Bool](capacity=plan.rows)
    for row in range(plan.rows):
        if statuses[row] == 1:
            raise data_fault(String(D) + " pow requires a nonnegative exponent")
        if statuses[row] == 2:
            raise data_fault(String(D) + " pow overflow")
        if statuses[row] > 2 or valid_bytes[row] > 1:
            raise data_fault("Invalid Metal integer power result")
        valid.append(valid_bytes[row] != 0)
    _ = (
        left^,
        right^,
        left_bits^,
        right_bits^,
        bits^,
        output^,
        validity^,
        status^,
        valid_bytes^,
        statuses^,
        reservation^,
    )
    return Series(plan.output, Column[Scalar[D]](values^, valid))
