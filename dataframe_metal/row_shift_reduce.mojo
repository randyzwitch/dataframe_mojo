"""Shift numeric values and validity on Metal, returning result-sized columns."""
from std.time import perf_counter_ns
from std.sys import size_of
from .accelerator.faults import data_fault
from .accelerator.gpu.target import MetalContext
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.row_shift import shift_native
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import (
    _NativeReservation,
)
from .row_shift_plan import RowShiftPlan, plan_row_shift
from .row_selection_layout import row_scan_frame


def _shift_column[
    dtype: DType
](
    ctx: MetalContext,
    scope: Scope,
    source: Series,
    period: Int32,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    difference: Bool,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var input = _place[dtype](scope, source, zero_copy)
    var rows = input.length
    var bytes = checked_mul(rows, size_of[Scalar[dtype]]() + 1)
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
    )
    var output_values = ctx.enqueue_create_buffer[dtype](rows)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](rows)
    var input_validity = input.validity()
    var bits = (
        input_validity.take() if input_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var values = List[Scalar[dtype]](length=rows, fill=0)
    var valid_bytes = List[UInt8](length=rows, fill=0)
    try:
        ctx.enqueue_function[shift_native[dtype]](
            input.values(),
            bits,
            output_values,
            output_validity,
            UInt32(rows),
            period,
            Int64(input.value_offset),
            Int64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(difference),
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(values.unsafe_ptr(), output_values)
        ctx.enqueue_copy(valid_bytes.unsafe_ptr(), output_validity)
        scope.synchronize()
        scope.record_download(bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            output_values^,
            output_validity^,
            bits^,
            values^,
            valid_bytes^,
            reservation^,
        )
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](length=rows, fill=False)
    for row in range(rows):
        if valid_bytes[row] > 1:
            raise data_fault("integer subtraction overflow")
        valid[row] = valid_bytes[row] != 0
    var result = Series(source.name(), Column[Scalar[dtype]](values^, valid))
    _ = (
        input^,
        output_values^,
        output_validity^,
        bits^,
        valid_bytes^,
        reservation^,
    )
    timings.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_row_shift(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal row shifts require an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var offered = plan_row_shift(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: row shift was not accepted"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        if not plan.rows:
            var empty = List[Series]()
            for i in range(len(plan.columns)):
                empty.append(
                    frame.column(plan.columns[i]).rename(plan.outputs[i])
                )
            return (DataFrame(empty^), HandoffTimings())
        var timings = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        var columns = List[Series](capacity=len(plan.columns))
        for i in range(len(plan.columns)):
            var source = frame.column(plan.columns[i])
            comptime types: Array[DType, 3] = [
                DType.int32,
                DType.int64,
                DType.float32,
            ]
            comptime for j in range(len(types)):
                comptime D = types[j]
                if source.dtype() == DataType.of(D):
                    var shifted = _shift_column[D](
                        ctx,
                        scope,
                        source,
                        plan.period,
                        zero_copy,
                        timings,
                        plan.difference,
                    )
                    columns.append(shifted.rename(plan.outputs[i]))
        var result = DataFrame(columns^, height=plan.rows)
        scope.mark_success()
        return (result^, timings^)
