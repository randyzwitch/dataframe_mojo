"""Shift numeric values and validity on Metal, returning result-sized columns."""
from std.time import perf_counter_ns
from std.sys import size_of
from .accelerator.gpu.target import MetalContext
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.row_shift import shift_native
from .accelerator.faults import data_fault
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import (
    _NativeReservation,
)
from .row_shift_plan import ROW_MOVE_TYPES, RowShiftPlan, plan_row_shift
from .row_selection_layout import row_scan_frame


def _shift_column[
    dtype: DType, result_type: DType
](
    ctx: MetalContext,
    scope: Scope,
    frame: DataFrame,
    source: Series,
    plan: RowShiftPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var fill = Scalar[result_type](0)
    var fill_valid = UInt32(0)
    if plan.fill:
        # Use the same strict scalar cast as shift_fills. Evaluating the
        # literal produces one row even for a many-row source.
        var literal = plan.fill.value().cast(DataType.of(result_type))
        try:
            var scalar = frame._select_exprs([literal.alias(source.name())])
            var column = scalar.column(source.name()).numeric[result_type]()
            if column._valid(0):
                fill = column._get(0)
                fill_valid = 1
        except error:
            raise data_fault(String(error))
    var input = _place[dtype](scope, source, zero_copy)
    var rows = input.length
    var bytes = checked_mul(rows, size_of[Scalar[result_type]]() + 1)
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
    )
    var output_values = ctx.enqueue_create_buffer[result_type](rows)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](rows)
    var input_validity = input.validity()
    var bits = (
        input_validity.take() if input_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var values = List[Scalar[result_type]](length=rows, fill=0)
    var valid_bytes = List[UInt8](length=rows, fill=0)
    try:
        ctx.enqueue_function[shift_native[dtype, result_type]](
            input.values(),
            bits,
            output_values,
            output_validity,
            UInt32(rows),
            plan.period,
            Int64(input.value_offset),
            Int64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(plan.difference),
            fill,
            fill_valid,
            UInt32(plan.reverse),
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
    var result: Series
    if plan.relative:
        # The GPU has already checked both validities and the integer
        # subtraction. Preserve the CPU Float64 division, including +/-inf.
        ref original = source._data[Column[Scalar[dtype]]]
        var ratios = List[Float64](length=rows, fill=0)
        for row in range(rows):
            if valid[row]:
                var previous = original._get(row - Int(plan.period))
                ratios[row] = Float64(values[row]) / Float64(previous)
        result = Series(source.name(), Column[Float64](ratios^, valid))
    else:
        result = Series(
            source.name(), Column[Scalar[result_type]](values^, valid)
        )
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
                var source = frame.column(plan.columns[i])
                if plan.relative:
                    source = source.cast(DataType.FLOAT64)
                elif plan.widen:
                    source = source.cast(DataType.INT64)
                empty.append(source.rename(plan.outputs[i]))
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
            comptime for j in range(len(ROW_MOVE_TYPES)):
                comptime D = ROW_MOVE_TYPES[j]
                if source.dtype() == DataType.of(D):
                    if plan.reverse:
                        # Each window is reversed independently. Read windows
                        # back to front so no global row permutation is needed.
                        var info = scope.info()
                        var window = 65536
                        if info[2] >= 0:
                            var per_row = 3 * size_of[Scalar[D]]() + 4
                            window = min(
                                window,
                                max(1, (info[2] - info[0] - 1) // per_row),
                            )
                        var pieces = List[Series]()
                        var end = len(source)
                        while end > 0:
                            var n = min(window, end)
                            var piece = source.slice(end - n, n)
                            pieces.append(
                                _shift_column[D, D](
                                    ctx,
                                    scope,
                                    frame,
                                    piece,
                                    plan,
                                    zero_copy and info[2] < 0,
                                    timings,
                                )
                            )
                            end -= n
                        columns.append(
                            Series._from_chunks(pieces).rename(plan.outputs[i])
                        )
                        continue
                    var shifted: Series
                    if plan.widen:
                        shifted = _shift_column[DType.int32, DType.int64](
                            ctx, scope, frame, source, plan, zero_copy, timings
                        )
                    else:
                        shifted = _shift_column[D, D](
                            ctx, scope, frame, source, plan, zero_copy, timings
                        )
                    columns.append(shifted.rename(plan.outputs[i]))
        var result = DataFrame(columns^, height=plan.rows)
        scope.mark_success()
        return (result^, timings^)
