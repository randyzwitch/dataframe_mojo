"""Shift numeric values and validity on Metal, returning result-sized columns."""
from std.time import perf_counter_ns
from std.sys import size_of
from .accelerator.gpu.target import MetalContext
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from max.gpu.host import DeviceBuffer
from .accelerator.gpu.row_selection import TICKET_BLOCK, scan_ticket_counts
from .accelerator.gpu.row_shift import (
    MAX_SKIP_ROWS,
    shift_native,
    shift_valid_int32,
    index_valid_rows,
    shift_indexed,
)
from .accelerator.gpu.row_shift_utf8 import shift_utf8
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
    var indexed = (
        plan.skip_nulls
        and input.has_validity()
        and (rows > MAX_SKIP_ROWS or dtype != DType.int32)
    )
    var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
    var extra = checked_mul(rows + blocks + 2, 4) if indexed else 0
    var scratch = List[DeviceBuffer[DType.uint32]]()
    var reservation = _NativeReservation(
        scope,
        checked_add(checked_mul(bytes, 2) + 1, extra),
        owned=bytes + 1 + extra,
        staging=bytes,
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
        if indexed:
            comptime if dtype == result_type and (
                dtype == DType.int32
                or dtype == DType.int64
                or dtype == DType.float32
            ):
                scratch.append(
                    ctx.enqueue_create_buffer[DType.uint32](blocks + 2)
                )
                scratch.append(ctx.enqueue_create_buffer[DType.uint32](rows))
                ctx.enqueue_function[index_valid_rows[False]](
                    bits,
                    scratch[0],
                    scratch[1],
                    UInt32(rows),
                    Int64(input.validity_bit_offset),
                    UInt32(input.has_validity()),
                    grid_dim=blocks,
                    block_dim=TICKET_BLOCK,
                )
                scope.record_launches(1)
                ctx.enqueue_function[scan_ticket_counts](
                    scratch[0],
                    UInt32(rows),
                    grid_dim=1,
                    block_dim=TICKET_BLOCK,
                )
                scope.record_launches(1)
                ctx.enqueue_function[index_valid_rows[True]](
                    bits,
                    scratch[0],
                    scratch[1],
                    UInt32(rows),
                    Int64(input.validity_bit_offset),
                    UInt32(input.has_validity()),
                    grid_dim=blocks,
                    block_dim=TICKET_BLOCK,
                )
                scope.record_launches(1)
                ctx.enqueue_function[shift_indexed[dtype]](
                    input.values(),
                    bits,
                    output_values,
                    output_validity,
                    scratch[0],
                    scratch[1],
                    UInt32(rows),
                    plan.period,
                    Int64(input.value_offset),
                    Int64(input.validity_bit_offset),
                    UInt32(input.has_validity()),
                    grid_dim=blocks,
                    block_dim=TICKET_BLOCK,
                )
            else:
                raise Error("Unsupported Metal shift dtype")
        elif plan.skip_nulls and input.has_validity():
            comptime if dtype == DType.int32 and result_type == DType.int32:
                ctx.enqueue_function[shift_valid_int32](
                    input.values(),
                    bits,
                    output_values,
                    output_validity,
                    UInt32(rows),
                    plan.period,
                    Int64(input.value_offset),
                    Int64(input.validity_bit_offset),
                    UInt32(input.has_validity()),
                    grid_dim=1,
                    block_dim=256,
                )
            else:
                raise Error("Metal null-skipping shift requires Int32")
        else:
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
            scratch^,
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
        scratch^,
        input^,
        output_values^,
        output_validity^,
        bits^,
        valid_bytes^,
        reservation^,
    )
    timings.finish_ns += Int(perf_counter_ns()) - started
    return result^


def _shift_string_column(
    ctx: MetalContext,
    scope: Scope,
    source: Series,
    plan: RowShiftPlan,
    mut timings: HandoffTimings,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("String shifts require Metal")
    else:
        ref column = source._data[StringColumn]
        var rows = len(source)
        var row_offset = column.validity_offset()
        var source_offsets = column.unsafe_offsets().unsafe_offset(row_offset)
        var first = Int(source_offsets[])
        var last = Int(source_offsets[unsafe_offset=rows])
        if first < 0 or last < first or last > len(column._bytes):
            raise Error("Invalid string shift input offsets")
        var input_bytes = last - first
        var has_validity = len(column._bits) > 0
        var bit_offset = row_offset % 8
        var bitmap_bytes = (bit_offset + rows + 7) // 8 if has_validity else 0
        var literal = plan.string_fill.as_bytes()
        var starts = List[Int64](capacity=rows + 1)
        var ends = List[Int64](capacity=rows + 1)
        starts.append(0)
        ends.append(0)
        var valid = List[Bool](length=rows, fill=False)
        var total = 0
        var any_null = False
        for output_row in range(rows):
            var source_row = output_row - Int(plan.period)
            var size = len(literal)
            var is_valid = True
            if source_row >= 0 and source_row < rows:
                is_valid = column._valid(source_row)
                size = Int(
                    source_offsets[unsafe_offset=source_row + 1]
                    - source_offsets[unsafe_offset=source_row]
                ) if is_valid else 0
            if size < 0 or total > plan.output_bytes - size:
                raise Error("Invalid string shift output size")
            total += size
            valid[output_row] = is_valid
            any_null = any_null or not is_valid
            ends.append(Int64(total))
            starts.append(
                source_offsets[unsafe_offset=output_row + 1] - Int64(first)
            )
        if total != plan.output_bytes:
            raise Error("String shift output size changed after planning")
        var output_offsets_bytes = checked_mul(rows + 1, 8)
        var output_size = max(1, total)
        var input_size = max(1, input_bytes)
        var bitmap_size = max(1, bitmap_bytes)
        var literal_size = max(1, len(literal))
        var owned = checked_add(
            checked_mul(output_offsets_bytes, 2),
            checked_add(
                input_size,
                checked_add(
                    bitmap_size,
                    checked_add(literal_size, output_size),
                ),
            ),
        )
        var staging = checked_add(
            checked_add(output_size, checked_mul(output_offsets_bytes, 2)),
            rows + (rows + 7) // 8,
        )
        var reservation = _NativeReservation(
            scope, checked_add(owned, staging), owned=owned, staging=staging
        )
        var input_starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var output_starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var input_data = ctx.enqueue_create_buffer[DType.uint8](input_size)
        var input_bits = ctx.enqueue_create_buffer[DType.uint8](bitmap_size)
        var literal_buffer = ctx.enqueue_create_buffer[DType.uint8](
            literal_size
        )
        var output_data = ctx.enqueue_create_buffer[DType.uint8](output_size)
        var host_bytes = List[UInt8](length=total, fill=0)
        var started = Int(perf_counter_ns())
        try:
            ctx.enqueue_copy(input_starts, starts.unsafe_ptr())
            ctx.enqueue_copy(output_starts, ends.unsafe_ptr())
            if input_bytes:
                ctx.enqueue_copy(
                    input_data, column.unsafe_bytes().unsafe_offset(first)
                )
            if bitmap_bytes:
                ctx.enqueue_copy(
                    input_bits,
                    column.unsafe_validity().unsafe_offset(row_offset // 8),
                )
            if len(literal):
                ctx.enqueue_copy(literal_buffer, literal.unsafe_ptr())
            scope.record_upload(
                checked_add(
                    checked_mul(output_offsets_bytes, 2),
                    checked_add(
                        input_bytes, checked_add(bitmap_bytes, len(literal))
                    ),
                )
            )
            timings.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[shift_utf8](
                input_starts,
                input_data,
                input_bits,
                literal_buffer,
                output_starts,
                UInt32(rows),
                UInt32(bit_offset),
                UInt32(has_validity),
                UInt32(len(literal)),
                plan.period,
                Int64(input_bytes),
                Int64(total),
                output_data,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            if total:
                scope.enqueue_download(
                    ctx, output_data, host_bytes.unsafe_ptr()
                )
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                input_starts^,
                output_starts^,
                input_data^,
                input_bits^,
                literal_buffer^,
                output_data^,
                host_bytes^,
                starts^,
                ends^,
                valid^,
                literal^,
                reservation^,
            )
            raise error^
        timings.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var bits = List[UInt8]()
        if any_null:
            bits = List[UInt8](length=(rows + 7) // 8, fill=0)
            for row in range(rows):
                if valid[row]:
                    bits[row // 8] |= UInt8(1) << UInt8(row % 8)
        var result = Series(
            source.name(),
            StringColumn(
                bytes=host_bytes^, offsets=ends^, bits=bits^, length=rows
            ),
        )
        _ = (
            input_starts^,
            output_starts^,
            input_data^,
            input_bits^,
            literal_buffer^,
            output_data^,
            starts^,
            valid^,
            literal^,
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
            if plan.text_fill:
                columns.append(
                    _shift_string_column(
                        ctx, scope, source, plan, timings
                    ).rename(plan.outputs[i])
                )
                continue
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
