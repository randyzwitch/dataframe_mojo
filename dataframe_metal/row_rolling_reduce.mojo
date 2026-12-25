"""Fixed-row rolling results from one shared integer prefix per input."""
from max.gpu.host import DeviceBuffer
from std.memory import bitcast
from std.time import perf_counter_ns
from std.math import sqrt
from std.sys import size_of
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.faults import data_fault
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import (
    HandoffTimings,
    _place,
    _place_chunks,
)
from .accelerator.gpu.row_rolling import (
    COUNT_MASK,
    HIGH_INPUT,
    ROW_BLOCK,
    carry_row_tiles,
    load_row_integer,
    rolling_ranges,
    rolling_moments,
    scan_row_tiles,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_rolling_plan import (
    ROW_INTEGER_TYPES,
    RowRolling,
    RowWindow,
    plan_row_rolling,
    row_rolling_frame,
)


# Keep each device output and its matching host readback at or below 1 MiB.
comptime _RESULT_TILE_ROWS = 65_536


def _append_integer_windows[
    D: DType, mean: Bool
](
    words: List[UInt32],
    rows: Int,
    mut values: List[Scalar[DType.float64 if mean else D]],
    mut valid: List[Bool],
) raises -> Bool:
    comptime R = DType.float64 if mean else D
    var nulls = False
    for row in range(rows):
        var i = row * 4
        var flags = words[i + 3]
        comptime if mean:
            if flags & HIGH_INPUT:
                raise data_fault("uint64 window sum overflow")
        var count = flags & COUNT_MASK
        valid.append(count != 0)
        if count == 0:
            values.append(0)
            nulls = True
            continue
        var high = bitcast[DType.int32](words[i + 2]).cast[DType.int128]()
        var low = UInt64(words[i]) | (UInt64(words[i + 1]) << 32)
        var total = (high << 64) | low.cast[DType.int128]()
        comptime if mean:
            # Identical order to CPU _sliding_int_frames: round the Int128
            # total to binary64 once, then divide by the binary64 count.
            values.append(
                (total.cast[DType.float64]() / Float64(count)).cast[R]()
            )
        else:
            if (
                total < Scalar[D].min.cast[DType.int128]()
                or total > Scalar[D].max.cast[DType.int128]()
            ):
                comptime if D == DType.int64:
                    raise data_fault("Int64 expression sum overflow")
                elif D == DType.uint64:
                    raise data_fault("uint64 expression sum overflow")
                else:
                    raise data_fault(
                        DataType.of(D).name() + " window sum overflow"
                    )
            values.append(total.cast[R]())
    return nulls


def _rolling_output[
    D: DType, mean: Bool
](
    o: RowWindow,
    scope: Scope,
    prefix: DeviceBuffer[DType.uint32],
    output: DeviceBuffer[DType.uint32],
    mut host: List[UInt32],
    rows: Int,
    tile_rows: Int,
    mut times: HandoffTimings,
) raises -> Series:
    comptime R = DType.float64 if mean else D
    var values = List[Scalar[R]](capacity=rows)
    var valid = List[Bool](capacity=rows)
    var nulls = False
    var after = (o.size + 1) // 2 if o.center else 1
    var ctx = scope.context()
    for first in range(0, rows, tile_rows):
        var length = min(tile_rows, rows - first)
        var started = Int(perf_counter_ns())
        ctx.enqueue_function[rolling_ranges](
            prefix,
            output,
            UInt32(rows),
            UInt32(first),
            UInt32(length),
            UInt32(o.size - after),
            UInt32(after),
            UInt32(o.needed),
            grid_dim=(length + ROW_BLOCK - 1) // ROW_BLOCK,
            block_dim=ROW_BLOCK,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(
            host.unsafe_ptr(),
            output.create_sub_buffer[DType.uint32](0, length * 4),
        )
        scope.record_download(length * 16)
        scope.synchronize()
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        nulls = (
            _append_integer_windows[D, mean](host, length, values, valid)
            or nulls
        )
        times.finish_ns += Int(perf_counter_ns()) - started
    if nulls:
        return Series(o.name.copy(), Column[Scalar[R]](values^, valid))
    return Series(o.name.copy(), Column[Scalar[R]](values^))


def _scan_field[
    D: DType
](
    frame: DataFrame,
    plan: RowRolling,
    field: Int,
    scope: Scope,
    zero_copy: Bool,
    mut results: List[Optional[Series]],
    mut times: HandoffTimings,
) raises:
    var rows = frame.height()
    var sizes: List[Int] = [rows]
    # One array per scan level, including the otherwise unused root total.
    while True:
        var count = (sizes[len(sizes) - 1] + ROW_BLOCK - 1) // ROW_BLOCK
        sizes.append(count)
        if count == 1:
            break
    var words = 0
    for count in sizes:
        words = checked_add(words, checked_mul(count, 4))
    var reserved_bytes = checked_add(checked_mul(words, 4), 1)
    var reservation = _NativeReservation(
        scope, reserved_bytes, owned=reserved_bytes
    )
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var src = frame.column(plan.fields[field])
    var chunks = _place_chunks[D](scope, src, zero_copy, coalesce=True)
    # Size the reusable tile after charging the prefix and native inputs.
    var tile_rows = min(rows, _RESULT_TILE_ROWS)
    var memory = scope.info()
    if memory[2] >= 0:
        tile_rows = min(tile_rows, max(1, (memory[2] - memory[0]) // 16))
    var staging = _NativeReservation(
        scope, checked_mul(tile_rows, 16), owned=checked_mul(tile_rows, 16)
    )
    var levels = List[DeviceBuffer[DType.uint32]]()
    for count in sizes:
        levels.append(ctx.enqueue_create_buffer[DType.uint32](count * 4))
    var output = ctx.enqueue_create_buffer[DType.uint32](tile_rows * 4)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var host = List[UInt32](unsafe_uninit_length=tile_rows * 4)
    times.upload_ns += Int(perf_counter_ns()) - started
    try:
        started = Int(perf_counter_ns())
        var base = 0
        for chunk in chunks:
            if not chunk.length:
                continue
            var bits = chunk.validity()
            var bitmap = bits.value().copy() if bits else empty.copy()
            ctx.enqueue_function[load_row_integer[D]](
                chunk.values(),
                bitmap,
                levels[0],
                UInt32(chunk.length),
                UInt32(base),
                UInt64(chunk.value_offset),
                UInt64(chunk.validity_bit_offset),
                UInt32(chunk.has_validity()),
                grid_dim=(chunk.length + ROW_BLOCK - 1) // ROW_BLOCK,
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
            base += chunk.length
        if base != rows:
            raise Error("Metal rolling input spans do not cover the frame")
        for level in range(len(levels) - 1):
            ctx.enqueue_function[scan_row_tiles](
                levels[level],
                levels[level + 1],
                UInt32(sizes[level]),
                grid_dim=sizes[level + 1],
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
        # The top scanned level already holds global prefixes. Propagate its
        # carries back down to obtain exact full-column prefixes at level zero.
        for step in range(len(levels) - 2):
            var level = len(levels) - 3 - step
            ctx.enqueue_function[carry_row_tiles](
                levels[level],
                levels[level + 1],
                UInt32(sizes[level]),
                grid_dim=sizes[level + 1],
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
        times.kernel_ns += Int(perf_counter_ns()) - started
        for i in range(len(plan.outputs)):
            ref o = plan.outputs[i]
            if o.field != field:
                continue
            if o.mean:
                results[i] = _rolling_output[DType.int64, True](
                    o, scope, levels[0], output, host, rows, tile_rows, times
                )
            else:
                # The rolling sum's type (`DataType.sum_type`): Int64 for
                # integers of up to 32 bits.
                comptime R = DType.int64 if size_of[Scalar[D]]() <= 4 else D
                results[i] = _rolling_output[R, False](
                    o, scope, levels[0], output, host, rows, tile_rows, times
                )
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            host^,
            levels^,
            chunks^,
            output^,
            empty^,
            src^,
            reservation^,
            staging^,
        )
        raise error^
    _ = (host^, levels^, chunks^, output^, empty^, src^, reservation^, staging^)


def _execute_row_moment(
    region: LazyFrame, plan: RowRolling, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    ref o = plan.outputs[0]
    var frame = row_rolling_frame(region)
    var source = frame.column(o.source)
    var rows = len(source)
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var times = HandoffTimings()
    if rows == 0:
        return (
            DataFrame([Series.full_null(o.name.copy(), DataType.FLOAT64, 0)]),
            times^,
        )
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var input = _place[DType.int32](scope, source, zero_copy)
    var bits = input.validity()
    var dummy = _NativeReservation(scope, 1, owned=1)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var validity = bits.take() if bits else empty.copy()
    times.upload_ns = Int(perf_counter_ns()) - started
    var memory = scope.info()
    # Six words per lane on the device and in the download buffer.
    var tile = min(rows, (1024 * 1024) // 24)
    if memory[2] >= 0:
        _ = scope.check(48)
        tile = min(tile, (memory[2] - memory[0]) // 48)
    var values = List[Float64](length=rows, fill=0)
    var valid = List[Bool](length=rows, fill=False)
    var after = (o.size + 1) // 2 if o.center else 1
    for first in range(0, rows, tile):
        var size = min(rows - first, tile)
        var bytes = size * 24
        var reservation = _NativeReservation(
            scope, bytes * 2, owned=bytes, staging=bytes
        )
        var output = ctx.enqueue_create_buffer[DType.uint32](size * 6)
        var words = List[UInt32](unsafe_uninit_length=size * 6)
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[rolling_moments](
                input.values(),
                validity,
                UInt32(rows),
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(o.size - after),
                UInt32(after),
                UInt32(o.needed),
                UInt32(o.ddof),
                UInt32(first),
                UInt32(size),
                output,
                grid_dim=(size + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, words.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                input^,
                output^,
                words^,
                validity^,
                empty^,
                dummy^,
                reservation^,
            )
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for lane in range(size):
            var at = lane * 6
            var count = Int128(words[at + 5])
            if count > 0:
                var total_bits = UInt64(words[at]) | (
                    UInt64(words[at + 1]) << 32
                )
                var total = Int128(bitcast[DType.int64](total_bits))
                var squares_low = UInt64(words[at + 2]) | (
                    UInt64(words[at + 3]) << 32
                )
                var squares = (Int128(words[at + 4]) << 64) | Int128(
                    squares_low
                )
                var numerator = count * squares - total * total
                var denominator = count * (count - Int128(o.ddof))
                var variance = (
                    numerator.cast[DType.float64]()
                    / denominator.cast[DType.float64]()
                )
                values[first + lane] = sqrt(variance) if o.std else variance
                valid[first + lane] = True
        _ = (output^, words^, reservation^)
        times.finish_ns += Int(perf_counter_ns()) - started
    _ = (input^, validity^, dummy^, empty^)
    var result = DataFrame(
        [Series(o.name.copy(), Column[Float64](values^, valid))]
    )
    scope.mark_success()
    return (result^, times^)


def execute_row_rolling(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal rolling windows require an Apple compilation target")
    else:
        var matched = plan_row_rolling(region)
        if not matched:
            raise Error(
                "Metal unsupported [handoff]: expected native integer row rolling"
            )
        var plan = matched.take()
        if len(plan.outputs) == 1 and plan.outputs[0].moment:
            return _execute_row_moment(region, plan, zero_copy)
        var src = row_rolling_frame(region)
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        if src.height():
            _ = scope.context()
        var times = HandoffTimings()
        times.context_ns = Int(perf_counter_ns()) - started
        var results = List[Optional[Series]]()
        for o in plan.outputs:
            results.append(None)
        if not src.height():
            for i in range(len(plan.outputs)):
                ref output = plan.outputs[i]
                if output.field >= 0:
                    var dtype = DataType.FLOAT64 if output.mean else plan.types[
                        output.field
                    ].sum_type()
                    results[i] = Series.full_null(output.name.copy(), dtype, 0)
        for field in range(len(plan.fields) if src.height() else 0):
            comptime for k in range(len(ROW_INTEGER_TYPES)):
                comptime D = ROW_INTEGER_TYPES[k]
                if plan.types[field] == DataType.of(D):
                    _scan_field[D](
                        src, plan, field, scope, zero_copy, results, times
                    )
        started = Int(perf_counter_ns())
        var cols = src._columns.copy() if plan.with_columns else List[Series]()
        var names = src.columns()
        for i in range(len(plan.outputs)):
            ref o = plan.outputs[i]
            var column = (
                src.column(o.source).rename(o.name.copy()) if o.field
                < 0 else results[i].take()
            )
            if plan.with_columns and o.name in names:
                cols[names.index(o.name)] = column^
            else:
                cols.append(column^)
        var out = DataFrame(cols^)
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (out^, times^)
