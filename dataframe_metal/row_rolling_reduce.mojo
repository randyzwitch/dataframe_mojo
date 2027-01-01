"""Fixed-row rolling results from integer prefixes or floating windows."""
from max.gpu.host import DeviceBuffer
from std.memory import bitcast
from std.time import perf_counter_ns
from std.math import sqrt
from std.sys import size_of
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.kernels.binary import _validity_bytes
from .row_selection import gather_row_tickets
from dataframe.window import _narrow_sum
from dataframe.window_weights import window_bounds
from .float_ranges import _bytes as _range_bytes, _run_tile as _range_tile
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
from .accelerator.gpu.cumulative_extrema import (
    load_extreme_rows,
    load_valid_positions,
    finish_fill_positions,
    scan_extreme_tiles,
    apply_extreme_carries,
)
from .accelerator.gpu.rolling_float import rolling_float
from .accelerator.gpu.row_rolling import (
    COUNT_MASK,
    HIGH_INPUT,
    ROW_BLOCK,
    carry_row_tiles,
    cumulative_rows,
    load_row_integer,
    rolling_ranges,
    rolling_moments,
    scan_row_tiles,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_rolling_plan import (
    ROW_INTEGER_TYPES,
    ROW_FLOAT_TYPES,
    RowWindow,
    RowRolling,
    plan_row_rolling,
    row_rolling_frame,
)


# Keep each device output and its matching host readback at or below 1 MiB.
comptime _RESULT_TILE_ROWS = 65_536


def _append_integer_windows[
    D: DType, mean: Bool
](
    words: List[UInt32],
    offset: Int,
    rows: Int,
    mut values: List[Scalar[DType.float64 if mean else D]],
    mut valid: List[Bool],
) raises -> Bool:
    comptime R = DType.float64 if mean else D
    var nulls = False
    for row in range(rows):
        var i = (offset + row) * 4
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


struct _Windows[D: DType](Movable):
    var values: List[Scalar[Self.D]]
    var valid: List[Bool]
    var nulls: Bool

    def __init__(out self, rows: Int):
        self.values = List[Scalar[Self.D]](capacity=rows)
        self.valid = List[Bool](capacity=rows)
        self.nulls = False

    def finish(deinit self, name: String) raises -> Series:
        if self.nulls:
            return Series(
                name.copy(), Column[Scalar[Self.D]](self.values^, self.valid)
            )
        return Series(name.copy(), Column[Scalar[Self.D]](self.values^))


def _rolling_batch[
    D: DType
](
    plan: RowRolling,
    indices: List[Int],
    scope: Scope,
    prefix: DeviceBuffer[DType.uint32],
    output: DeviceBuffer[DType.uint32],
    mut host: List[UInt32],
    rows: Int,
    tile_rows: Int,
    mut results: List[Optional[Series]],
    mut times: HandoffTimings,
) raises:
    var sums = List[_Windows[D]]()
    var means = List[_Windows[DType.float64]]()
    for i in indices:
        if plan.outputs[i].mean:
            means.append(_Windows[DType.float64](rows))
        else:
            sums.append(_Windows[D](rows))
    var ctx = scope.context()
    for first in range(0, rows, tile_rows):
        var length = min(tile_rows, rows - first)
        var started = Int(perf_counter_ns())
        for slot in range(len(indices)):
            ref o = plan.outputs[indices[slot]]
            var after = (o.size + 1) // 2 if o.center else 1
            var destination = output.create_sub_buffer[DType.uint32](
                slot * length * 4, length * 4
            )
            if o.cumulative:
                ctx.enqueue_function[cumulative_rows](
                    prefix,
                    destination,
                    UInt32(rows),
                    UInt32(first),
                    UInt32(length),
                    UInt32(o.reverse),
                    UInt32(o.count),
                    grid_dim=(length + ROW_BLOCK - 1) // ROW_BLOCK,
                    block_dim=ROW_BLOCK,
                )
            else:
                ctx.enqueue_function[rolling_ranges](
                    prefix,
                    destination,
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
        # Disjoint packed ranges stay live through the fence and CPU decode.
        var count = length * len(indices)
        ctx.enqueue_copy(
            host.unsafe_ptr(),
            output.create_sub_buffer[DType.uint32](0, count * 4),
        )
        scope.record_download(count * 16)
        scope.synchronize()
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var m = 0
        var s = 0
        for slot in range(len(indices)):
            if plan.outputs[indices[slot]].mean:
                ref dest = means[m]
                dest.nulls = (
                    _append_integer_windows[D, True](
                        host, slot * length, length, dest.values, dest.valid
                    )
                    or dest.nulls
                )
                m += 1
            else:
                ref dest_sum = sums[s]
                dest_sum.nulls = (
                    _append_integer_windows[D, False](
                        host,
                        slot * length,
                        length,
                        dest_sum.values,
                        dest_sum.valid,
                    )
                    or dest_sum.nulls
                )
                s += 1
        times.finish_ns += Int(perf_counter_ns()) - started
    for i in indices:
        ref o = plan.outputs[i]
        if o.mean:
            results[i] = means.pop(0).finish(o.name)
        else:
            var values = sums.pop(0).finish(o.name)
            if o.count and values.dtype() != DataType.INT64:
                # The count is bounded by Int32.max for this plan.
                values = values.cast(DataType.INT64)
            elif (
                o.cumulative
                and not o.count
                and plan.types[o.field].bit_width() == 32
            ):
                # Unlike a rolling sum, a running sum retains 32-bit width.
                try:
                    values = _narrow_sum(values, plan.types[o.field]).rename(
                        o.name.copy()
                    )
                except error:
                    raise data_fault(String(error))
            results[i] = values^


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
    var indices = List[Int]()
    for i in range(len(plan.outputs)):
        if plan.outputs[i].field == field:
            indices.append(i)
    # One tile per output, at most four MiB of device results per batch.
    # Give a single tile priority when the remaining budget is small.
    var width = min(4, len(indices))
    if memory[2] >= 0:
        width = min(width, max(1, (memory[2] - memory[0]) // (16 * tile_rows)))
    var capacity = tile_rows * width
    var staging = _NativeReservation(
        scope, checked_mul(capacity, 16), owned=checked_mul(capacity, 16)
    )
    var levels = List[DeviceBuffer[DType.uint32]]()
    for count in sizes:
        levels.append(ctx.enqueue_create_buffer[DType.uint32](count * 4))
    var output = ctx.enqueue_create_buffer[DType.uint32](capacity * 4)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var host = List[UInt32](unsafe_uninit_length=capacity * 4)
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
        # Match DataType.sum_type for signed and unsigned 32-bit inputs.
        comptime R = DType.int64 if size_of[Scalar[D]]() <= 4 else D
        for start in range(0, len(indices), width):
            var batch = List[Int]()
            for index in range(start, min(start + width, len(indices))):
                batch.append(indices[index])
            _rolling_batch[R](
                plan,
                batch,
                scope,
                levels[0],
                output,
                host,
                rows,
                tile_rows,
                results,
                times,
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


# A window can first contain a complete second-level node at 16 * 16.
comptime _TREE_WIDTH = 256


def _tree_tile_rows(scope: Scope, rows: Int, size: Int) raises -> Int:
    # For a fixed length, a tile starting at zero maximizes the number
    # of complete nodes at every level. This also gives the exact maximum
    # single-frame reservation, including a frame wider than the source.
    var live, _, budget = scope.info()
    var width = min(rows, _RESULT_TILE_ROWS)
    if budget < 0:
        return width
    _ = scope.check(_range_bytes(0, min(rows, size), 1))
    var lo = 1
    while lo < width:
        var mid = (lo + width + 1) // 2
        if _range_bytes(0, min(rows, size + mid - 1), mid) <= budget - live:
            lo = mid
        else:
            width = mid - 1
    return lo


def _tree_windows(
    source: Series,
    plan: RowRolling,
    index: Int,
    scope: Scope,
    mut times: HandoffTimings,
    mut results: List[Optional[Series]],
) raises:
    ref spec = plan.outputs[index]
    var rows = len(source)
    var width = _tree_tile_rows(scope, rows, spec.size)
    var indices = List[Int]()
    var outputs = List[_Windows[DType.float64]]()
    for i in range(index, len(plan.outputs)):
        ref other = plan.outputs[i]
        if (
            other.field == spec.field
            and other.size == spec.size
            and other.center == spec.center
        ):
            indices.append(i)
            outputs.append(_Windows[DType.float64](rows))
    # Only the output columns grow with the frame. Bounds, partials and
    # input staging are local to a tile, aligned to source positions.
    for first in range(0, rows, width):
        var started = Int(perf_counter_ns())
        var n = min(rows - first, width)
        var begins = List[Int](capacity=n)
        var ends = List[Int](capacity=n)
        for row in range(first, first + n):
            var left, right = window_bounds(
                row, 0, rows, spec.size, spec.center
            )
            begins.append(left)
            ends.append(right)
        var sums = List[Float64](capacity=n)
        var counts = List[Int](capacity=n)
        times.upload_ns += Int(perf_counter_ns()) - started
        _range_tile(
            source,
            begins,
            ends,
            0,
            n,
            begins[0],
            ends[n - 1],
            scope,
            times,
            sums,
            counts,
        )
        started = Int(perf_counter_ns())
        for slot in range(len(indices)):
            ref output = outputs[slot]
            ref request = plan.outputs[indices[slot]]
            for j in range(n):
                var count = counts[j]
                var valid = count > 0 and count >= request.needed
                output.nulls |= not valid
                output.valid.append(valid)
                output.values.append(
                    sums[j] / Float64(count) if request.mean
                    and count else sums[j]
                )
        times.finish_ns += Int(perf_counter_ns()) - started
    var finish = Int(perf_counter_ns())
    for i in indices:
        ref request = plan.outputs[i]
        var value = outputs.pop(0).finish(request.name)
        if not request.mean and source.dtype() != DataType.FLOAT64:
            value = _narrow_sum(value, source.dtype().sum_type()).rename(
                request.name.copy()
            )
        results[i] = value^
    times.finish_ns += Int(perf_counter_ns()) - finish


def _float_tile_rows(scope: Scope, rows: Int, size: Int) raises -> Int:
    # Two 64-bit words per row on both host and device. Reserve for all
    # neighboring input rows even when a particular edge tile clips them.
    var limit = scope.info()[2]
    if limit < 0:
        return _RESULT_TILE_ROWS
    var halo = min(rows, size) - 1
    _ = scope.check(32 * (halo + 2))
    return min(_RESULT_TILE_ROWS, (limit // 32 - halo) // 2)


def _float_windows[
    D: DType
](
    source: Series,
    spec: RowWindow,
    scope: Scope,
    mut times: HandoffTimings,
) raises -> Series:
    var rows = len(source)
    var width = _float_tile_rows(scope, rows, spec.size)
    var after = (spec.size - 1) // 2 if spec.center else 0
    var before = spec.size - 1 - after
    var ctx = scope.context()
    var values = List[Float64](capacity=rows)
    var valid = List[Bool](capacity=rows)
    for first in range(0, rows, width):
        var started = Int(perf_counter_ns())
        var n = min(width, rows - first)
        var base = max(0, first - before)
        var count = min(rows, first + n + after) - base
        var reservation = _NativeReservation(scope, 32 * (count + n))
        var samples = List[UInt64](capacity=2 * count)
        var batch = source.slice(base, count)
        for part in batch.chunks():
            if not len(part):
                continue
            ref data = part._data[Column[Scalar[D]]]
            for i in range(len(data)):
                var present = data._valid(i)
                var x = Float64(data._get(i)) if present else Float64(0)
                samples.append(bitcast[DType.uint64](x))
                samples.append(UInt64(present))
        var host = List[UInt64](unsafe_uninit_length=2 * n)
        var src = ctx.enqueue_create_buffer[DType.uint64](2 * count)
        var out = ctx.enqueue_create_buffer[DType.uint64](2 * n)
        try:
            scope.enqueue_upload(ctx, src, samples.unsafe_ptr())
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[rolling_float](
                src,
                out,
                UInt32(base),
                UInt32(first),
                UInt32(rows),
                UInt32(n),
                UInt32(before),
                UInt32(after),
                grid_dim=(n + 127) // 128,
                block_dim=128,
            )
            scope.record_launches(1)
            scope.enqueue_download(ctx, out, host.unsafe_ptr())
            scope.synchronize()
        except err:
            try:
                scope.synchronize()
            except:
                pass
            _ = (reservation^, samples^, host^, src^, out^)
            raise err^
        _ = (reservation^, samples^, src^, out^)
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for j in range(n):
            var k = Int(host[2 * j + 1])
            var total = bitcast[DType.float64](host[2 * j])
            valid.append(k > 0 and k >= spec.needed)
            values.append(total / Float64(k) if spec.mean and k > 0 else total)
        times.finish_ns += Int(perf_counter_ns()) - started
    var result = Series(spec.name.copy(), Column[Float64](values^, valid))
    if not spec.mean:
        return _narrow_sum(result, source.dtype().sum_type()).rename(
            spec.name.copy()
        )
    return result^


def execute_row_rolling(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal rolling windows require an Apple compilation target")
    else:
        var matched = plan_row_rolling(region)
        if not matched:
            raise Error(
                "Metal unsupported [handoff]: expected native row rolling"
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
        for _ in plan.outputs:
            results.append(None)
        if plan.fill:
            for i in range(len(plan.outputs)):
                ref o = plan.outputs[i]
                results[i] = _fill_series(
                    scope,
                    src.column(o.source),
                    o.name,
                    o.reverse,
                    o.size,
                    times,
                )
        elif not src.height():
            for i in range(len(plan.outputs)):
                ref output = plan.outputs[i]
                if output.field >= 0:
                    var dtype = DataType.FLOAT64 if output.mean else plan.types[
                        output.field
                    ].sum_type()
                    if output.cumulative:
                        dtype = DataType.INT64 if output.count else plan.types[
                            output.field
                        ].cum_sum_type()
                    if output.extreme:
                        dtype = plan.types[output.field]
                    results[i] = Series.full_null(output.name.copy(), dtype, 0)
        if src.height() and not plan.fill:
            for spec in plan.outputs:
                if spec.field >= 0 and plan.types[spec.field].is_float():
                    if spec.size >= _TREE_WIDTH:
                        _ = _tree_tile_rows(scope, src.height(), spec.size)
                    else:
                        _ = _float_tile_rows(scope, src.height(), spec.size)
        for field in range(
            len(plan.fields) if src.height() and not plan.fill else 0
        ):
            comptime for j in range(len(ROW_FLOAT_TYPES)):
                comptime D = ROW_FLOAT_TYPES[j]
                if plan.types[field] == DataType.of(D):
                    for i in range(len(plan.outputs)):
                        ref spec = plan.outputs[i]
                        if spec.field != field or results[i]:
                            continue
                        if spec.size >= _TREE_WIDTH:
                            _tree_windows(
                                src.column(spec.source),
                                plan,
                                i,
                                scope,
                                times,
                                results,
                            )
                        else:
                            results[i] = _float_windows[D](
                                src.column(spec.source), spec, scope, times
                            )
            comptime for k in range(len(ROW_INTEGER_TYPES)):
                comptime D = ROW_INTEGER_TYPES[k]
                if plan.types[field] == DataType.of(D):
                    if plan.outputs[0].extreme:
                        comptime if D == DType.int32 or D == DType.int64:
                            ref spec = plan.outputs[0]
                            results[0] = _scan_cumulative_extreme[D](
                                scope,
                                src.column(spec.source),
                                spec.name,
                                spec.reverse,
                                spec.extreme == 1,
                                zero_copy,
                                times,
                            )
                    else:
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


def _level_sizes(rows: Int) raises -> Tuple[List[Int], Int]:
    var sizes: List[Int] = [rows]
    var words = rows
    while True:
        var count = (sizes[len(sizes) - 1] + ROW_BLOCK - 1) // ROW_BLOCK
        sizes.append(count)
        words = checked_add(words, count)
        if count == 1:
            break
    return (sizes^, words)


def _scan_levels[
    D: DType
](
    scope: Scope, levels: List[DeviceBuffer[D]], sizes: List[Int], minimum: Bool
) raises:
    var ctx = scope.context()
    # Recursively scan tile totals, then distribute the previous
    # tile's inclusive result. Work across levels is linear in rows.
    for level in range(len(levels) - 1):
        ctx.enqueue_function[scan_extreme_tiles[D]](
            levels[level],
            levels[level + 1],
            UInt32(sizes[level]),
            UInt32(minimum),
            grid_dim=sizes[level + 1],
            block_dim=ROW_BLOCK,
        )
        scope.record_launches(1)
    for step in range(len(levels) - 2):
        var level = len(levels) - 3 - step
        ctx.enqueue_function[apply_extreme_carries[D]](
            levels[level],
            levels[level + 1],
            UInt32(sizes[level]),
            UInt32(minimum),
            grid_dim=sizes[level + 1],
            block_dim=ROW_BLOCK,
        )
        scope.record_launches(1)


def _fill_series(
    scope: Scope,
    source: Series,
    name: String,
    reverse: Bool,
    limit: Int,
    mut times: HandoffTimings,
) raises -> Series:
    var rows = len(source)
    if not rows:
        return source.rename(name)
    var started = Int(perf_counter_ns())
    var sizes, words = _level_sizes(rows)
    var count = (rows + 7) // 8
    var owned = checked_add(count, checked_mul(words, 4))
    var staging = checked_add(count, checked_mul(rows, 4))
    var reservation = _NativeReservation(
        scope, checked_add(owned, staging), owned=owned, staging=staging
    )
    var ctx = scope.context()
    var levels = List[DeviceBuffer[DType.uint32]]()
    for length in sizes:
        levels.append(ctx.enqueue_create_buffer[DType.uint32](length))
    # Only transfer the packed validity. Values (including UTF-8 buffers
    # and binary64 payloads) stay on the host through the final gather.
    var bitmap = _validity_bytes(source, rows)
    var bits = ctx.enqueue_create_buffer[DType.uint8](count)
    var tickets = List[UInt32](unsafe_uninit_length=rows)
    try:
        ctx.enqueue_copy(bits, bitmap.unsafe_ptr())
        scope.record_upload(count)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[load_valid_positions](
            bits,
            levels[0],
            UInt32(rows),
            UInt32(reverse),
            grid_dim=sizes[1],
            block_dim=ROW_BLOCK,
        )
        scope.record_launches(1)
        _scan_levels[DType.uint32](scope, levels, sizes, False)
        var bound = rows if limit < 0 else min(limit, rows)
        ctx.enqueue_function[finish_fill_positions](
            levels[0],
            UInt32(rows),
            UInt32(reverse),
            UInt32(bound),
            grid_dim=sizes[1],
            block_dim=ROW_BLOCK,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(tickets.unsafe_ptr(), levels[0])
        scope.synchronize()
        scope.record_download(rows * 4)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (bitmap^, bits^, tickets^, levels^, reservation^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    if reverse:
        tickets.reverse()
    var result = gather_row_tickets(
        DataFrame([source.rename(name)]), tickets, False
    )
    _ = (bitmap^, bits^, levels^, reservation^)
    times.finish_ns += Int(perf_counter_ns()) - started
    return result.column(name)


def _scan_cumulative_extreme[
    D: DType
](
    scope: Scope,
    source: Series,
    output_name: String,
    reverse: Bool,
    minimum: Bool,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var rows = len(source)
    var started = Int(perf_counter_ns())
    var sizes, words = _level_sizes(rows)
    var owned = checked_add(checked_mul(words, size_of[Scalar[D]]()), 1)
    var staging = checked_mul(rows, size_of[Scalar[D]]())
    var reservation = _NativeReservation(
        scope, checked_add(owned, staging), owned=owned, staging=staging
    )
    var ctx = scope.context()
    var chunks = _place_chunks[D](scope, source, zero_copy, coalesce=True)
    var levels = List[DeviceBuffer[D]]()
    for count in sizes:
        levels.append(ctx.enqueue_create_buffer[D](count))
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var host = List[Scalar[D]](unsafe_uninit_length=rows)
    times.upload_ns += Int(perf_counter_ns()) - started
    try:
        started = Int(perf_counter_ns())
        var base = 0
        for chunk in chunks:
            if not chunk.length:
                continue
            var bits = chunk.validity()
            var bitmap = bits.value().copy() if bits else empty.copy()
            ctx.enqueue_function[load_extreme_rows[D]](
                chunk.values(),
                bitmap,
                levels[0],
                UInt32(chunk.length),
                UInt32(base),
                UInt64(chunk.value_offset),
                UInt64(chunk.validity_bit_offset),
                UInt32(chunk.has_validity()),
                UInt32(rows),
                UInt32(reverse),
                UInt32(minimum),
                grid_dim=(chunk.length + ROW_BLOCK - 1) // ROW_BLOCK,
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
            base += chunk.length
        if base != rows:
            raise Error("Metal extrema spans do not cover the frame")
        _scan_levels[D](scope, levels, sizes, minimum)
        ctx.enqueue_copy(host.unsafe_ptr(), levels[0])
        scope.synchronize()
        scope.record_download(staging)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (host^, levels^, chunks^, empty^, reservation^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    if reverse:
        host.reverse()
    var valid = List[Bool](capacity=rows)
    for part in source.chunks():
        if not len(part):
            continue
        ref column = part._data[Column[Scalar[D]]]
        for row in range(len(part)):
            valid.append(column.is_valid(row))
    var result = Series(output_name.copy(), Column[Scalar[D]](host^, valid))
    _ = (levels^, chunks^, empty^, reservation^)
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^
