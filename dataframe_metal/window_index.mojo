"""Build one wavelet matrix on Metal for all overlapping native windows."""
from std.memory import bitcast
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from dataframe import Column, DataType, Series
from dataframe.kernels.sampling import SplitMix64
from .general_sort_plan import SORT_DTYPES, SortField
from .general_sort_reduce import (
    _SortInputs,
    _encode_field,
    _encode_packed_field,
)
from dataframe.window_quantile import (
    _positions,
    _method_code,
    _join,
    rank_method_code,
)
from .accelerator.gpu.query_scope import Scope, checked_mul
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.row_selection import TICKET_BLOCK, scan_ticket_counts
from .accelerator.gpu.window_index import (
    INDEX_LEVELS,
    ORDINAL_NULLS,
    window_ordinals,
    INDEX_DENSE,
    clock_bounds,
    dense_codes,
    dense_events,
    partition_window_keys,
    read_window_order,
)
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumn
from .ticket_sort import sort_tickets
from .rolling_extrema_plan import RollingExtremaPlan


def encode_window_keys(
    scope: Scope,
    source: Series,
    mut owners: _SortInputs,
    codes: DeviceBuffer[DType.uint64],
    empty: DeviceBuffer[DType.uint8],
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises:
    """Encode ascending native comparison keys, retaining the input owners."""
    var ctx = scope.context()
    var dtype = source.dtype().physical()
    var plane = dtype.bit_width() >= 64
    var field = SortField(source.name(), dtype, False, True, plane, 0)
    if dtype == DataType.BOOL:
        _encode_packed_field[DType.uint64](
            ctx,
            scope,
            source,
            field,
            owners,
            codes,
            zero_copy,
            timings,
        )
    else:
        var physical = source.with_dtype(dtype)
        comptime for i in range(len(SORT_DTYPES)):
            comptime D = SORT_DTYPES[i]
            if dtype == DataType.of(D):
                _encode_field[D, DType.uint64](
                    scope,
                    ctx,
                    physical,
                    field,
                    owners,
                    codes,
                    empty,
                    zero_copy,
                    timings,
                )


def _ordered_keys(
    scope: Scope,
    source: Series,
    zero_copy: Bool,
    ties: Bool,
    empty: DeviceBuffer[DType.uint8],
    values: DeviceBuffer[DType.int32],
    mut timings: HandoffTimings,
) raises -> DeviceBuffer[DType.uint32]:
    # Reuse the exact sort planes for the physical keys. Decimal scales
    # and time units are uniform within a column. Their signed storage
    # gives the logical order without converting through a floating type.
    var ctx = scope.context()
    var n = len(source)
    var dtype = source.dtype().physical()
    var plane = dtype.bit_width() >= 64
    var planes = 1 + Int(plane) + Int(dtype.bit_width() == 128)
    # The caller reserves the retained permutation and ordinal column.
    var scratch = checked_mul(n, 8 * planes + 4)
    var hold = _NativeReservation(scope, scratch, owned=scratch)
    var codes = ctx.enqueue_create_buffer[DType.uint64](n * planes)
    var first = ctx.enqueue_create_buffer[DType.uint32](n)
    var second = ctx.enqueue_create_buffer[DType.uint32](n)
    var owners = _SortInputs()
    var order: DeviceBuffer[DType.uint32]
    try:
        encode_window_keys(
            scope, source, owners, codes, empty, zero_copy, timings
        )
        var started = Int(perf_counter_ns())
        order = sort_tickets(ctx, scope, codes, n, planes, n, first, second)
        ctx.enqueue_function[window_ordinals](
            codes,
            order,
            UInt32(n),
            UInt32(n - source.null_count()),
            UInt32(planes),
            UInt32(ties),
            values,
            grid_dim=(n + TICKET_BLOCK - 1) // TICKET_BLOCK,
            block_dim=TICKET_BLOCK,
        )
        scope.record_launches()
        # Retire the encoded spans and one sort buffer before indexing.
        scope.synchronize()
        timings.kernel_ns += Int(perf_counter_ns()) - started
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (owners^, first^, second^, codes^, hold^)
        raise error^
    _ = (owners^, first^, second^, codes^, hold^)
    return order^


def _selected_quantiles[
    D: DType, narrow: Bool
](
    source: Series,
    plan: RollingExtremaPlan,
    host: List[UInt32],
    method: Int,
) raises -> Series:
    var n = len(host) // 3
    var source_rows = len(source)
    var valid = List[Bool](length=n, fill=False)
    var out_values = List[Scalar[D]](length=n, fill=Scalar[D](0))
    ref values = source._data[Column[Scalar[D]]]
    for i in range(n):
        var count = Int(host[3 * i])
        if not count:
            continue
        var a = Int(host[3 * i + 1])
        var b = Int(host[3 * i + 2])
        if (
            count > min(source_rows, plan.width)
            or count < plan.needed
            or a >= source_rows
            or b >= source_rows
            or not values._valid(a)
            or not values._valid(b)
        ):
            raise Error("Invalid Metal rolling quantile ticket")
        var pair = _positions(count, plan.quantile, method)
        var low = values._get(a)
        if pair[1] > pair[0]:
            low = _join[D, narrow](low, values._get(b), pair[2], method)
        valid[i] = True
        out_values[i] = low
    var result = Series(plan.output, Column[Scalar[D]](out_values^, valid))
    comptime if D == DType.int128:
        return result.with_dtype(source.dtype()).cast(plan.dtype)
    elif narrow:
        return result.cast(DataType.FLOAT32)
    else:
        return result^


def _finish_quantiles(
    source: Series,
    plan: RollingExtremaPlan,
    host: List[UInt32],
    method: Int,
) raises -> Series:
    var column = source.rechunk()
    if plan.dtype.is_decimal():
        return _selected_quantiles[DType.int128, False](
            column._decimal128(), plan, host, method
        )
    var floats = column.cast(DataType.FLOAT64)
    if plan.dtype == DataType.FLOAT32:
        return _selected_quantiles[DType.float64, True](
            floats, plan, host, method
        )
    return _selected_quantiles[DType.float64, False](floats, plan, host, method)


def indexed_window(
    scope: Scope,
    source: Series,
    plan: RollingExtremaPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    *,
    clock: Optional[NativeColumn[DType.int64]] = None,
    shift: Int64 = 0,
    closed_left: Bool = False,
    closed_right: Bool = True,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var rows = len(source)
    var ordinal = source.dtype() != DataType.INT32
    var indexed = 3 * rows if plan.rank == "dense" else rows
    var blocks = (indexed + TICKET_BLOCK - 1) // TICKET_BLOCK
    var output_blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
    var words = (indexed + 31) // 32
    var directory_size = checked_mul(INDEX_LEVELS, 2 * words + 1)
    var lookup = min(rows, plan.width) + 1 if plan.method else 1
    # Width zero in the device kernels selects explicit clock bounds.
    # Fixed windows can reuse the rank table as an unused buffer argument.
    var width = UInt32(0 if clock else plan.width)
    var extra = 2 * rows if clock else 0
    var device = 1 + checked_mul(
        4, 3 * rows + 2 * indexed + blocks + 2 + directory_size + lookup + extra
    )
    if ordinal:
        device += checked_mul(8, rows)
    var staging = checked_mul(4, 3 * rows + lookup)
    var hold = _NativeReservation(
        scope, device + staging, owned=device, staging=staging
    )
    var picks = List[UInt32](length=lookup, fill=0)
    var rank = UInt32(0)
    var method = 0
    if plan.rank:
        rank = UInt32(rank_method_code(plan.rank) + 1)
    else:
        method = _method_code(plan.method)
        for count in range(1, lookup):
            picks[count] = UInt32(_positions(count, plan.quantile, method)[0])
    var positions = ctx.enqueue_create_buffer[DType.uint32](lookup)
    var bounds = ctx.enqueue_create_buffer[DType.uint32](
        extra
    ) if clock else positions.copy()
    var directory = ctx.enqueue_create_buffer[DType.uint32](directory_size)
    var current = ctx.enqueue_create_buffer[DType.uint32](indexed)
    var next_keys = ctx.enqueue_create_buffer[DType.uint32](indexed)
    var counts = ctx.enqueue_create_buffer[DType.uint32](blocks + 2)
    var result = ctx.enqueue_create_buffer[DType.uint32](3 * rows)
    var host = List[UInt32](length=3 * rows, fill=0)
    var input = Optional[NativeColumn[DType.int32]]()
    var values: DeviceBuffer[DType.int32]
    var order = positions.copy()
    var bits = ctx.enqueue_create_buffer[DType.uint8](1)
    var value_offset = UInt64(0)
    var bit_offset = UInt64(0)
    var nullable = ORDINAL_NULLS
    if ordinal:
        values = ctx.enqueue_create_buffer[DType.int32](rows)
        timings.upload_ns += Int(perf_counter_ns()) - started
        order = _ordered_keys(
            scope, source, zero_copy, Bool(rank), bits, values, timings
        )
        started = Int(perf_counter_ns())
    else:
        input = _place[DType.int32](scope, source, zero_copy)
        ref placed = input.value()
        values = placed.values()
        var validity = placed.validity()
        if validity:
            bits = validity.take()
        value_offset = UInt64(placed.value_offset)
        bit_offset = UInt64(placed.validity_bit_offset)
        nullable = UInt32(placed.has_validity())
    try:
        scope.enqueue_upload(ctx, positions, picks.unsafe_ptr())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if clock:
            ref ticks = clock.value()
            ctx.enqueue_function[clock_bounds](
                ticks.values(),
                UInt64(ticks.value_offset),
                shift,
                UInt32(closed_left),
                UInt32(closed_right),
                UInt32(rows),
                bounds,
                grid_dim=output_blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
        if rank == INDEX_DENSE:
            # Use the two partition buffers as sort scratch, then recycle
            # the three output words per row after the event masks are read.
            ctx.enqueue_function[dense_codes](
                values,
                bits,
                value_offset,
                bit_offset,
                nullable,
                UInt32(rows),
                result,
                grid_dim=output_blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            if not ordinal:
                order = sort_tickets[DType.uint32](
                    ctx, scope, result, rows, 2, rows, current, next_keys
                )
            ctx.enqueue_function[dense_events](
                result,
                order,
                UInt32(rows),
                width,
                bounds,
                grid_dim=output_blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
        for level in range(INDEX_LEVELS):
            ctx.enqueue_function[partition_window_keys[False]](
                values,
                bits,
                value_offset,
                bit_offset,
                nullable,
                UInt32(indexed),
                UInt32(level),
                UInt32(rows),
                result,
                current,
                next_keys,
                counts,
                directory,
                grid_dim=blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            ctx.enqueue_function[scan_ticket_counts](
                counts,
                UInt32(indexed),
                grid_dim=1,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            ctx.enqueue_function[partition_window_keys[True]](
                values,
                bits,
                value_offset,
                bit_offset,
                nullable,
                UInt32(indexed),
                UInt32(level),
                UInt32(rows),
                result,
                current,
                next_keys,
                counts,
                directory,
                grid_dim=blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            swap(current, next_keys)
        ctx.enqueue_memset(result, UInt32(0))
        ctx.enqueue_function[read_window_order](
            values,
            value_offset,
            directory,
            positions,
            bounds,
            UInt32(rows),
            width,
            UInt32(plan.needed),
            UInt32(plan.center),
            rank,
            order,
            UInt32(ordinal),
            result,
            grid_dim=output_blocks,
            block_dim=TICKET_BLOCK,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, result, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            order^,
            values^,
            bits^,
            input^,
            positions^,
            bounds^,
            picks^,
            current^,
            next_keys^,
            counts^,
            directory^,
            result^,
            host^,
            hold^,
        )
        raise error^
    _ = (
        order^,
        values^,
        bits^,
        input^,
        positions^,
        bounds^,
        picks^,
        current^,
        next_keys^,
        counts^,
        directory^,
        result^,
    )
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var generator = SplitMix64(UInt64(plan.seed.or_else(0)))
    var output = finish_window_order(
        source, plan, host, method, rank, ordinal, generator
    )
    _ = (host^, hold^)
    timings.finish_ns += Int(perf_counter_ns()) - started
    return output^


def finish_window_order(
    source: Series,
    plan: RollingExtremaPlan,
    host: List[UInt32],
    method: Int,
    rank: UInt32,
    selected_tickets: Bool,
    mut generator: SplitMix64,
) raises -> Series:
    """Interpret only the output rows. The source can include neighboring inputs."""
    if selected_tickets and not rank:
        return _finish_quantiles(source, plan, host, method)
    var rows = len(host) // 3
    var valid = List[Bool](length=rows, fill=False)
    var numeric = rank == 0 or rank == 1
    var floats = List[Float64](length=rows if numeric else 0, fill=0)
    var ranks = List[UInt32](length=0 if numeric else rows, fill=0)
    for i in range(rows):
        var count = Int(host[3 * i])
        if count == 0:
            continue
        if count > min(len(source), plan.width) or count < plan.needed:
            raise Error("Invalid Metal rolling observation count")
        valid[i] = True
        var a = host[3 * i + 1]
        var b = host[3 * i + 2]
        if rank:
            if a == 0 or b < a or Int(b) > count:
                raise Error("Invalid Metal rolling rank range")
            if rank == 1:
                floats[i] = (Float64(a) + Float64(b)) / 2
            elif rank == 5:
                # Match CPU draw order, including singleton ranges and
                # skipping rows without a valid rank.
                ranks[i] = a + UInt32(generator.below(Int(b - a) + 1))
            else:
                ranks[i] = a if rank == 2 else b
        else:
            var pair = _positions(count, plan.quantile, method)
            floats[i] = Float64(bitcast[DType.int32](a))
            if pair[1] > pair[0]:
                floats[i] = _join[DType.float64, False](
                    floats[i], Float64(bitcast[DType.int32](b)), pair[2], method
                )
    var output: Series
    if numeric:
        output = Series(plan.output, Column[Float64](floats^, valid))
    else:
        output = Series(plan.output, Column[UInt32](ranks^, valid))
    return output^
