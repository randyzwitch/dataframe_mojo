"""Bounded fixed and time-based min/max using native comparison keys."""
from std.time import perf_counter_ns
from dataframe import DataType, Series
from dataframe.window import _with_nan
from .accelerator.gpu.query_scope import Scope, checked_mul
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumn
from .accelerator.gpu.row_selection import TICKET_BLOCK
from .accelerator.gpu.window_index import clock_bounds
from .accelerator.gpu.extrema_tree import (
    NAN_TICKET,
    build_extrema_level,
    read_extrema_ranges,
)
from .general_sort_plan import SORT_DTYPES, SortField
from .general_sort_reduce import _SortInputs, _encode_field


def _positive_infinity(dtype: DataType) -> UInt64:
    # Match the ascending comparison words in encode_sort_span. Narrow
    # keys reserve zero for nulls-first, so they carry an extra unit.
    if dtype == DataType.FLOAT16:
        return 0xFC01
    if dtype == DataType.FLOAT32:
        return 0xFF800001
    if dtype == DataType.FLOAT64:
        return 0xFFF0000000000000
    return UInt64.max


def _tree_tile(
    scope: Scope,
    source: Series,
    clock: Optional[Series],
    zero_copy: Bool,
    minimum: Bool,
    needed: Int,
    width: Int,
    center: Bool,
    offset: Int64,
    closed_left: Bool,
    closed_right: Bool,
    planes: Int,
    widest: Int,
    first: Int,
    count: Int,
    mut times: HandoffTimings,
) raises -> List[UInt32]:
    var ctx = scope.context()
    var dtype = source.dtype().physical()
    var n = len(source)
    var blocks = (n + TICKET_BLOCK - 1) // TICKET_BLOCK
    var words = 2 * n if clock else 1
    var device = (
        1 + checked_mul(8, (planes + 2) * n) + checked_mul(4, words + count)
    )
    var staging = checked_mul(4, count)
    var hold = _NativeReservation(
        scope, device + staging, owned=device, staging=staging
    )
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var codes = ctx.enqueue_create_buffer[DType.uint64](planes * n)
    var nodes = ctx.enqueue_create_buffer[DType.uint64](2 * n)
    var bounds = ctx.enqueue_create_buffer[DType.uint32](words)
    var tickets = ctx.enqueue_create_buffer[DType.uint32](count)
    var host = List[UInt32](length=count, fill=UInt32.max)
    var owners = _SortInputs()
    var ticks = Optional[NativeColumn[DType.int64]]()
    var field = SortField(source.name(), dtype, False, True, planes > 1, 0)
    try:
        if clock:
            var started = Int(perf_counter_ns())
            ticks = _place[DType.int64](scope, clock.value(), zero_copy)
            times.upload_ns += Int(perf_counter_ns()) - started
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
                    times,
                )
        var began = Int(perf_counter_ns())
        if ticks:
            ref time = ticks.value()
            ctx.enqueue_function[clock_bounds](
                time.values(),
                UInt64(time.value_offset),
                offset,
                UInt32(closed_left),
                UInt32(closed_right),
                UInt32(n),
                bounds,
                grid_dim=blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
        # The query never reads a complete run longer than its widest
        # window. Build only the levels those range searches can visit.
        var level = 0
        while (1 << level) <= min(n, widest):
            ctx.enqueue_function[build_extrema_level](
                codes,
                nodes,
                UInt32(n),
                UInt32(planes),
                UInt32(level),
                UInt32(minimum),
                _positive_infinity(dtype),
                grid_dim=((n >> level) + TICKET_BLOCK - 1) // TICKET_BLOCK,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            level += 1
        ctx.enqueue_function[read_extrema_ranges](
            codes,
            nodes,
            bounds,
            UInt32(n),
            UInt32(planes),
            UInt32(minimum),
            UInt32(width),
            UInt32(center),
            UInt32(needed),
            UInt32(first),
            UInt32(count),
            tickets,
            grid_dim=(count + TICKET_BLOCK - 1) // TICKET_BLOCK,
            block_dim=TICKET_BLOCK,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, tickets, host.unsafe_ptr())
        scope.synchronize()
        times.kernel_ns += Int(perf_counter_ns()) - began
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            ticks^,
            owners^,
            empty^,
            codes^,
            nodes^,
            bounds^,
            tickets^,
            host^,
            hold^,
        )
        raise error^
    _ = (ticks^, owners^, empty^, codes^, nodes^, bounds^, tickets^, hold^)
    return host^


def tree_extrema(
    scope: Scope,
    source: Series,
    name: String,
    minimum: Bool,
    needed: Int,
    widest: Int,
    before: Int,
    after: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
    *,
    center: Bool = False,
    clock: Optional[Series] = None,
    offset: Int64 = 0,
    closed_left: Bool = False,
    closed_right: Bool = True,
) raises -> Series:
    var rows = len(source)
    var bits = source.dtype().physical().bit_width()
    var planes = 1 + Int(bits >= 64) + Int(bits == 128)
    var limit = scope.info()[2]
    var width = min(rows, 262144)
    if limit >= 0:
        # Comparison planes, two tree nodes, native values, validity,
        # output plus readback, and optional ticks plus both bounds.
        # Copied slices avoid charging an entire mapped owner to a tile.
        var cost = 8 * planes + 16 + bits // 8 + 2 + 8 + (16 if clock else 0)
        var required = min(rows, before + 1 + after)
        _ = scope.check(5 + checked_mul(required, cost))
        var capacity = (limit - 5) // cost
        if capacity < rows:
            width = min(width, capacity - before - after)
    var selected = List[Int](length=rows, fill=-1)
    var nan = List[Bool]()
    for start in range(0, rows, width):
        var count = min(width, rows - start)
        var base = max(0, start - before)
        var n = min(rows, start + count + after) - base
        var index = Optional[Series]()
        if clock:
            index = clock.value().slice(base, n)
        var tickets = _tree_tile(
            scope,
            source.slice(base, n),
            index,
            zero_copy and limit < 0,
            minimum,
            needed,
            0 if clock else widest,
            center,
            offset,
            closed_left,
            closed_right,
            planes,
            widest,
            start - base,
            count,
            times,
        )
        var began = Int(perf_counter_ns())
        for j in range(count):
            var ticket = tickets[j]
            if ticket == NAN_TICKET:
                if not nan:
                    nan = List[Bool](length=rows, fill=False)
                nan[start + j] = True
            elif ticket != UInt32.max:
                if Int(ticket) >= n:
                    raise Error("Invalid Metal rolling extreme ticket")
                selected[start + j] = base + Int(ticket)
        times.finish_ns += Int(perf_counter_ns()) - began
    var began = Int(perf_counter_ns())
    var result = source.take_or_null(selected)
    if nan:
        result = _with_nan(result, nan)
    times.finish_ns += Int(perf_counter_ns()) - began
    return result.rename(name)
