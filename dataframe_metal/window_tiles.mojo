"""Bounded fixed and time-based windows using native comparison keys."""
from std.time import perf_counter_ns
from dataframe import DataType, Series
from dataframe.window import _with_nan
from .accelerator.gpu.query_scope import Scope, checked_mul
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .rolling_clock import place_clock, RollingCalendar
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumn
from .accelerator.gpu.row_selection import TICKET_BLOCK
from .accelerator.gpu.window_index import clock_bounds
from .accelerator.gpu.extrema_tree import (
    NAN_TICKET,
    build_extrema_level,
    read_extrema_ranges,
)
from .general_sort_reduce import _SortInputs
from .window_index import encode_window_keys, finish_window_order
from .rolling_extrema_plan import RollingExtremaPlan
from .accelerator.gpu.short_window import select_window_tickets, SHORT_WINDOW
from dataframe.window_quantile import _positions, _method_code, rank_method_code
from dataframe.kernels.sampling import SplitMix64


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


def _window_tile(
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
    *,
    calendar: Optional[RollingCalendar] = None,
    short_order: Bool = False,
    rank: UInt32 = 0,
    steps: UInt64 = 0,
) raises -> List[UInt32]:
    var ctx = scope.context()
    var dtype = source.dtype().physical()
    var n = len(source)
    var blocks = (n + TICKET_BLOCK - 1) // TICKET_BLOCK
    var words = 2 * n if clock else 1
    var tree_size = 0 if short_order else 2 * n
    var size = 3 * count if short_order else count
    var device = (
        1
        + checked_mul(8, planes * n + tree_size)
        + checked_mul(4, words + size)
    )
    var staging = checked_mul(4, size)
    var hold = _NativeReservation(
        scope, device + staging, owned=device, staging=staging
    )
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var codes = ctx.enqueue_create_buffer[DType.uint64](planes * n)
    var nodes = codes.copy() if short_order else ctx.enqueue_create_buffer[
        DType.uint64
    ](tree_size)
    var bounds = ctx.enqueue_create_buffer[DType.uint32](words)
    var tickets = ctx.enqueue_create_buffer[DType.uint32](size)
    var host = List[UInt32](length=size, fill=UInt32.max)
    var owners = _SortInputs()
    var ticks = Optional[NativeColumn[DType.int64]]()
    try:
        if clock:
            var started = Int(perf_counter_ns())
            ticks = place_clock(scope, clock.value(), zero_copy, calendar)
            times.upload_ns += Int(perf_counter_ns()) - started
        encode_window_keys(
            scope, source, owners, codes, empty, zero_copy, times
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
        if short_order:
            ctx.enqueue_function[select_window_tickets](
                codes,
                bounds,
                UInt32(n),
                UInt32(planes),
                UInt32(width),
                UInt32(center),
                UInt32(needed),
                rank,
                steps,
                UInt32(first),
                UInt32(count),
                tickets,
                grid_dim=(count + TICKET_BLOCK - 1) // TICKET_BLOCK,
                block_dim=TICKET_BLOCK,
            )
        else:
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


def _tile_width(
    scope: Scope,
    rows: Int,
    bits: Int,
    planes: Int,
    before: Int,
    after: Int,
    clock: Bool,
    calendar: Bool,
) raises -> Int:
    var limit = scope.info()[2]
    var width = min(rows, 262144)
    if limit >= 0:
        # A tree tile needs two nodes and one returned word plus staging.
        # Short orders need three returned words plus staging instead.
        # Both fit in 24 bytes per input row. Packed Booleans can require
        # separate staging for each of the two bitmaps.
        var native = max(4, bits // 8 + 2)
        var cost = (
            8 * planes
            + 24
            + native
            + (16 if clock else 0)
            + (16 if calendar else 0)
        )
        var required = min(rows, before + 1 + after)
        _ = scope.check(5 + checked_mul(required, cost))
        var capacity = (limit - 5) // cost
        if capacity < rows:
            width = min(width, capacity - before - after)
    return width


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
    calendar: Optional[RollingCalendar] = None,
    closed_left: Bool = False,
    closed_right: Bool = True,
) raises -> Series:
    var rows = len(source)
    var bits = source.dtype().physical().bit_width()
    var planes = 1 + Int(bits >= 64) + Int(bits == 128)
    var limit = scope.info()[2]
    var width = _tile_width(
        scope, rows, bits, planes, before, after, Bool(clock), Bool(calendar)
    )
    var selected = List[Int](length=rows, fill=-1)
    var nan = List[Bool]()
    for start in range(0, rows, width):
        var count = min(width, rows - start)
        var base = max(0, start - before)
        var n = min(rows, start + count + after) - base
        var index = Optional[Series]()
        if clock:
            index = clock.value().slice(base, n)
        var tickets = _window_tile(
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
            calendar=calendar,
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


def short_window_order(
    scope: Scope,
    source: Series,
    plan: RollingExtremaPlan,
    before: Int,
    after: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
    *,
    clock: Optional[Series] = None,
    offset: Int64 = 0,
    calendar: Optional[RollingCalendar] = None,
    closed_left: Bool = False,
    closed_right: Bool = True,
) raises -> Series:
    if plan.width < 1 or plan.width > SHORT_WINDOW:
        raise Error("Invalid Metal local order width")
    var rows = len(source)
    var bits = source.dtype().physical().bit_width()
    var planes = 1 + Int(bits >= 64) + Int(bits == 128)
    var width = _tile_width(
        scope, rows, bits, planes, before, after, Bool(clock), Bool(calendar)
    )
    var mapped = zero_copy and scope.info()[2] < 0
    var rank = UInt32(0)
    var steps = UInt64(0)
    var method = 0
    if plan.rank:
        rank = UInt32(rank_method_code(plan.rank) + 1)
    else:
        method = _method_code(plan.method)
        var previous = 0
        for count in range(2, plan.width + 1):
            var position = _positions(count, plan.quantile, method)[0]
            if position != previous:
                if position != previous + 1:
                    raise Error("Invalid Metal window quantile step")
                steps |= UInt64(1) << UInt64(count - 2)
                previous = position
    # Draw ties once per valid output, continuing across tile boundaries.
    var generator = SplitMix64(UInt64(plan.seed.or_else(0)))
    var parts = List[Series]()
    for start in range(0, rows, width):
        var count = min(width, rows - start)
        var base = max(0, start - before)
        var n = min(rows, start + count + after) - base
        var input = source.slice(base, n)
        var index = Optional[Series]()
        if clock:
            index = clock.value().slice(base, n)
        var host = _window_tile(
            scope,
            input,
            index,
            mapped,
            False,
            plan.needed,
            0 if clock else plan.width,
            plan.center,
            offset,
            closed_left,
            closed_right,
            planes,
            plan.width,
            start - base,
            count,
            times,
            calendar=calendar,
            short_order=True,
            rank=rank,
            steps=steps,
        )
        var began = Int(perf_counter_ns())
        parts.append(
            finish_window_order(
                input, plan, host, method, rank, True, generator
            )
        )
        times.finish_ns += Int(perf_counter_ns()) - began
    return parts[0].copy() if len(parts) == 1 else Series._from_chunks(parts)
