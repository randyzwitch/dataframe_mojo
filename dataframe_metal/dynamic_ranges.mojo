"""Bounded integer reductions for dynamic and rolling time ranges."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    SUM,
    MIN,
    MAX,
    ARG_MIN,
    ARG_MAX,
    MEAN,
    ANY,
    ALL,
    COUNT,
    NULL_COUNT,
    LEN,
    Expr,
)
from dataframe.storage.boolean import BoolColumn
from .accelerator.faults import data_fault
from .time_extrema import RangeExtrema
from .time_prefix import _range_input, time_prefix
from dataframe.kernels.temporal import Truncation
from dataframe.kernels.binary import _validity_bytes
from dataframe.time.temporal import parse_interval, zone_of
from dataframe.time.timezone import TimeZone
from dataframe.time.windows import (
    closed_sides,
    check_time_index,
    sort_time_groups,
    positive_period,
    search_time,
    negate_period,
    shift_time,
    truncate_time,
    _position,
)
from .accelerator.gpu.dynamic_ranges import (
    reduce_dynamic_ranges,
    RANGE_TILE,
    RANGE_COUNT_BITS,
)
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumnAny
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


# Every integer through 32 bits sums exactly in Int64 over 65,536 rows.
# The 64-bit inputs use split totals. Packed Boolean is a separate layout,
# even though the buffer element type matches native UInt8.
comptime _RANGE_INTEGERS: Array[DType, 8] = [
    DType.int8,
    DType.int16,
    DType.int32,
    DType.int64,
    DType.uint8,
    DType.uint16,
    DType.uint32,
    DType.uint64,
]


def range_integer(dtype: DataType) -> Bool:
    return dtype.is_integer() and dtype.bit_width() <= 64


def _range_buffers(values: Series) -> Bool:
    comptime for i in range(len(_RANGE_INTEGERS)):
        comptime D = _RANGE_INTEGERS[i]
        if values._data.isa[Column[Scalar[D]]]():
            ref c = values._data[Column[Scalar[D]]]
            return not c._data.repeats() and not c._bits.repeats()
    return False


@fieldwise_init
struct DynamicRanges(Copyable, Movable):
    var labels: Series
    var pairs: List[UInt32]
    var key: String
    var order: List[Int]
    var prefix: Bool


def _use_prefix(
    region: LazyFrame, frame: DataFrame, rows: Int, visits: Int
) raises -> Bool:
    if visits <= max(4096, 8 * rows):
        return False
    for expr in region._plan._nodes[1].exprs:
        if (
            expr._nodes[1].op in [MIN, MAX, ARG_MIN, ARG_MAX]
            and frame.column(expr._nodes[0].text).dtype() != DataType.BOOL
        ):
            # Shared extrema pay for decomposing each window. Keep
            # the direct reducer for modest overlap.
            return visits > 64 * rows
    return True


def _fixed(text: String, dtype: DataType) raises -> Bool:
    var parts = parse_interval(text)
    return (
        parts[0] == 0
        and not (parts[1] and dtype.time_zone())
        and not (parts[2] and dtype.is_date())
    )


def _calendar_start(
    origin: Int64,
    k: Int,
    amount: Int64,
    unit: String,
    dtype: DataType,
    zone: TimeZone,
) raises -> Int64:
    # Always shift the original boundary. Adding months to the previous
    # start would carry February's shorter month into March.
    if not k:
        return origin
    var scale = Int64(abs(k))
    if amount > 999999999999999999 // scale:
        raise Error("Calendar interval exceeds the supported range")
    var text = String("-") if k < 0 else String()
    text += String(amount * scale) + unit
    return shift_time(origin, dtype, text, zone)


def _range_fields(
    region: LazyFrame, frame: DataFrame, time: Series, mut key: String
) raises -> Bool:
    ref root = region._plan._nodes[1]
    var names: List[String] = [time.name()]
    for expr in root.exprs:
        if (
            len(expr._nodes) != 2
            or expr._nodes[0].op != COL
            or expr._name in names
        ):
            return False
        ref top = expr._nodes[1]
        ref field = expr._nodes[0].text
        if (
            top.left != 0
            or top.right >= 0
            or (top.op == SUM and top.min_count < 0)
            or field not in frame.columns()
        ):
            return False
        var values = frame.column(field)
        if values.dtype() == DataType.BOOL:
            if (
                top.op
                not in [SUM, MEAN, MIN, MAX, ANY, ALL, COUNT, NULL_COUNT, LEN]
                or values.is_chunked()
            ):
                return False
        elif top.op in [COUNT, NULL_COUNT, LEN]:
            var dtype = values.dtype()
            if not (
                dtype.is_numeric()
                or dtype.is_temporal()
                or dtype == DataType.STRING
                or dtype.is_binary()
            ):
                return False
        elif top.op not in [SUM, MIN, MAX, ARG_MIN, ARG_MAX, MEAN] or (
            (
                not range_integer(values.dtype())
                and not (
                    top.op in [MIN, MAX, ARG_MIN, ARG_MAX]
                    and values.dtype().is_temporal()
                )
            )
            or values.is_chunked()
            or (len(values) and not _range_buffers(values))
        ):
            return False
        names.append(expr._name.copy())
        key += ":" + String(top.op) + "/" + String(top.min_count)
        if values.dtype() != DataType.INT32:
            key += "/" + values.dtype().name()
        if top.op in [ANY, ALL]:
            key += "/" + String(top.integer)
    return True


def plan_rolling_ranges(
    region: LazyFrame, frame: DataFrame, time: Series
) raises -> Optional[DynamicRanges]:
    """Keep labels in input order while reducing over stable time order."""
    ref root = region._plan._nodes[1]
    var dtype = time.dtype()
    if (
        root.window_label() != "datapoint"
        or not (dtype.is_date() or dtype.is_datetime())
        or time.is_chunked()
        or len(time) > 65536
        or (len(time) and not _physical_predicate_buffers(time))
    ):
        return None
    ref period = root.window_period()
    ref offset = root.window_offset()
    var key = (
        String("rolling_ranges:v1:")
        + dtype.name()
        + ":"
        + period
        + ":"
        + offset
        + ":"
        + root.window_closed()
    )
    if not _range_fields(region, frame, time, key):
        return None
    positive_period(period)
    _ = parse_interval(offset)
    var sides = closed_sides(root.window_closed())
    var zone = zone_of(dtype)
    var trailing = offset == negate_period(period)
    var ids = List[Int](capacity=len(time))
    for i in range(len(time)):
        ids.append(i)
    var groups: List[List[Int]] = [ids^]
    var ordered = check_time_index(time, groups)
    if not ordered:
        sort_time_groups(time, groups)
        key += ":reordered"
    var pairs = List[UInt32](capacity=len(time) * 2)
    ref clock = time._data[Column[Int64]]
    var visits = 0
    for row in range(len(time)):
        var tick = clock._get(row)
        var start = shift_time(tick, dtype, offset, zone)
        # As in the CPU time-window sink, subtraction and addition of
        # calendar months need not be inverses at the end of a month.
        var end = tick if trailing else shift_time(start, dtype, period, zone)
        var lo = search_time(clock, groups[0], start, not sides[0])
        var hi = search_time(clock, groups[0], end, sides[1])
        if hi < lo:
            return None
        visits += hi - lo
        pairs.append(UInt32(lo))
        pairs.append(UInt32(hi))
    var order = List[Int]()
    if not ordered:
        order = groups.pop()
    var prefix = _use_prefix(region, frame, len(time), visits)
    if prefix:
        key += ":prefix"
    return DynamicRanges(time.copy(), pairs^, key^, order^, prefix)


def plan_dynamic_ranges(
    region: LazyFrame, frame: DataFrame, time: Series
) raises -> Optional[DynamicRanges]:
    """The caller has checked the frame shape and clock length and nulls."""
    ref root = region._plan._nodes[1]
    ref every = root.window_every()
    ref period = root.window_period()
    ref label = root.window_label()
    ref offset = root.window_offset()
    var dtype = time.dtype()
    if label not in ["left", "right", "datapoint"]:
        return None
    var fixed = _fixed(every, dtype) and _fixed(period, dtype)
    var parts = parse_interval(every)
    if (
        not fixed
        and Int(parts[0] != 0) + Int(parts[1] != 0) + Int(parts[2] != 0) != 1
    ):
        return None
    var amount = max(parts[0], max(parts[1], parts[2]))
    var unit = String("mo") if parts[0] else String("d") if parts[
        1
    ] else String("ns")
    var stride = Truncation(dtype, every)
    var width = Truncation(dtype, period)
    var step = stride.step
    var span = width.step
    if (
        (step <= 0 and stride.months <= 0)
        or (span <= 0 and width.months <= 0)
        or step > Int64.max - span
    ):
        return None
    var sides = closed_sides(root.window_closed())
    var key = (
        String("dynamic_ranges:v1:")
        + dtype.name()
        + ":"
        + every
        + ":"
        + period
        + ":"
        + offset
        + ":"
        + root.window_closed()
        + ":"
        + label
    )
    if not _range_fields(region, frame, time, key):
        return None
    var labels = List[Int64]()
    var pairs = List[UInt32]()
    var pairs_read = 0
    if len(time):
        var ticks = time.with_dtype(DataType.INT64)
        if not _physical_predicate_buffers(ticks):
            return None
        ref clock = ticks._data[Column[Int64]]
        for i in range(1, len(time)):
            if clock._get(i) < clock._get(i - 1):
                return None
        var first = clock._get(0)
        var last = clock._get(len(time) - 1)
        var margin = (
            Int64(0) if dtype.is_date() else dtype.per_second() * 172800
        )
        if Int128(first) <= Int128(Int64.min) + Int128(step) + Int128(
            stride.origin
        ) + Int128(margin) or Int128(last) >= Int128(Int64.max) - Int128(
            step + span
        ) - Int128(
            margin
        ):
            return None
        var zone = zone_of(dtype)
        var start = shift_time(
            truncate_time(first, dtype, every, zone), dtype, offset, zone
        )
        if (
            abs(Int128(start) - Int128(first)) > Int128(Int64.max)
            or Int128(last) - Int128(start) > Int128(Int64.max)
            or start > Int64.max - span
        ):
            return None
        # Match the CPU's first candidate. At an open left edge the
        # preceding window may still contain the first observation.
        var origin = start
        var k = 0
        var visited = 0
        if fixed and start > first:
            start -= (start - first) // step * step
        while start > first or (start == first and not sides[0]):
            if fixed:
                if start <= Int64.min + step:
                    return None
                start -= step
            else:
                if visited == 65536:
                    return None
                visited += 1
                k -= 1
                var previous = _calendar_start(
                    origin, k, amount, unit, dtype, zone
                )
                if previous >= start:
                    return None
                start = previous
        if Int128(last) - Int128(start) > Int128(Int64.max):
            return None
        var low = 0
        while start <= last:
            low = _position(
                clock._ptr(), low, len(time), start + Int64(not sides[0])
            )
            var end: Int64
            var following: Int64
            if fixed:
                if low == len(time):
                    break
                # Skip empty strides but keep a possible right-edge tie.
                var gap = clock._get(low) - start
                if gap > step + span:
                    start += ((gap - span) // step) * step
                end = start + span
                following = start + step
            else:
                if visited == 65536:
                    return None
                visited += 1
                end = shift_time(start, dtype, period, zone)
                k += 1
                following = _calendar_start(
                    origin, k, amount, unit, dtype, zone
                )
                if following <= start or end <= start or end == Int64.max:
                    return None
            var high = _position(
                clock._ptr(), low, len(time), end + Int64(sides[1])
            )
            if low < high:
                pairs_read += high - low
                if len(labels) >= 65536:
                    return None
                labels.append(
                    start if label
                    == "left" else end if label
                    == "right" else clock._get(low)
                )
                pairs.append(UInt32(low))
                pairs.append(UInt32(high))
            start = following
    var prefix = _use_prefix(region, frame, len(time), pairs_read)
    if prefix:
        key += ":prefix"
    return DynamicRanges(
        Series(time.name(), Column[Int64](labels^)).with_dtype(dtype),
        pairs^,
        key^,
        List[Int](),
        prefix,
    )


def _page[
    dtype: DType, packed_bool: Bool
](
    scope: Scope,
    source: Series,
    pairs: List[UInt32],
    lo: Int,
    hi: Int,
    op: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[Int64]:
    comptime if not METAL_TARGET:
        raise Error("Dynamic ranges require Metal")
    else:
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        var groups = len(pairs) // 2
        var bytes = groups * 24
        var hold = _NativeReservation(
            scope, bytes * 2 + 1, owned=bytes + 1, staging=bytes
        )
        # A page of empty rolling ranges still emits one reduction
        # per input row. Bind a nonempty slice for the unused buffer.
        var base = min(lo, len(source) - 1)
        var piece = source.slice(base, max(1, hi - base))
        var owners = List[NativeColumnAny]()
        var data, bitmap, value_offset, bit_offset, nullable = _range_input[
            dtype, packed_bool
        ](scope, piece, zero_copy, owners)
        var bounds = ctx.enqueue_create_buffer[DType.uint32](2 * groups)
        var output = ctx.enqueue_create_buffer[DType.int64](2 * groups)
        var results = List[Int64](length=2 * groups, fill=0)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            scope.enqueue_upload(ctx, bounds, pairs.unsafe_ptr())
            ctx.enqueue_function[reduce_dynamic_ranges[dtype, packed_bool]](
                data,
                bitmap,
                bounds,
                UInt32(base),
                UInt32(groups),
                value_offset,
                bit_offset,
                nullable,
                UInt32(op in [MIN, MAX, ARG_MIN, ARG_MAX]),
                UInt32(op == MAX or op == ARG_MAX),
                output,
                grid_dim=(groups + 127) // 128,
                block_dim=128,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, results.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                piece^,
                owners^,
                data^,
                bitmap^,
                bounds^,
                output^,
                hold^,
                results^,
            )
            raise error^
        _ = (piece^, owners^, data^, bitmap^, bounds^, output^, hold^)
        times.kernel_ns += Int(perf_counter_ns()) - started
        return results^


def _typed_page(
    scope: Scope,
    source: Series,
    bounds: List[UInt32],
    lo: Int,
    hi: Int,
    op: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[Int64]:
    if source.dtype() == DataType.BOOL:
        return _page[DType.uint8, True](
            scope, source, bounds, lo, hi, SUM, zero_copy, times
        )
    comptime for i in range(len(_RANGE_INTEGERS)):
        comptime D = _RANGE_INTEGERS[i]
        if source.dtype() == DataType.of(D):
            return _page[D, False](
                scope, source, bounds, lo, hi, op, zero_copy, times
            )
    raise Error("Unsupported Metal range input")


def _typed_prefix(
    scope: Scope, source: Series, zero_copy: Bool, mut times: HandoffTimings
) raises -> List[Int128]:
    if source.dtype() == DataType.BOOL:
        return time_prefix[DType.uint8, True](scope, source, zero_copy, times)
    comptime for i in range(len(_RANGE_INTEGERS)):
        comptime D = _RANGE_INTEGERS[i]
        if source.dtype() == DataType.of(D):
            return time_prefix[D, False](scope, source, zero_copy, times)
    raise Error("Unsupported Metal time prefix input")


def _bool_result(
    expr: Expr, pairs: List[UInt32], counts: List[Int64]
) raises -> Series:
    # One reduction per source counts both true and non-null values.
    # Finish all requested aggregates after merging every partial.
    ref top = expr._nodes[1]
    var valid = List[Bool]()
    var flags = List[Bool]()
    var sums = List[UInt32]()
    var means = List[Float64]()
    var totals = List[Int64]()
    for i in range(len(counts) // 2):
        var yes = counts[2 * i]
        var present = counts[2 * i + 1]
        var rows = Int64(pairs[2 * i + 1] - pairs[2 * i])
        if top.op == SUM:
            sums.append(UInt32(yes))
            valid.append(present >= Int64(top.min_count))
        elif top.op == MEAN:
            means.append(
                Float64(yes) / Float64(present) if present else Float64(0)
            )
            valid.append(present > 0)
        elif top.op in [LEN, COUNT, NULL_COUNT]:
            totals.append(
                rows if top.op
                == LEN else present if top.op
                == COUNT else rows - present
            )
        else:
            var some = top.op == ANY or top.op == MAX
            var value = yes > 0 if some else yes == present
            flags.append(value)
            if top.op == MIN or top.op == MAX:
                valid.append(present > 0)
            else:
                # Under Kleene logic a true settles any and a false
                # settles all, even when some values are missing.
                valid.append(
                    Bool(top.integer) or present == rows or value == some
                )
    if top.op == SUM:
        return Series(expr._name, Column[UInt32](sums^, valid))
    if top.op == MEAN:
        return Series(expr._name, Column[Float64](means^, valid))
    if top.op in [LEN, COUNT, NULL_COUNT]:
        return Series(expr._name, Column[Int64](totals^))
    return Series(expr._name, BoolColumn(flags^, valid))


def _validity_source(source: Series) raises -> Series:
    # Keep payloads off the device. Even the stable sort below
    # only permutes the packed validity of an ungrouped measure.
    var mask = _validity_bytes(source, len(source))
    return Series(
        source.name(),
        BoolColumn(values=mask^, bits=List[UInt8](), length=len(source)),
    )


def _finish_integer(
    expr: Expr,
    total: Int128,
    count: Int64,
    is_unsigned64: Bool,
    mut integers: List[Int64],
    mut unsigned: List[UInt64],
    mut means: List[Float64],
    mut valid: List[Bool],
) raises:
    ref top = expr._nodes[1]
    if top.op == MEAN:
        valid.append(count > 0)
        means.append(
            total.cast[DType.float64]()
            / Float64(count) if count else Float64(0)
        )
    else:
        var present = count >= Int64(top.min_count)
        # CPU gather and bounds reductions can check
        # overflow on different sides of min_count.
        # Let the executor decide even for masked sums.
        if is_unsigned64:
            if total < 0 or total > Int128(UInt64.max):
                raise data_fault("UInt64 expression sum overflow")
            valid.append(present)
            unsigned.append(UInt64(total) if present else UInt64(0))
            return
        if total < Int128(Int64.min) or total > Int128(Int64.max):
            raise data_fault("Int64 expression sum overflow")
        valid.append(present)
        integers.append(Int64(total) if present else Int64(0))


def _next_page(
    pairs: List[UInt32],
    budget: Int,
    live: Int,
    packed: Bool,
    width: Int,
    mut window: Int,
    mut cursor: Int,
    mut bounds: List[UInt32],
) -> Tuple[Int, Int]:
    var rows = len(pairs) // 2
    bounds.clear()
    var lo = cursor
    var hi = cursor
    while window < rows:
        var end = Int(pairs[2 * window + 1])
        var stop = min(cursor + RANGE_TILE, end)
        var start = min(lo, cursor)
        if budget >= 0:
            # Allow for data and validity plus 48 bytes per
            # partial for bounds and results on both sides.
            var available = budget - live - 1 - 48 * (len(bounds) // 2 + 1)
            var span = max(1, max(hi, stop) - start)
            # Device and staging each hold two packed bitmaps.
            var required = 4 * ((span + 7) // 8) if packed else span * width
            if required > available:
                if bounds:
                    break
                # The exact reservation in _page decides whether
                # even a single input and its validity fit.
                var fits = (
                    (available // 4) * 8 if packed else available // width
                )
                stop = min(stop, cursor + max(1, fits))
        lo = start
        hi = max(hi, stop)
        bounds.append(UInt32(cursor))
        bounds.append(UInt32(stop))
        cursor = stop
        if cursor == end:
            window += 1
            if window < rows:
                cursor = Int(pairs[2 * window])
    return (lo, hi)


def _shared_extrema(
    region: LazyFrame,
    plan: DynamicRanges,
    scope: Scope,
    source: Series,
    largest: Bool,
    zero_copy: Bool,
    mut results: Dict[String, Series],
    mut times: HandoffTimings,
) raises:
    var started = Int(perf_counter_ns())
    var logical = source.dtype()
    var input = source.with_dtype(
        DataType.INT64
    ) if logical.is_temporal() else source.copy()
    var tree = RangeExtrema(len(source), plan.pairs, largest)
    var live, _, budget = scope.info()
    var bounds = List[UInt32]()
    var window = 0
    var finished = 0
    var cursor = Int(tree.bounds[0]) if tree.bounds else 0
    var op = MAX if largest else MIN
    times.finish_ns += Int(perf_counter_ns()) - started
    while window < len(tree.bounds) // 2:
        var lo, hi = _next_page(
            tree.bounds,
            budget,
            live,
            False,
            1 + input.dtype().bit_width() // 8,
            window,
            cursor,
            bounds,
        )
        var page = _typed_page(
            scope, input, bounds, lo, hi, op, zero_copy and budget < 0, times
        )
        started = Int(perf_counter_ns())
        for i in range(0, len(bounds), 2):
            tree.merge(finished, bounds[i], page[i], page[i + 1])
            if bounds[i + 1] == tree.bounds[finished + 1]:
                finished += 2
        times.finish_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    for measure in region._plan._nodes[1].exprs:
        if measure._nodes[0].text != source.name():
            continue
        var kind = measure._nodes[1].op
        if kind in [MAX, ARG_MAX] if largest else kind in [MIN, ARG_MIN]:
            results[measure._name] = tree.result(measure, logical, plan.pairs)
    times.finish_ns += Int(perf_counter_ns()) - started


def _prefix_results(
    region: LazyFrame,
    frame: DataFrame,
    plan: DynamicRanges,
    scope: Scope,
    zero_copy: Bool,
    mut columns: List[Series],
    mut times: HandoffTimings,
) raises:
    ref exprs = region._plan._nodes[1].exprs
    ref pairs = plan.pairs
    var results = Dict[String, Series]()
    for expr in exprs:
        if expr._name in results:
            continue
        ref field = expr._nodes[0].text
        var source = frame.column(field)
        var boolean = source.dtype() == DataType.BOOL
        var need_min = False
        var need_max = False
        var need_counts = False
        var need_sum = False
        for measure in exprs:
            if measure._nodes[0].text != field:
                continue
            var op = measure._nodes[1].op
            need_min = need_min or op in [MIN, ARG_MIN]
            need_max = need_max or op in [MAX, ARG_MAX]
            need_sum = need_sum or op in [SUM, MEAN]
            need_counts = need_counts or op in [COUNT, NULL_COUNT, LEN]
        var validity_only = not boolean and not need_sum
        if not boolean and (need_min or need_max):
            if plan.order:
                source = source.take(plan.order)
            if need_min:
                _shared_extrema(
                    region,
                    plan,
                    scope,
                    source,
                    False,
                    zero_copy,
                    results,
                    times,
                )
            if need_max:
                _shared_extrema(
                    region, plan, scope, source, True, zero_copy, results, times
                )
            if not need_counts and not need_sum:
                continue
            if validity_only:
                source = _validity_source(source)
        else:
            if validity_only:
                source = _validity_source(source)
            if plan.order:
                source = source.take(plan.order)
        # Process all measures on this field together. Only one scratch
        # prefix is needed regardless of the number of input columns.
        var prefix = _typed_prefix(scope, source, zero_copy, times)
        var started = Int(perf_counter_ns())
        var counts = List[Int64]()
        for measure in exprs:
            if measure._nodes[0].text != field or measure._name in results:
                continue
            ref top = measure._nodes[1]
            var summary = boolean or top.op in [LEN, COUNT, NULL_COUNT]
            if summary and counts:
                results[measure._name] = _bool_result(measure, pairs, counts)
                continue
            var integers = List[Int64]()
            var unsigned = List[UInt64]()
            var means = List[Float64]()
            var valid = List[Bool]()
            for i in range(0, len(pairs), 2):
                var delta = prefix[Int(pairs[i + 1])] - prefix[Int(pairs[i])]
                var total = delta >> 32
                var count = Int64(delta & Int128(0xFFFF_FFFF))
                if summary:
                    counts.append(Int64(total) if boolean else Int64(0))
                    counts.append(Int64(total) if validity_only else count)
                else:
                    _finish_integer(
                        measure,
                        total,
                        count,
                        source.dtype() == DataType.UINT64,
                        integers,
                        unsigned,
                        means,
                        valid,
                    )
            if summary:
                results[measure._name] = _bool_result(measure, pairs, counts)
            elif top.op == SUM and source.dtype() == DataType.UINT64:
                results[measure._name] = Series(
                    measure._name, Column[UInt64](unsigned^, valid)
                )
            elif top.op == SUM:
                results[measure._name] = Series(
                    measure._name, Column[Int64](integers^, valid)
                )
            else:
                results[measure._name] = Series(
                    measure._name, Column[Float64](means^, valid)
                )
        times.finish_ns += Int(perf_counter_ns()) - started
    for expr in exprs:
        columns.append(results[expr._name].copy())


def execute_dynamic_ranges(
    region: LazyFrame, plan: DynamicRanges, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var times = HandoffTimings()
    var frame = row_scan_frame(region, 0)
    var columns: List[Series] = [plan.labels.copy()]
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var rows = len(plan.labels)
    if rows:
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
    if plan.prefix:
        _prefix_results(region, frame, plan, scope, zero_copy, columns, times)
        scope.mark_success()
        return (DataFrame(columns^), times^)
    var live, _, budget = scope.info()
    ref pairs = plan.pairs
    var packed_counts = Dict[String, List[Int64]]()
    for expr in region._plan._nodes[1].exprs:
        ref field = expr._nodes[0].text
        ref top = expr._nodes[1]
        var source = frame.column(field)
        var validity_only = source.dtype() != DataType.BOOL and top.op in [
            COUNT,
            NULL_COUNT,
            LEN,
        ]
        var packed = validity_only or source.dtype() == DataType.BOOL
        if packed and field in packed_counts:
            columns.append(_bool_result(expr, pairs, packed_counts[field]))
            continue
        if validity_only:
            source = _validity_source(source)
        if plan.order:
            source = source.take(plan.order)
        var logical = source.dtype()
        var wide = not packed and logical != DataType.INT32
        if logical.is_temporal():
            source = source.with_dtype(DataType.INT64)
        var valid = List[Bool](capacity=rows)
        var integers = List[Int64]()
        var unsigned = List[UInt64]()
        var means = List[Float64]()
        var extrema = List[Int32]()
        var arg = top.op == ARG_MIN or top.op == ARG_MAX
        var positions = List[UInt32]()
        var position = UInt32(0)
        # Stream bounds in window order. A large window can have several
        # partials on a page or continue on the next page. Overlap can
        # move the next start backwards after a split, so track both
        # ends of the actual slice covered by this batch.
        var width = 1 + source.dtype().bit_width() // 8
        var window = 0
        var cursor = Int(pairs[0]) if rows else 0
        var finished = 0
        var value = Int64(0)
        var exact = logical in [DataType.INT64, DataType.UINT64] and top.op in [
            SUM,
            MEAN,
        ]
        var total = Int128(0)
        var count = Int64(0)
        var bounds = List[UInt32]()
        while window < rows:
            var lo, hi = _next_page(
                pairs, budget, live, packed, width, window, cursor, bounds
            )
            var page = _typed_page(
                scope,
                source,
                bounds,
                lo,
                hi,
                top.op,
                zero_copy and budget < 0,
                times,
            )
            var started = Int(perf_counter_ns())
            for i in range(len(bounds) // 2):
                var word = page[2 * i + 1]
                var seen = word & ((1 << RANGE_COUNT_BITS) - 1)
                if exact:
                    # Reconstruct before rounding, applying min_count or
                    # checking overflow. Different pages can cancel.
                    total += (Int128(word >> RANGE_COUNT_BITS) << 32) + Int128(
                        page[2 * i]
                    )
                    count += seen
                elif seen:
                    var part = page[2 * i]
                    if packed:
                        value += part
                    elif arg or top.op == MIN or top.op == MAX:
                        var largest = top.op == MAX or top.op == ARG_MAX
                        if not count or (
                            part > value if largest else part < value
                        ):
                            value = part
                            if arg:
                                # Count every preceding row, including nulls.
                                # Equal values keep the earlier tile's winner.
                                var before = bounds[2 * i] - pairs[2 * finished]
                                position = before + UInt32(
                                    word >> RANGE_COUNT_BITS
                                )
                    else:
                        # At most 65,536 observations of up to 32 bits.
                        value += part
                    count += seen
                if bounds[2 * i + 1] != pairs[2 * finished + 1]:
                    continue
                if exact:
                    _finish_integer(
                        expr,
                        total,
                        count,
                        logical == DataType.UINT64,
                        integers,
                        unsigned,
                        means,
                        valid,
                    )
                    total = 0
                elif arg:
                    valid.append(count > 0)
                    positions.append(position)
                    position = 0
                elif packed:
                    integers.append(value)
                    # On a validity bitmap the true count is the
                    # non-null count of the original measure.
                    integers.append(value if validity_only else count)
                elif top.op == SUM:
                    valid.append(count >= Int64(top.min_count))
                    integers.append(value)
                elif logical == DataType.UINT64:
                    valid.append(count > 0)
                    unsigned.append(UInt64(value ^ Int64.min))
                elif wide and top.op != MEAN:
                    valid.append(count > 0)
                    integers.append(value)
                elif top.op == MEAN:
                    valid.append(count > 0)
                    means.append(
                        Float64(value) / Float64(count) if count else Float64(0)
                    )
                else:
                    valid.append(count > 0)
                    extrema.append(Int32(value))
                finished += 1
                count = 0
                value = 0
            times.finish_ns += Int(perf_counter_ns()) - started
        if packed:
            columns.append(_bool_result(expr, pairs, integers))
            packed_counts[field] = integers^
        elif arg:
            columns.append(
                Series(expr._name, Column[UInt32](positions^, valid))
            )
        elif logical == DataType.UINT64 and top.op != MEAN:
            columns.append(Series(expr._name, Column[UInt64](unsigned^, valid)))
        elif top.op == SUM or (wide and top.op != MEAN):
            var result = Series(expr._name, Column[Int64](integers^, valid))
            if logical.is_temporal():
                result = result.with_dtype(logical)
            elif top.op != SUM and logical != DataType.INT64:
                result = result.cast(logical)
            columns.append(result^)
        elif top.op == MEAN:
            columns.append(Series(expr._name, Column[Float64](means^, valid)))
        else:
            columns.append(Series(expr._name, Column[Int32](extrema^, valid)))
    scope.mark_success()
    return (DataFrame(columns^), times^)
