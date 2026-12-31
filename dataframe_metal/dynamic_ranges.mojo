"""Bounded integer reductions for dynamic windows with independent endpoints."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, SUM, MIN, MAX, MEAN
from dataframe.kernels.temporal import Truncation
from dataframe.time.temporal import parse_interval, zone_of
from dataframe.time.timezone import TimeZone
from dataframe.time.windows import (
    closed_sides,
    shift_time,
    truncate_time,
    _position,
)
from .accelerator.gpu.dynamic_ranges import reduce_dynamic_ranges
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DynamicRanges(Copyable, Movable):
    var labels: Series
    var pairs: List[UInt32]
    var key: String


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
    var names: List[String] = [time.name()]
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
    for expr in root.exprs:
        if (
            len(expr._nodes) != 2
            or expr._nodes[0].op != COL
            or expr._name in names
        ):
            return None
        ref top = expr._nodes[1]
        ref field = expr._nodes[0].text
        if (
            top.left != 0
            or top.right >= 0
            or top.op not in [SUM, MIN, MAX, MEAN]
            or (top.op == SUM and top.min_count < 0)
            or field not in frame.columns()
        ):
            return None
        var values = frame.column(field)
        if (
            (
                values.dtype() != DataType.INT32
                and not (
                    top.op in [MIN, MAX]
                    and (
                        values.dtype() == DataType.INT64
                        or values.dtype().is_temporal()
                    )
                )
            )
            or values.is_chunked()
            or (len(values) and not _physical_predicate_buffers(values))
        ):
            return None
        names.append(expr._name.copy())
        key += ":" + String(top.op) + "/" + String(top.min_count)
        if values.dtype() != DataType.INT32:
            key += "/" + values.dtype().name()
    var labels = List[Int64]()
    var pairs = List[UInt32]()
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
        var pairs_read = 0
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
                # The page uploader slices through its last endpoint.
                # Decline if local time adjustments move that end back.
                if pairs and high < Int(pairs[len(pairs) - 1]):
                    return None
                pairs_read += high - low
                if (
                    high - low > 4096
                    or pairs_read > 32000000
                    or len(labels) >= 65536
                ):
                    return None
                labels.append(
                    start if label
                    == "left" else end if label
                    == "right" else clock._get(low)
                )
                pairs.append(UInt32(low))
                pairs.append(UInt32(high))
            start = following
    return DynamicRanges(
        Series(time.name(), Column[Int64](labels^)).with_dtype(dtype),
        pairs^,
        key^,
    )


def _page[
    dtype: DType
](
    scope: Scope,
    source: Series,
    pairs: List[UInt32],
    first: Int,
    limit: Int,
    op: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[Int64]:
    comptime if not METAL_TARGET:
        raise Error("Dynamic ranges require Metal")
    else:
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        var groups = limit - first
        var lo = Int(pairs[2 * first])
        var hi = Int(pairs[2 * limit - 1])
        var bytes = groups * 24
        var hold = _NativeReservation(
            scope, bytes * 2 + 1, owned=bytes + 1, staging=bytes
        )
        var piece = source.slice(lo, hi - lo)
        var input = _place[dtype](scope, piece, zero_copy)
        var bits = input.validity()
        var bitmap = bits.take() if bits else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
        var bounds = ctx.enqueue_create_buffer[DType.uint32](2 * groups)
        var output = ctx.enqueue_create_buffer[DType.int64](2 * groups)
        var results = List[Int64](length=2 * groups, fill=0)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            scope.enqueue_upload(
                ctx, bounds, pairs.unsafe_ptr().unsafe_offset(2 * first)
            )
            ctx.enqueue_function[reduce_dynamic_ranges[dtype]](
                input.values(),
                bitmap,
                bounds,
                UInt32(lo),
                UInt32(groups),
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(op == MIN or op == MAX),
                UInt32(op == MAX),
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
            _ = (piece^, input^, bitmap^, bounds^, output^, hold^, results^)
            raise error^
        _ = (piece^, input^, bitmap^, bounds^, output^, hold^)
        times.kernel_ns += Int(perf_counter_ns()) - started
        return results^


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
    var live, _, budget = scope.info()
    ref pairs = plan.pairs
    for expr in region._plan._nodes[1].exprs:
        var source = frame.column(expr._nodes[0].text)
        var logical = source.dtype()
        var wide = logical != DataType.INT32
        if logical.is_temporal():
            source = source.with_dtype(DataType.INT64)
        ref top = expr._nodes[1]
        var valid = List[Bool](capacity=rows)
        var integers = List[Int64]()
        var means = List[Float64]()
        var extrema = List[Int32]()
        var first = 0
        while first < rows:
            # Sorted endpoints let each page upload just its input span.
            # Charge four or eight value bytes plus one for validity
            # and both host and device storage for bounds and results.
            var limit = first + 1
            while limit < rows:
                var span = Int(pairs[2 * limit + 1] - pairs[2 * first])
                if (
                    budget >= 0
                    and (9 if wide else 5) * span + 48 * (limit - first + 1) + 1
                    > budget - live
                ):
                    break
                limit += 1
            var page: List[Int64]
            if wide:
                page = _page[DType.int64](
                    scope,
                    source,
                    pairs,
                    first,
                    limit,
                    top.op,
                    zero_copy and budget < 0,
                    times,
                )
            else:
                page = _page[DType.int32](
                    scope,
                    source,
                    pairs,
                    first,
                    limit,
                    top.op,
                    zero_copy and budget < 0,
                    times,
                )
            var started = Int(perf_counter_ns())
            for i in range(limit - first):
                var count = page[2 * i + 1]
                var value = page[2 * i]
                if top.op == SUM:
                    valid.append(count >= Int64(top.min_count))
                    integers.append(value)
                elif wide:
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
            times.finish_ns += Int(perf_counter_ns()) - started
            first = limit
        if top.op == SUM or wide:
            var result = Series(expr._name, Column[Int64](integers^, valid))
            if logical.is_temporal():
                result = result.with_dtype(logical)
            columns.append(result^)
        elif top.op == MEAN:
            columns.append(Series(expr._name, Column[Float64](means^, valid)))
        else:
            columns.append(Series(expr._name, Column[Int32](extrema^, valid)))
    scope.mark_success()
    return (DataFrame(columns^), times^)
