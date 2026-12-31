"""Reuse TimeZone's TZif transitions and future rules for wall-clock replacement."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.time.timezone import TimeZone, _fixed_offset
from dataframe.time.calendar import days_from_civil, civil_from_days
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.wall_clock import resolve_wall_clock
from .accelerator.faults import data_fault


@fieldwise_init
struct ZoneRanges(Copyable, Movable):
    var table: List[Int64]
    var candidates: Int
    var policy: UInt32
    var source_transitions: Int


def _boundary(
    mut table: List[Int64],
    zone: TimeZone,
    t: Int64,
    lower: Int64,
    upper: Int64,
    include_save: Bool,
):
    if t > lower and t <= upper and t > table[len(table) - 2]:
        var offset = zone.offset_at(t)
        if include_save or offset != table[len(table) - 1]:
            table.append(t)
            table.append(offset)


def _ranges(
    name: String, lo: Int64, hi: Int64, include_save: Bool = False
) raises -> Optional[ZoneRanges]:
    if "/" not in name and name != "UTC" and not _fixed_offset(name):
        return None
    var zone: TimeZone
    try:
        zone = TimeZone.load(name)
    except:
        return None
    if (
        not zone._candidates
        or len(zone._candidates) > 32
        or len(zone._times) > 4096
    ):
        return None
    for offset in zone._candidates:
        if offset < -86400 or offset > 86400:
            return None
    if (
        lo < days_from_civil(1799, 1, 1) * 86400
        or hi >= days_from_civil(2202, 1, 1) * 86400
    ):
        return None
    var table = zone._candidates.copy()
    table.append(lo)
    table.append(zone.offset_at(lo))
    var last = Int64.min
    for t in zone._times:
        last = t
        _boundary(table, zone, t, lo, hi, include_save)
    if zone._dst >= 0 and zone._std >= 0 and hi >= last:
        # Mirror TimeZone._rule_type. The rule year is taken in standard
        # time. Clip both transition instants to that year, including a
        # boundary at New Year for rules with times outside their day.
        var std = zone._offsets[zone._std]
        var dst = zone._offsets[zone._dst]
        var begin = civil_from_days((max(lo, last) + std) // 86400)[0]
        var finish = civil_from_days((hi + std) // 86400)[0]
        for y in range(Int(begin), Int(finish) + 1):
            var year = Int64(y)
            var jan = days_from_civil(year, 1, 1) * 86400 - std
            var next = days_from_civil(year + 1, 1, 1) * 86400 - std
            var a = zone._start.day_in(year) * 86400 + zone._start.seconds - std
            var b = zone._end.day_in(year) * 86400 + zone._end.seconds - dst
            if a > b:
                swap(a, b)
            if jan > last:
                _boundary(table, zone, jan, lo, hi, include_save)
            if a > max(jan, last) and a < next:
                _boundary(table, zone, a, lo, hi, include_save)
            if b > max(jan, last) and b < next:
                _boundary(table, zone, b, lo, hi, include_save)
    if include_save:
        # Calendar shifts need the DST saving at both the source and
        # candidate instants, even when a type change kept the UTC offset.
        # Append parallel (instant, saving) pairs for the same binary search.
        var stop = len(table)
        for i in range(len(zone._candidates), stop, 2):
            var instant = table[i]
            var save = zone.save_at(instant)
            if save < -86400 or save > 86400:
                return None
            table.append(instant)
            table.append(save)
    return ZoneRanges(table^, len(zone._candidates), 0, 0)


def zone_ranges(
    source: Series,
    name: String,
    options: String,
    *,
    source_only: Bool = False,
    shift_days: Int64 = 0,
) raises -> Optional[ZoneRanges]:
    var rate = source.dtype().per_second()
    # Cover the local calendar shift, both UTC offsets, a daylight
    # adjustment and the gap probe. Callers bound the shift to 372 days.
    var margin = rate * (
        (shift_days + 4) * 86400 if shift_days else Int64(172800)
    )
    var lo = Int64.max
    var hi = Int64.min
    for part in source.chunks():
        if not len(part):
            continue
        ref column = part._data[Column[Int64]]
        for row in range(len(part)):
            if column._valid(row):
                var wall = column._get(row)
                if wall <= Int64.min + margin or wall >= Int64.max - margin:
                    return None
                lo = min(lo, wall)
                hi = max(hi, wall)
    if lo > hi:
        lo = 0
        hi = 0
    # Source UTC -> local -> destination UTC can move by two full
    # offsets. Check tick arithmetic above and cover every lookup here.
    var original = source.dtype().time_zone()
    var pad = Int64(172800 if original else 86400)
    if shift_days:
        pad = (shift_days + 4) * 86400
    lo = lo // rate - pad
    hi = hi // rate + pad
    if source_only:
        return _ranges(original, lo, hi, shift_days != 0)
    var target = _ranges(name if name else String("UTC"), lo, hi)
    if not target:
        return None
    var result = target.take()
    if original:
        var source_ranges = _ranges(original, lo, hi)
        if not source_ranges:
            return None
        ref previous = source_ranges.value()
        # Source instants only need UTC -> offset, never candidate offsets.
        result.source_transitions = (
            len(previous.table) - previous.candidates
        ) // 2
        for i in range(previous.candidates, len(previous.table)):
            result.table.append(previous.table[i])
    var policy = UInt32(0)
    if options.startswith("null,"):
        policy = 1
    elif options.startswith("earliest,"):
        policy = 2
    elif options.startswith("latest,"):
        policy = 3
    if options.endswith(",null"):
        policy |= 4
    result.policy = policy
    return result^


def localized(
    region: LazyFrame,
    source: Series,
    output: String,
    dtype: DataType,
    zone: ZoneRanges,
    zero_copy: Bool,
) raises -> Tuple[DataFrame, HandoffTimings]:
    var times = HandoffTimings()
    var started = Int(perf_counter_ns())
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var ctx = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var rows = len(source)
    var entries = len(zone.table)
    var size = checked_mul(rows + entries, 8)
    var hold = _NativeReservation(
        scope, checked_mul(size, 2), owned=size, staging=size
    )
    var ticks = source.with_dtype(DataType.INT64)
    var input = _place[DType.int64](scope, ticks, zero_copy)
    var table = ctx.enqueue_create_buffer[DType.int64](entries)
    var result = ctx.enqueue_create_buffer[DType.int64](rows)
    var values = List[Int64](length=rows, fill=0)
    try:
        scope.enqueue_upload(ctx, table, zone.table.unsafe_ptr())
        times.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[resolve_wall_clock](
            input.values().create_sub_buffer[DType.int64](
                input.value_offset, rows
            ),
            table,
            UInt32(rows),
            dtype.per_second(),
            UInt32(zone.candidates),
            UInt32((entries - zone.candidates) // 2 - zone.source_transitions),
            UInt32(zone.source_transitions),
            zone.policy,
            result,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, result, values.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (input^, table^, result^, values^, hold^)
        raise error^
    _ = (input^, table^, result^)
    times.kernel_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](length=rows, fill=False)
    ref column = ticks._data[Column[Int64]]
    for i in range(rows):
        if column._valid(i):
            if values[i] == Int64.max:
                raise data_fault("Ambiguous or non-existent local time")
            valid[i] = values[i] != Int64.min
    var answer = Series(output, Column[Int64](values^, valid)).with_dtype(dtype)
    _ = hold^
    scope.mark_success()
    times.finish_ns = Int(perf_counter_ns()) - started
    return (DataFrame([answer^]), times^)
