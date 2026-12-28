"""Integer-only business-day membership and aligned date-count kernels."""
from max.gpu import global_idx
from std.memory import Pointer


def _weekday_index(day: Int64) -> Int:
    var remainder = day % 7
    if remainder < 0:
        remainder += 7
    return Int((remainder + 3) % 7)


def _is_weekday(day: Int64, week_mask: UInt8) -> Bool:
    var index = _weekday_index(day)
    return (week_mask & (UInt8(1) << UInt8(index))) != 0


def _date_days(value: Int64, per_day: Int64) -> Int64:
    if per_day == 0:
        return value
    return value // per_day


def is_business_day_rows(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    rows: UInt32,
    per_day: Int64,
    week_mask: UInt8,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var day = _date_days(values[unsafe_offset=Int(value_offset) + row], per_day)
    output[unsafe_offset=row] = UInt8(_is_weekday(day, week_mask))


def _week_count(start: Int64, end: Int64, week_mask: UInt8) -> Int64:
    var span = end - start
    var days = Int64(0)
    for index in range(7):
        if (week_mask & (UInt8(1) << UInt8(index))) != 0:
            days += 1
    var count = (span // 7) * days
    var tail = span % 7
    for index in range(Int(tail)):
        var weekday = (_weekday_index(start) + index) % 7
        if (week_mask & (UInt8(1) << UInt8(weekday))) != 0:
            count += 1
    return count


def business_day_count_rows(
    starts: Pointer[Int64, UntrackedOrigin[mut=False]],
    ends: Pointer[Int64, UntrackedOrigin[mut=False]],
    start_offset: UInt64,
    end_offset: UInt64,
    rows: UInt32,
    week_mask: UInt8,
    add_days: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var start = starts[unsafe_offset=Int(start_offset) + row]
    var end = ends[unsafe_offset=Int(end_offset) + row]
    if add_days:
        # Admission bounds both operands to Int32 for safe intermediate sums.
        var weekday = _weekday_index(start)
        if weekday >= 5:
            if week_mask:
                start += Int64(7 - weekday)
                weekday = 0
            else:
                start -= Int64(weekday - 4)
                weekday = 4
        var position = Int64(weekday) + end
        var weeks = position // 5
        if position - weeks * 5 < 0:
            weeks -= 1
        output[unsafe_offset=row] = start + end + weeks * 2
        return
    # The CPU takes the nonnegative difference in either direction.
    # Signal an unrepresentable span without overflowing signed arithmetic.
    var first = min(start, end)
    var last = max(start, end)
    if first < 0 and last > Int64.max + first:
        output[unsafe_offset=row] = Int64.min
        return
    if start <= end:
        output[unsafe_offset=row] = _week_count(start, end, week_mask)
    else:
        var count = -_week_count(end, start, week_mask)
        count += Int64(_is_weekday(end, week_mask))
        count -= Int64(_is_weekday(start, week_mask))
        output[unsafe_offset=row] = count
