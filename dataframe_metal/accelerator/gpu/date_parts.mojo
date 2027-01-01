"""Gregorian components of physical days and naive timestamp ticks."""
from max.gpu import global_idx
from .wall_clock import _offset, relocalize_seconds
from std.memory import Pointer, bitcast
from dataframe.time.calendar import (
    civil_from_days,
    days_from_civil,
    days_in_month,
    is_leap,
)
from dataframe.kernels.temporal import _iso_fields
from dataframe.expr import (
    DT_YEAR,
    DT_REPLACE,
    DT_MONTH,
    DT_MONTH_START,
    DT_MONTH_END,
    DT_DAY,
    DT_WEEKDAY,
    DT_HOUR,
    DT_MINUTE,
    DT_SECOND,
    DT_ISO_YEAR,
    DT_WEEK,
    DT_CENTURY,
    DT_MILLENNIUM,
    DT_DAYS_IN_MONTH,
    DT_IS_LEAP_YEAR,
    DT_ORDINAL_DAY,
    DT_MILLISECOND,
    DT_MICROSECOND,
    DT_NANOSECOND,
    DT_DATE,
    DT_REPLACE_TZ,
    DT_TIME,
)


def date_part(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    part: Int32,
    per_second: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    _write_part(values[unsafe_offset=row], row, part, per_second, output)


def zoned_date_part(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    table: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    part: Int32,
    rate: Int64,
    base: UInt32,
    transitions: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var ticks = values[unsafe_offset=row]
    # Only null payloads can be outside the host-checked range. Ignore
    # those before adding a UTC offset or calculating a calendar field.
    var boundary = part == DT_MONTH_START or part == DT_MONTH_END
    var margin = rate * Int64(34 * 86400 if boundary else 172800)
    if ticks <= Int64.min + margin or ticks >= Int64.max - margin:
        output[unsafe_offset=row] = 0
        return
    var offset = _offset(table, Int(base), Int(transitions), ticks // rate)
    if offset == Int64.max:
        output[unsafe_offset=row] = 0
        return
    if boundary:
        var original = ticks // rate
        var local = original + offset
        var date = civil_from_days(local // 86400)
        var target = Int64(1) if part == DT_MONTH_START else days_in_month(
            date[0], date[1]
        )
        var shifted = local + (target - date[2]) * 86400
        var instant = relocalize_seconds(
            table, Int(base), Int(transitions), shifted, original
        )
        if instant == Int64.max:
            output[unsafe_offset=row] = Int64.max
        else:
            output[unsafe_offset=row] = instant * rate + ticks % rate
        return
    _write_part(ticks + offset * rate, row, part, rate, output)


@always_inline
def _write_part(
    ticks: Int64,
    row: Int,
    part: Int32,
    per_second: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    if part == DT_REPLACE:
        var civil = civil_from_days(ticks)
        var year = civil[0]
        var month = civil[1]
        var day = civil[2]
        # Each field occupies a disjoint range in the scalar argument.
        if per_second >= 20000:
            day = per_second - 20000
        elif per_second >= 10000:
            month = per_second - 10000
        else:
            year = per_second
        if day > days_in_month(year, month):
            output[unsafe_offset=row] = Int64.min
        else:
            output[unsafe_offset=row] = days_from_civil(year, month, day)
        return
    if part == DT_REPLACE_TZ:
        # The host supplies offset ticks and checks valid rows for overflow.
        var utc = bitcast[DType.uint64](ticks) - bitcast[DType.uint64](
            per_second
        )
        output[unsafe_offset=row] = bitcast[DType.int64](utc)
        return
    var per_day = per_second * 86400
    if part == DT_TIME:
        output[unsafe_offset=row] = (ticks % per_day) * (
            1000000000 // per_second
        )
        return
    if (
        part == DT_MILLISECOND
        or part == DT_MICROSECOND
        or part == DT_NANOSECOND
    ):
        var nanos = (ticks % per_second) * (1000000000 // per_second)
        output[unsafe_offset=row] = (
            nanos // 1000000 if part
            == DT_MILLISECOND else nanos // 1000 if part
            == DT_MICROSECOND else nanos
        )
        return
    if part == DT_HOUR or part == DT_MINUTE or part == DT_SECOND:
        var seconds = (ticks % per_day) // per_second
        if part == DT_HOUR:
            output[unsafe_offset=row] = seconds // 3600
        elif part == DT_MINUTE:
            output[unsafe_offset=row] = (seconds // 60) % 60
        else:
            output[unsafe_offset=row] = seconds % 60
        return
    var days = ticks if per_day == 0 else ticks // per_day
    if part == DT_DATE:
        output[unsafe_offset=row] = days
        return
    if part == DT_WEEK or part == DT_ISO_YEAR:
        var iso = _iso_fields(days)
        output[unsafe_offset=row] = iso[0] if part == DT_ISO_YEAR else iso[1]
        return
    if part == DT_WEEKDAY:
        output[unsafe_offset=row] = ((days % 7 + 3) % 7) + 1
        return
    var date = civil_from_days(days)
    if part == DT_MONTH_START or part == DT_MONTH_END:
        var target_day = Int64(1) if part == DT_MONTH_START else days_in_month(
            date[0], date[1]
        )
        # The day displacement is at most 30 days at any resolution.
        # Add in unsigned storage. The host checks the direction to
        # distinguish Int64 wraparound from a valid change of month day.
        var delta = (target_day - date[2]) * (per_day if per_day else Int64(1))
        var moved = bitcast[DType.uint64](ticks) + bitcast[DType.uint64](delta)
        output[unsafe_offset=row] = bitcast[DType.int64](moved)
        return
    if part == DT_CENTURY:
        output[unsafe_offset=row] = (date[0] - 1) // 100 + 1
    elif part == DT_MILLENNIUM:
        output[unsafe_offset=row] = (date[0] - 1) // 1000 + 1
    elif part == DT_DAYS_IN_MONTH:
        output[unsafe_offset=row] = days_in_month(date[0], date[1])
    elif part == DT_IS_LEAP_YEAR:
        output[unsafe_offset=row] = Int64(is_leap(date[0]))
    elif part == DT_ORDINAL_DAY:
        var ordinal = date[2]
        for month in range(1, Int(date[1])):
            ordinal += days_in_month(date[0], Int64(month))
        output[unsafe_offset=row] = ordinal
    elif part == DT_YEAR:
        output[unsafe_offset=row] = date[0]
    elif part == DT_MONTH:
        output[unsafe_offset=row] = date[1]
    elif part == DT_DAY:
        output[unsafe_offset=row] = date[2]
    else:
        output[unsafe_offset=row] = (date[1] - 1) // 3 + 1


def duration_total(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    divide: Int64,
    multiply: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    """Apply the CPU TotalUnits scale. Negative fractions truncate toward zero."""
    var row = global_idx.x
    if row >= Int(rows):
        return
    var value = values[unsafe_offset=row]
    if divide > 0:
        var whole = value // divide
        if value < 0 and value % divide != 0:
            whole += 1
        output[unsafe_offset=row] = whole
    else:
        # Preserve the low 64 bits even for finer units at the Int64 limits.
        var product = bitcast[DType.uint64](value) * UInt64(multiply)
        output[unsafe_offset=row] = bitcast[DType.int64](product)


def epoch_ticks(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    divisor: Int64,
    multiply: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var value = values[unsafe_offset=row]
    if multiply > 0:
        # The host checks for signed overflow on valid source ticks.
        var product = bitcast[DType.uint64](value) * UInt64(multiply)
        output[unsafe_offset=row] = bitcast[DType.int64](product)
    else:
        # Epoch conversion floors negative ticks. Duration totals truncate.
        output[unsafe_offset=row] = value // divisor
