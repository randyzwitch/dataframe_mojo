"""Gregorian components of physical days and naive timestamp ticks."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.time.calendar import civil_from_days, days_in_month, is_leap
from dataframe.kernels.temporal import _iso_fields
from dataframe.expr import (
    DT_YEAR,
    DT_MONTH,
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
    var ticks = values[unsafe_offset=row]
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
"""Whole duration units with truncation toward zero and overflow flags."""
from max.gpu import global_idx
from std.memory import Pointer, bitcast


def duration_total(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    per_second: Int64,
    unit: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var present = nullable == 0 or (
        (bits[unsafe_offset=Int((bit_offset + UInt64(row)) >> 3)]
        >> UInt8((bit_offset + UInt64(row)) & 7))
        & 1
    ) != 0
    if not present:
        output[unsafe_offset=Int(row)] = 0
        status[unsafe_offset=Int(row)] = 0
        return
    var nanos_per_unit = Int64(1)
    if unit == 0:
        nanos_per_unit = 86400000000000
    elif unit == 1:
        nanos_per_unit = 3600000000000
    elif unit == 2:
        nanos_per_unit = 60000000000
    elif unit == 3:
        nanos_per_unit = 1000000000
    elif unit == 4:
        nanos_per_unit = 1000000
    elif unit == 5:
        nanos_per_unit = 1000
    var nanos_per_tick = Int64(1000000000) // per_second
    var value = values[unsafe_offset=Int(row)]
    if nanos_per_unit >= nanos_per_tick:
        var divisor = nanos_per_unit // nanos_per_tick
        var result = value // divisor
        if value < 0 and value % divisor != 0:
            result += 1
        output[unsafe_offset=Int(row)] = result
        status[unsafe_offset=Int(row)] = 1
    else:
        var multiplier = nanos_per_tick // nanos_per_unit
        var high = Int64.max // multiplier
        var low = Int64.min // multiplier
        if Int64.min % multiplier != 0:
            low += 1
        if value < low or value > high:
            output[unsafe_offset=Int(row)] = 0
            status[unsafe_offset=Int(row)] = 2
        else:
            output[unsafe_offset=Int(row)] = value * multiplier
            status[unsafe_offset=Int(row)] = 1
