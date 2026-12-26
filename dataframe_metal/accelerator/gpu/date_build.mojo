"""Exact Gregorian date construction from native Int32 calendar fields."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.time.calendar import days_from_civil


def date_days_int32(
    years: Pointer[Int32, UntrackedOrigin[mut=False]],
    months: Pointer[Int32, UntrackedOrigin[mut=False]],
    days: Pointer[Int32, UntrackedOrigin[mut=False]],
    year_offset: UInt64,
    month_offset: UInt64,
    day_offset: UInt64,
    rows: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var year = Int64(years[unsafe_offset=Int(year_offset) + row])
    var month = Int64(months[unsafe_offset=Int(month_offset) + row])
    var day = Int64(days[unsafe_offset=Int(day_offset) + row])
    output[unsafe_offset=row] = days_from_civil(year, month, day)


def time_ns_int32(
    hours: Pointer[Int32, UntrackedOrigin[mut=False]],
    minutes: Pointer[Int32, UntrackedOrigin[mut=False]],
    seconds: Pointer[Int32, UntrackedOrigin[mut=False]],
    microseconds: Pointer[Int32, UntrackedOrigin[mut=False]],
    hour_offset: UInt64,
    minute_offset: UInt64,
    second_offset: UInt64,
    microsecond_offset: UInt64,
    hour_is_column: UInt32,
    minute_is_column: UInt32,
    second_is_column: UInt32,
    microsecond_is_column: UInt32,
    hour_literal: Int64,
    minute_literal: Int64,
    second_literal: Int64,
    microsecond_literal: Int64,
    rows: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var hour = (
        Int64(hours[unsafe_offset=Int(hour_offset) + row]) if hour_is_column
        != 0 else hour_literal
    )
    var minute = (
        Int64(
            minutes[unsafe_offset=Int(minute_offset) + row]
        ) if minute_is_column
        != 0 else minute_literal
    )
    var second = (
        Int64(
            seconds[unsafe_offset=Int(second_offset) + row]
        ) if second_is_column
        != 0 else second_literal
    )
    var microsecond = (
        Int64(
            microseconds[unsafe_offset=Int(microsecond_offset) + row]
        ) if microsecond_is_column
        != 0 else microsecond_literal
    )
    output[unsafe_offset=row] = (
        (hour * 60 + minute) * 60 + second
    ) * 1000000000 + microsecond * 1000


def datetime_ticks_int32(
    years: Pointer[Int32, UntrackedOrigin[mut=False]],
    months: Pointer[Int32, UntrackedOrigin[mut=False]],
    days: Pointer[Int32, UntrackedOrigin[mut=False]],
    hours: Pointer[Int32, UntrackedOrigin[mut=False]],
    minutes: Pointer[Int32, UntrackedOrigin[mut=False]],
    seconds: Pointer[Int32, UntrackedOrigin[mut=False]],
    microseconds: Pointer[Int32, UntrackedOrigin[mut=False]],
    year_offset: UInt64,
    month_offset: UInt64,
    day_offset: UInt64,
    hour_offset: UInt64,
    minute_offset: UInt64,
    second_offset: UInt64,
    microsecond_offset: UInt64,
    year_is_column: UInt32,
    month_is_column: UInt32,
    day_is_column: UInt32,
    hour_is_column: UInt32,
    minute_is_column: UInt32,
    second_is_column: UInt32,
    microsecond_is_column: UInt32,
    year_literal: Int64,
    month_literal: Int64,
    day_literal: Int64,
    hour_literal: Int64,
    minute_literal: Int64,
    second_literal: Int64,
    microsecond_literal: Int64,
    per_second: Int64,
    rows: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var year = (
        Int64(years[unsafe_offset=Int(year_offset) + row]) if year_is_column
        != 0 else year_literal
    )
    var month = (
        Int64(months[unsafe_offset=Int(month_offset) + row]) if month_is_column
        != 0 else month_literal
    )
    var day = (
        Int64(days[unsafe_offset=Int(day_offset) + row]) if day_is_column
        != 0 else day_literal
    )
    var hour = (
        Int64(hours[unsafe_offset=Int(hour_offset) + row]) if hour_is_column
        != 0 else hour_literal
    )
    var minute = (
        Int64(
            minutes[unsafe_offset=Int(minute_offset) + row]
        ) if minute_is_column
        != 0 else minute_literal
    )
    var second = (
        Int64(
            seconds[unsafe_offset=Int(second_offset) + row]
        ) if second_is_column
        != 0 else second_literal
    )
    var microsecond = (
        Int64(
            microseconds[unsafe_offset=Int(microsecond_offset) + row]
        ) if microsecond_is_column
        != 0 else microsecond_literal
    )
    var civil_days = days_from_civil(year, month, day)
    var whole_seconds = civil_days * 86400 + hour * 3600 + minute * 60 + second
    var fraction = microsecond * 1000 // (1000000000 // per_second)
    output[unsafe_offset=row] = whole_seconds * per_second + fraction
