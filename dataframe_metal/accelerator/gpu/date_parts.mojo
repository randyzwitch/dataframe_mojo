"""Gregorian components of physical days and naive timestamp ticks."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.time.calendar import civil_from_days
from dataframe.expr import (
    DT_YEAR,
    DT_MONTH,
    DT_DAY,
    DT_WEEKDAY,
    DT_HOUR,
    DT_MINUTE,
    DT_SECOND,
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
    if part == DT_WEEKDAY:
        output[unsafe_offset=row] = ((days % 7 + 3) % 7) + 1
        return
    var date = civil_from_days(days)
    if part == DT_YEAR:
        output[unsafe_offset=row] = date[0]
    elif part == DT_MONTH:
        output[unsafe_offset=row] = date[1]
    elif part == DT_DAY:
        output[unsafe_offset=row] = date[2]
    else:
        output[unsafe_offset=row] = (date[1] - 1) // 3 + 1
