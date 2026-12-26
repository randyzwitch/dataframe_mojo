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
