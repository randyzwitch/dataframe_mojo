"""Format native Date rows into a fixed-width UTF-8 pattern on Metal."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.time.calendar import civil_from_days, days_in_month


@always_inline
def _digit(value: Int64, place: Int) -> UInt8:
    var divisor = Int64(1)
    for _ in range(place):
        divisor *= 10
    return UInt8(48 + (value // divisor) % 10)


def date_format_fixed(
    days: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    tokens: Pointer[Int32, UntrackedOrigin[mut=False]],
    width: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var day_count = days[unsafe_offset=row]
    # Nulls may carry arbitrary physical days. They are discarded on output.
    if day_count < -719528 or day_count > 2932896:
        day_count = 0
    var date = civil_from_days(day_count)
    var ordinal = date[2]
    for month in range(1, Int(date[1])):
        ordinal += days_in_month(date[0], Int64(month))
    var weekday = (day_count % 7 + 3) % 7
    if weekday < 0:
        weekday += 7
    weekday += 1
    var base = row * Int(width)
    for pos in range(Int(width)):
        var token = Int(tokens[unsafe_offset=pos])
        if token < 256:
            output[unsafe_offset=base + pos] = UInt8(token)
        elif token >= 256 and token <= 259:
            var place = 3 - (token - 256)
            output[unsafe_offset=base + pos] = _digit(date[0], place)
        elif token >= 260 and token <= 261:
            var place = 1 - (token - 260)
            output[unsafe_offset=base + pos] = _digit(date[0] % 100, place)
        elif token >= 262 and token <= 263:
            var place = 1 - (token - 262)
            output[unsafe_offset=base + pos] = _digit(date[1], place)
        elif token >= 264 and token <= 265:
            var place = 1 - (token - 264)
            output[unsafe_offset=base + pos] = _digit(date[2], place)
        elif token >= 266 and token <= 268:
            var place = 2 - (token - 266)
            output[unsafe_offset=base + pos] = _digit(ordinal, place)
        elif token == 269:
            output[unsafe_offset=base + pos] = UInt8(48 + weekday)
        elif token == 270:
            output[unsafe_offset=base + pos] = UInt8(32) if date[
                2
            ] < 10 else _digit(date[2], 1)
        elif token == 271:
            output[unsafe_offset=base + pos] = _digit(date[2], 0)
