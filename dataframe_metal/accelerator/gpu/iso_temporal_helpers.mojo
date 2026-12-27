"""Shared ASCII Gregorian date and clock parsers for Metal string kernels."""
from std.memory import Pointer

comptime Bytes = Pointer[UInt8, UntrackedOrigin[mut=False]]


@always_inline
def calendar_days(year: Int64, month: Int64, day: Int64) -> Tuple[Int64, Bool]:
    if month < 1 or month > 12:
        return (0, False)
    var limit = Int64(31)
    if month == 4 or month == 6 or month == 9 or month == 11:
        limit = 30
    elif month == 2:
        var leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
        limit = 29 if leap else 28
    if day < 1 or day > limit:
        return (0, False)
    var y = year - (Int64(1) if month <= 2 else Int64(0))
    # Bias before division so negative years use the same floor-era split.
    var era = (y + 1000000) // 400 - 2500
    var yoe = y - era * 400
    var mp = (month + 9) % 12
    var doy = (153 * mp + 2) // 5 + day - 1
    var doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return (era * 146097 + doe - 719468, True)


@always_inline
def clock_nanos(source: Bytes, base: Int, size: Int) -> Tuple[Int64, Bool]:
    if size < 5 or size > 18:
        return (0, False)
    var good = source[unsafe_offset=base + 2] == 58
    var hour = Int64(0)
    var minute = Int64(0)
    var second = Int64(0)
    for pos in range(5):
        if pos == 2:
            continue
        var byte = source[unsafe_offset=base + pos]
        if byte < 48 or byte > 57:
            good = False
        else:
            var digit = Int64(byte - 48)
            if pos < 2:
                hour = hour * 10 + digit
            else:
                minute = minute * 10 + digit
    var nanos = Int64(0)
    if size > 5:
        if size < 8 or source[unsafe_offset=base + 5] != 58:
            good = False
        else:
            for pos in range(6, 8):
                var byte = source[unsafe_offset=base + pos]
                if byte < 48 or byte > 57:
                    good = False
                else:
                    second = second * 10 + Int64(byte - 48)
            if size > 8:
                if size < 10 or source[unsafe_offset=base + 8] != 46:
                    good = False
                else:
                    var digits = size - 9
                    if digits < 1 or digits > 9:
                        good = False
                    else:
                        for pos in range(9, size):
                            var byte = source[unsafe_offset=base + pos]
                            if byte < 48 or byte > 57:
                                good = False
                            else:
                                nanos = nanos * 10 + Int64(byte - 48)
                        for _ in range(9 - digits):
                            nanos *= 10
    if hour > 23 or minute > 59 or second > 59:
        good = False
    return (((hour * 60 + minute) * 60 + second) * 1000000000 + nanos, good)


@always_inline
def parse_day(source: Bytes, left: Int, right: Int) -> Tuple[Int64, Bool]:
    if right - left < 10 or right - left > 13:
        return (0, False)
    var base = left
    var negative = source[unsafe_offset=base] == 45
    if negative or source[unsafe_offset=base] == 43:
        base += 1
    var digits = Int(right) - base - 6
    if digits < 4 or digits > 6:
        return (0, False)
    var good = (
        source[unsafe_offset=base + digits] == 45
        and source[unsafe_offset=base + digits + 3] == 45
    )
    var year = Int64(0)
    var month = Int64(0)
    var day = Int64(0)
    for pos in range(digits + 6):
        if pos == digits or pos == digits + 3:
            continue
        var byte = source[unsafe_offset=base + pos]
        if byte < 48 or byte > 57:
            good = False
            break
        var digit = Int64(byte - 48)
        if pos < digits:
            year = year * 10 + digit
        elif pos < digits + 3:
            month = month * 10 + digit
        else:
            day = day * 10 + digit
    if negative:
        year = -year
    if not good:
        return (0, False)
    return calendar_days(year, month, day)
