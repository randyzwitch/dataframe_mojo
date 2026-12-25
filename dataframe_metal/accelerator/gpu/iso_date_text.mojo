"""Parse ISO dates with four to six year digits and an optional sign."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid


def iso_date_text(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    source: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt32,
    has_validity: UInt32,
    rows: UInt32,
    byte_count: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
    valid: Pointer[UInt8, MutUntrackedOrigin],
    failure: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    output[unsafe_offset=row] = 0
    valid[unsafe_offset=row] = 0
    failure[unsafe_offset=row] = 0
    if has_validity and not _valid(validity, validity_offset, row):
        return
    var first = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row] - first
    var right = offsets[unsafe_offset=row + 1] - first
    var size = right - left
    if left < 0 or right > byte_count or size < 10 or size > 13:
        failure[unsafe_offset=row] = 1
        return
    var base = Int(left)
    var negative = source[unsafe_offset=base] == 45
    if negative or source[unsafe_offset=base] == 43:
        base += 1
    var digits = Int(right) - base - 6
    if digits < 4 or digits > 6:
        failure[unsafe_offset=row] = 1
        return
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
    if month < 1 or month > 12:
        good = False
    if good:
        var limit = Int64(31)
        if month == 4 or month == 6 or month == 9 or month == 11:
            limit = 30
        elif month == 2:
            var leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
            limit = 29 if leap else 28
        if day < 1 or day > limit:
            good = False
    if good:
        var y = year - (Int64(1) if month <= 2 else Int64(0))
        # Bias by a whole number of eras to divide nonnegative years
        # even for January and February of year -999999.
        var era = (y + 1000000) // 400 - 2500
        var yoe = y - era * 400
        var mp = (month + 9) % 12
        var doy = (153 * mp + 2) // 5 + day - 1
        var doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
        output[unsafe_offset=row] = era * 146097 + doe - 719468
        valid[unsafe_offset=row] = 1
    else:
        failure[unsafe_offset=row] = 1
