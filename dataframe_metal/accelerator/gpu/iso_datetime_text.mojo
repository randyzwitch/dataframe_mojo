"""Parse supported naive ISO datetime strings to native ticks."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid
from .iso_temporal_helpers import parse_day, clock_nanos


def iso_datetime_text(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    source: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt32,
    has_validity: UInt32,
    rows: UInt32,
    byte_count: Int64,
    per_second: Int64,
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
    if left < 0 or right > byte_count or size < 10 or size > 38:
        failure[unsafe_offset=row] = 1
        return
    failure[unsafe_offset=row] = 1
    var base = Int(left)
    var end = Int(right)
    var date_end = base
    while date_end < end and date_end - base < 13:
        var byte = source[unsafe_offset=date_end]
        if byte == 84 or byte == 32:
            break
        date_end += 1
    var days, date_ok = parse_day(source, base, date_end)
    if not date_ok:
        return
    var nanos = Int64(0)
    var offset = Int64(0)
    if date_end < end:
        var sep = source[unsafe_offset=date_end]
        if sep != 84 and sep != 32:
            return
        var clock = date_end + 1
        var zone = clock
        while zone < end:
            var byte = source[unsafe_offset=zone]
            if byte == 90 or byte == 122 or byte == 43 or byte == 45:
                break
            zone += 1
        var value, clock_ok = clock_nanos(source, clock, zone - clock)
        if not clock_ok:
            return
        nanos = value
        if zone < end:
            var marker = source[unsafe_offset=zone]
            if marker == 90 or marker == 122:
                if zone + 1 != end:
                    return
            else:
                var width = end - zone
                if width != 3 and width != 5 and width != 6:
                    return
                var hours = Int64(0)
                var minutes = Int64(0)
                for i in range(1, width):
                    var digit = source[unsafe_offset=zone + i]
                    if i == 3 and width == 6:
                        if digit != 58:
                            return
                        continue
                    if digit < 48 or digit > 57:
                        return
                    if i < 3:
                        hours = hours * 10 + Int64(digit - 48)
                    else:
                        minutes = minutes * 10 + Int64(digit - 48)
                if hours > 23 or minutes > 59:
                    return
                offset = (hours * 60 + minutes) * 60 * per_second
                if marker == 45:
                    offset = -offset
    # Match the two CPU checks: local ticks first, then UTC adjustment.
    # The lower endpoint may be inside a day whose midnight overflows.
    var day_ticks = per_second * 86400
    var last = Int64.max // day_ticks
    var rest = Int64.max % day_ticks
    var within = nanos // (1000000000 // per_second)
    if days < -last - 1 or days > last:
        return
    if (days == last and within > rest) or (
        days == -last - 1 and within < day_ticks - rest - 1
    ):
        return
    var ticks = Int64(UInt64(days) * UInt64(day_ticks) + UInt64(within))
    if offset > 0 and ticks < Int64.min + offset:
        return
    if offset < 0 and ticks > Int64.max + offset:
        return
    output[unsafe_offset=row] = ticks - offset
    valid[unsafe_offset=row] = 1
    failure[unsafe_offset=row] = 0
