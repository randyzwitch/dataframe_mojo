"""Device parser for strict ASCII integer text in bases 2 through 36."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid


def parse_integer_text(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt32,
    has_validity: UInt32,
    rows: UInt32,
    byte_count: Int64,
    base: UInt32,
    cutoff: UInt64,
    last_digit: UInt64,
    output: Pointer[Int64, MutUntrackedOrigin],
    output_validity: Pointer[UInt8, MutUntrackedOrigin],
    failures: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    output[unsafe_offset=row] = 0
    output_validity[unsafe_offset=row] = 0
    failures[unsafe_offset=row] = 0
    if has_validity != 0 and not _valid(validity, validity_offset, row):
        return
    var first = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < first or right < left or right - first > byte_count:
        failures[unsafe_offset=row] = 1
        return
    var start = Int(left - first)
    var end = Int(right - first)
    var negative = False
    if start < end and (
        data[unsafe_offset=start] == 43 or data[unsafe_offset=start] == 45
    ):
        negative = data[unsafe_offset=start] == 45
        start += 1
    if start == end:
        failures[unsafe_offset=row] = 1
        return
    # Accumulate up to 2^63, permitting the endpoint only for negatives.
    var radix = UInt64(base)
    var magnitude = UInt64(0)
    while start < end:
        var byte = data[unsafe_offset=start]
        var digit = 99
        if byte >= 48 and byte <= 57:
            digit = Int(byte) - 48
        elif byte >= 65 and byte <= 90:
            digit = Int(byte) - 55
        elif byte >= 97 and byte <= 122:
            digit = Int(byte) - 87
        if (
            digit >= Int(base)
            or magnitude > cutoff
            or (magnitude == cutoff and UInt64(digit) > last_digit)
        ):
            failures[unsafe_offset=row] = 1
            return
        magnitude = magnitude * radix + UInt64(digit)
        start += 1
    var parsed = Int64(0)
    if negative:
        if magnitude == UInt64(9223372036854775808):
            parsed = Int64.min
        else:
            parsed = -Int64(magnitude)
    else:
        if magnitude == UInt64(9223372036854775808):
            failures[unsafe_offset=row] = 1
            return
        parsed = Int64(magnitude)
    output[unsafe_offset=row] = parsed
    output_validity[unsafe_offset=row] = 1
