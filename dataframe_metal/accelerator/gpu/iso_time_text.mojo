"""Parse CPU-compatible ISO times to Int64 nanoseconds without floats."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid


def iso_time_text(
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
    if left < 0 or right > byte_count or size < 5 or size > 18:
        failure[unsafe_offset=row] = 1
        return
    var base = Int(left)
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
                        for pos in range(9, Int(size)):
                            var byte = source[unsafe_offset=base + pos]
                            if byte < 48 or byte > 57:
                                good = False
                            else:
                                nanos = nanos * 10 + Int64(byte - 48)
                        for _ in range(9 - digits):
                            nanos *= 10
    if hour > 23 or minute > 59 or second > 59:
        good = False
    if good:
        output[unsafe_offset=row] = (
            (hour * 60 + minute) * 60 + second
        ) * 1000000000 + nanos
        valid[unsafe_offset=row] = 1
    else:
        failure[unsafe_offset=row] = 1
