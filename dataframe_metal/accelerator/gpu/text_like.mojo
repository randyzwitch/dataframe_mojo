"""UTF-8 SQL LIKE matching over bounded Arrow string windows."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid


def utf8_like(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt32,
    has_validity: UInt32,
    pattern: Pointer[UInt8, UntrackedOrigin[mut=False]],
    pattern_len: UInt32,
    rows: UInt32,
    byte_count: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    output[unsafe_offset=row] = 0
    if has_validity and not _valid(validity, validity_offset, row):
        return
    var first = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row] - first
    var right = offsets[unsafe_offset=row + 1] - first
    if left < 0 or right < left or right > byte_count:
        return
    var length = Int(right - left)
    var width = Int(pattern_len)
    var text_at = 0
    var pattern_at = 0
    var star = -1
    var retry = 0
    var matched = True
    while text_at < length:
        if pattern_at < width and pattern[unsafe_offset=pattern_at] == 37:
            star = pattern_at
            pattern_at += 1
            retry = text_at
        elif pattern_at < width and pattern[unsafe_offset=pattern_at] == 95:
            # A wildcard consumes exactly one UTF-8 code point.
            text_at += 1
            while (
                text_at < length
                and (data[unsafe_offset=Int(left) + text_at] & 192) == 128
            ):
                text_at += 1
            pattern_at += 1
        elif (
            pattern_at < width
            and pattern[unsafe_offset=pattern_at]
            == data[unsafe_offset=Int(left) + text_at]
        ):
            text_at += 1
            pattern_at += 1
        elif star >= 0:
            pattern_at = star + 1
            retry += 1
            while (
                retry < length
                and (data[unsafe_offset=Int(left) + retry] & 192) == 128
            ):
                retry += 1
            text_at = retry
        else:
            matched = False
            break
    if matched:
        while pattern_at < width and pattern[unsafe_offset=pattern_at] == 37:
            pattern_at += 1
        matched = pattern_at == width
    output[unsafe_offset=row] = UInt8(matched)
