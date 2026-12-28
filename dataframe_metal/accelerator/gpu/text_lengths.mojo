"""Lengths and indexed bytes from window-relative offsets."""
from max.gpu import global_idx
from .text_padding import count_utf8
from std.memory import Pointer


def text_lengths(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    characters: UInt32,
    get_byte: UInt32,
    index: Int64,
    extent: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var first = offsets[]
    var start = offsets[unsafe_offset=row]
    var end = offsets[unsafe_offset=row + 1]
    if start < first or end < start or end - first > extent:
        output[unsafe_offset=row] = -1
        return
    var count = end - start
    if get_byte:
        # Add only for negative indices so both Int64 endpoints are safe.
        var at = count + index if index < 0 else index
        if at < 0 or at >= count:
            output[unsafe_offset=row] = -2
        else:
            output[unsafe_offset=row] = Int64(
                data[unsafe_offset=Int(start - first + at)]
            )
        return
    if characters:
        count = count_utf8(data, Int(start - first), Int(end - first))
    output[unsafe_offset=row] = count


def category_lengths[
    D: DType
](
    codes: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    table: Pointer[Int64, UntrackedOrigin[mut=False]],
    output: Pointer[Int64, MutUntrackedOrigin],
    rows: UInt32,
    count: UInt32,
):
    var row = global_idx.x
    if row < Int(rows):
        var code = UInt32(codes[unsafe_offset=row])
        if code < count:
            output[unsafe_offset=row] = table[unsafe_offset=Int(code)]
        else:
            output[unsafe_offset=row] = -1


@always_inline
def _hex_digit(n: UInt8) -> UInt8:
    return n + 48 if n < 10 else n + 87


@always_inline
def _hex_value(byte: UInt8) -> UInt8:
    if byte >= 48 and byte <= 57:
        return byte - 48
    var lower = byte | 32
    if lower >= 97 and lower <= 102:
        return lower - 87
    return 255


def hex_rows(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    extent: Int64,
    decode: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var first = offsets[]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < first or right < left or right - first > extent:
        if decode:
            output[unsafe_offset=Int(extent) // 2 + row] = 2
        return
    var start = Int(left - first)
    var end = Int(right - first)
    if decode:
        # floor(start / 2) gives disjoint ranges even if earlier rows
        # are odd-sized. Status bytes occupy the final rows bytes.
        var status = Int(extent) // 2 + row
        output[unsafe_offset=status] = 0
        if (end - start) % 2:
            return
        for i in range(start, end, 2):
            var hi = _hex_value(data[unsafe_offset=i])
            var lo = _hex_value(data[unsafe_offset=i + 1])
            if hi > 15 or lo > 15:
                return
            output[unsafe_offset=i // 2] = (hi << 4) | lo
        output[unsafe_offset=status] = 1
    else:
        for i in range(start, end):
            var byte = data[unsafe_offset=i]
            output[unsafe_offset=i * 2] = _hex_digit(byte >> 4)
            output[unsafe_offset=i * 2 + 1] = _hex_digit(byte & 15)


def text_case(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    extent: Int64,
    uppercase: UInt32,
    titlecase: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var first = offsets[]
    var start = offsets[unsafe_offset=row]
    var end = offsets[unsafe_offset=row + 1]
    if start < first or end < start or end - first > extent:
        return
    var previous_letter = False
    var latin_lead = False
    for at in range(Int(start - first), Int(end - first)):
        var byte = data[unsafe_offset=at]
        var upper = uppercase != 0 or (titlecase != 0 and not previous_letter)
        previous_letter = (byte >= 65 and byte <= 90) or (
            byte >= 97 and byte <= 122
        )
        if upper and byte >= 97 and byte <= 122:
            byte -= 32
        elif not upper and byte >= 65 and byte <= 90:
            byte += 32
        elif latin_lead and (
            (byte >= 0x80 and byte <= 0x96) or (byte >= 0x98 and byte <= 0x9E)
        ):
            # U+00C0..U+00DE except multiplication sign U+00D7.
            byte += 32
        latin_lead = uppercase == 0 and titlecase == 0 and byte == 0xC3
        output[unsafe_offset=at] = byte


def text_slice_bounds(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    characters: UInt32,
    index: Int64,
    length: Int64,
    extent: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    """Two relative byte positions per row, packed into one machine word."""
    var row = global_idx.x
    if row >= Int(rows):
        return
    var first = offsets[]
    var start = offsets[unsafe_offset=row]
    var end = offsets[unsafe_offset=row + 1]
    if start < first or end < start or end - first > extent:
        output[unsafe_offset=row] = -1
        return
    var size = end - start
    var left = Int64(0)
    var right = size
    if characters:
        var base = Int(start - first)
        # Walk backwards for a tail so a short suffix of a long value
        # never needs a full character count. A code point starts at a
        # byte outside the UTF-8 continuation range.
        if index < 0:
            left = size
            var remaining = index
            while left > 0 and remaining < 0:
                left -= 1
                if (data[unsafe_offset=base + Int(left)] & 0xC0) != 0x80:
                    remaining += 1
        else:
            var remaining = index
            while left < size and remaining > 0:
                left += 1
                if (
                    left == size
                    or (data[unsafe_offset=base + Int(left)] & 0xC0) != 0x80
                ):
                    remaining -= 1
        if length >= 0:
            right = left
            var remaining = length
            while right < size and remaining > 0:
                right += 1
                if (
                    right == size
                    or (data[unsafe_offset=base + Int(right)] & 0xC0) != 0x80
                ):
                    remaining -= 1
    else:
        # Binary slices clip both endpoints independently. A start before
        # the first byte consumes part of a finite requested length.
        var pos = size + index if index < 0 else index
        left = min(size, max(Int64(0), pos))
        if length >= 0 and pos < size:
            right = max(left, min(size, pos + length))
    output[unsafe_offset=row] = (left << 32) | right
