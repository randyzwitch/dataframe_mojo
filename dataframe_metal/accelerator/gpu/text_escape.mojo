"""Emit an optional prefix and the original byte into disjoint slots."""
from max.gpu import global_idx
from std.memory import Pointer


def escape_bytes(
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    extent: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(extent):
        return
    var b = data[unsafe_offset=i]
    var meta = (
        b == 35
        or b == 36
        or b == 38
        or (b >= 40 and b <= 43)
        or b == 45
        or b == 46
        or b == 63
        or (b >= 91 and b <= 94)
        or (b >= 123 and b <= 126)
    )
    output[unsafe_offset=2 * i] = UInt8(92 if meta else 0)
    output[unsafe_offset=2 * i + 1] = b


# In U+00C0..U+00FF the accented capital and small letters are offset by
# 32. Each canonical decomposition is ASCII plus a single U+03xx mark.
# No combining character in the input range needs canonical reordering.
def _latin_pair(tail: UInt8) -> Tuple[UInt8, UInt8]:
    var index = Int(tail) & 31
    var lower = Int(tail) & 32
    var base = 0
    var mark = 0
    if index <= 5:
        base = 65
        mark = 10 if index == 5 else index
    elif index == 7:
        base = 67
        mark = 39
    elif 8 <= index <= 15:
        base = 69 if index < 12 else 73
        mark = index & 3
        if mark == 3:
            mark = 8
    elif index == 17:
        base = 78
        mark = 3
    elif 18 <= index <= 22:
        base = 79
        mark = index - 18
    elif 25 <= index <= 28:
        base = 85
        mark = 8 if index == 28 else index - 25
    elif index == 29 or (index == 31 and lower != 0):
        base = 89
        mark = 1 if index == 29 else 8
    else:
        return (UInt8(0), UInt8(0))
    if mark == 4:
        mark = 8
    return (UInt8(base + lower), UInt8(128 + mark))


@always_inline
def _lower_pair(lead: UInt8, tail: UInt8, second: Bool) -> UInt8:
    var cp = (Int(lead & 31) << 6) | Int(tail & 63)
    # Match Mojo 1.3 String.lower(), including U+03A3 -> U+03C3
    # regardless of position in a word. Both lanes read the original pair.
    if (
        0x0391 <= cp <= 0x03A1
        or 0x03A3 <= cp <= 0x03AB
        or 0x0410 <= cp <= 0x042F
    ):
        cp += 32
    elif 0x0400 <= cp <= 0x040F:
        cp += 80
    elif cp == 0x0386:
        cp = 0x03AC
    elif 0x0388 <= cp <= 0x038A:
        cp += 37
    elif cp == 0x038C:
        cp = 0x03CC
    elif 0x038E <= cp <= 0x038F:
        cp += 63
    return UInt8(0x80 | (cp & 63)) if second else UInt8(0xC0 | (cp >> 6))


# Each input byte owns two output slots. A decomposed lead emits the
# base letter, and the continuation emits both bytes of the mark.
def latin_pairs[
    lower: Bool
](
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    extent: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(extent):
        return
    var b = data[unsafe_offset=i]
    var first = b
    var extra = UInt8(0)
    # U+0130 decomposes to I + U+0307 and lowercases to i + U+0307.
    # The continuation lane emits the two bytes of the combining dot.
    if b == 0xC4 and i + 1 < Int(extent) and data[unsafe_offset=i + 1] == 0xB0:
        first = 105 if lower else 73
    elif b == 0xB0 and i > 0 and data[unsafe_offset=i - 1] == 0xC4:
        first = 0xCC
        extra = 0x87
    elif lower:
        if 0xCE <= b <= 0xD1 and i + 1 < Int(extent):
            first = _lower_pair(b, data[unsafe_offset=i + 1], False)
        elif i > 0 and 0xCE <= data[unsafe_offset=i - 1] <= 0xD1:
            first = _lower_pair(data[unsafe_offset=i - 1], b, True)
        elif b >= 65 and b <= 90:
            first = b + 32
        elif (
            i > 0
            and data[unsafe_offset=i - 1] == 0xC3
            and ((b >= 0x80 and b <= 0x96) or (b >= 0x98 and b <= 0x9E))
        ):
            first = b + 32
    elif b == 195 and i + 1 < Int(extent):
        var pair = _latin_pair(data[unsafe_offset=i + 1])
        if pair[0] != 0:
            first = pair[0]
    elif i > 0 and data[unsafe_offset=i - 1] == 195:
        var pair = _latin_pair(b)
        if pair[0] != 0:
            first = 204
            extra = pair[1]
    output[unsafe_offset=2 * i] = first
    output[unsafe_offset=2 * i + 1] = extra


def latin_compose(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    extent: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    # Stay within one row. E.g. an e at the end of one row cannot combine
    # with a mark in the next. 0xFF is impossible in well-formed UTF-8.
    var row = global_idx.x
    if row >= Int(rows):
        return
    var first = offsets[]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < first or right < left or right - first > extent:
        return
    var i = Int(left - first)
    var end = Int(right - first)
    while i < end:
        var b = data[unsafe_offset=i]
        if b < 128 and i + 2 < end and data[unsafe_offset=i + 1] == 0xCC:
            var accent = data[unsafe_offset=i + 2]
            var lead = UInt8(0xC3)
            var tail = UInt8(0)
            if b == 73 and accent == 0x87:
                lead = 0xC4
                tail = 0xB0
            else:
                # Invert the same Latin-1 decomposition table as NFD.
                var start = 0x80 + Int(b & 32)
                for j in range(start, start + 32):
                    var pair = _latin_pair(UInt8(j))
                    if pair[0] == b and pair[1] == accent:
                        tail = UInt8(j)
                        break
            if tail:
                output[unsafe_offset=i] = lead
                output[unsafe_offset=i + 1] = tail
                output[unsafe_offset=i + 2] = 0xFF
                i += 3
                continue
        output[unsafe_offset=i] = b
        i += 1
