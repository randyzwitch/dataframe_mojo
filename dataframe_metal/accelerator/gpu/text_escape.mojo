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


# Each input byte owns two output slots. A decomposed lead emits the
# base letter, and the continuation emits both bytes of the mark.
def latin_decompose(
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
    # U+0130 decomposes to I + U+0307.
    # The continuation lane emits the two bytes of the combining dot.
    if b == 0xC4 and i + 1 < Int(extent) and data[unsafe_offset=i + 1] == 0xB0:
        first = 73
    elif b == 0xB0 and i > 0 and data[unsafe_offset=i - 1] == 0xC4:
        first = 0xCC
        extra = 0x87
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


def _second_accent(tail: UInt8, mark: Int) -> Int:
    # Latin-1 base with one more U+0300..0314 mark. These canonical
    # compositions are paired uppercase/lowercase in the output.
    var index = Int(tail) & 31
    var small = Int(tail >> 5) & 1
    if index in [2, 10, 20]:  # Â Ê Ô with grave, acute, tilde or hook
        var start = 0x1EA4 if index == 2 else (
            0x1EBE if index == 10 else 0x1ED0
        )
        if mark in [0, 1, 3, 9]:
            var delta = 2 if mark == 0 else (
                0 if mark == 1 else (6 if mark == 3 else 4)
            )
            return start + delta + small
    elif index == 4 and mark == 4:  # Ä
        return 0x01DE + small
    elif index == 5 and mark == 1:  # Å
        return 0x01FA + small
    elif index == 7 and mark == 1:  # Ç
        return 0x1E08 + small
    elif index == 15 and mark == 1:  # Ï
        return 0x1E2E + small
    elif index == 21:  # Õ
        if mark == 1:
            return 0x1E4C + small
        if mark == 4:
            return 0x022C + small
        if mark == 8:
            return 0x1E4E + small
    elif index == 22 and mark == 4:  # Ö
        return 0x022A + small
    elif index == 28:  # Ü
        if mark == 0:
            return 0x01DB + small
        if mark == 1:
            return 0x01D7 + small
        if mark == 4:
            return 0x01D5 + small
        if mark == 12:
            return 0x01D9 + small
    return 0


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
        var lead = UInt8(0xC3)
        var tail = UInt8(0)
        var after = i + 3
        if b == 0xC3 and i + 3 < end and data[unsafe_offset=i + 2] == 0xCC:
            tail = data[unsafe_offset=i + 1]
            after = i + 2
        elif b < 128 and i + 2 < end and data[unsafe_offset=i + 1] == 0xCC:
            var accent = data[unsafe_offset=i + 2]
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
            var merged = 0
            if (
                lead == 0xC3
                and after + 1 < end
                and data[unsafe_offset=after] == 0xCC
            ):
                merged = _second_accent(
                    tail, Int(data[unsafe_offset=after + 1]) - 128
                )
            if merged:
                after += 2
                tail = UInt8(0x80 | (merged & 63))
                if merged < 0x800:
                    lead = UInt8(0xC0 | (merged >> 6))
                else:
                    output[unsafe_offset=i] = UInt8(0xE0 | (merged >> 12))
                    i += 1
                    lead = UInt8(0x80 | ((merged >> 6) & 63))
            output[unsafe_offset=i] = lead
            output[unsafe_offset=i + 1] = tail
            i += 2
            while i < after:
                output[unsafe_offset=i] = 0xFF
                i += 1
            continue
        output[unsafe_offset=i] = b
        i += 1
