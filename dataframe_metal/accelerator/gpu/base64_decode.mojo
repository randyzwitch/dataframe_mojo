"""Decode independent standard Base64 rows, retaining the actual lengths."""
from max.gpu import global_idx
from std.memory import Pointer


def _value(byte: UInt8) -> UInt32:
    if 65 <= byte <= 90:
        return UInt32(byte - 65)
    if 97 <= byte <= 122:
        return UInt32(byte - 97) + 26
    if 48 <= byte <= 57:
        return UInt32(byte - 48) + 52
    if byte == 43:
        return 62
    if byte == 47:
        return 63
    return 64


def decode_base64_rows(
    starts: Pointer[Int64, MutUntrackedOrigin],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    extent: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    # The length plane follows the immutable input offsets. Negative
    # lengths distinguish bad offsets from invalid user data.
    var status = Int(rows) + 1 + row
    var first = Int(starts[unsafe_offset=row] - starts[])
    var end = Int(starts[unsafe_offset=row + 1] - starts[])
    if first < 0 or end < first or end > Int(extent):
        starts[unsafe_offset=status] = -2
        return
    starts[unsafe_offset=status] = -1
    # Every quartet consumes at least four source bytes and writes at
    # most three bytes. Adjacent rows never share an output byte, even
    # when whitespace leaves the next row off a quartet boundary.
    var dest = 3 * (first // 4)
    var word = UInt32(0)
    var digits = 0
    var padding = 0
    for pos in range(first, end):
        var byte = data[unsafe_offset=pos]
        if byte == 32 or (9 <= byte <= 13):
            continue
        word <<= 6
        if byte == 61:
            padding += 1
            if digits < 2 or padding > 2:
                return
        else:
            var symbol = _value(byte)
            if padding or symbol == 64:
                return
            word |= symbol
        digits += 1
        if digits == 4:
            output[unsafe_offset=dest] = UInt8(word >> 16)
            if padding < 2:
                output[unsafe_offset=dest + 1] = UInt8((word >> 8) & 255)
            if not padding:
                output[unsafe_offset=dest + 2] = UInt8(word & 255)
            dest += 3 - padding
            digits = 0
            word = 0
    if not digits:
        starts[unsafe_offset=status] = Int64(dest - 3 * (first // 4))
