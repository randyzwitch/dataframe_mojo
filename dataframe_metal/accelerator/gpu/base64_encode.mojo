"""RFC 4648 padded Base64 over independent UTF-8 or binary rows."""
from max.gpu import global_idx
from std.memory import Pointer


def _symbol(code: UInt32) -> UInt8:
    if code < 26:
        return UInt8(code + 65)
    if code < 52:
        return UInt8(code + 71)
    if code < 62:
        return UInt8(code - 52 + 48)
    return UInt8(43 if code == 62 else 47)


def base64_rows(
    starts: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    extent: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var base = starts[unsafe_offset=0]
    var pos = Int(starts[unsafe_offset=row] - base)
    var end = Int(starts[unsafe_offset=row + 1] - base)
    if pos < 0 or end > Int(extent):
        return
    var dest = Int(starts[unsafe_offset=Int(rows) + 1 + row])
    while pos < end:
        var word = UInt32(data[unsafe_offset=pos]) << 16
        if pos + 1 < end:
            word |= UInt32(data[unsafe_offset=pos + 1]) << 8
        if pos + 2 < end:
            word |= UInt32(data[unsafe_offset=pos + 2])
        output[unsafe_offset=dest] = _symbol(word >> 18)
        output[unsafe_offset=dest + 1] = _symbol((word >> 12) & 63)
        output[unsafe_offset=dest + 2] = _symbol(
            (word >> 6) & 63
        ) if pos + 1 < end else UInt8(61)
        output[unsafe_offset=dest + 3] = _symbol(
            word & 63
        ) if pos + 2 < end else UInt8(61)
        pos += 3
        dest += 4
