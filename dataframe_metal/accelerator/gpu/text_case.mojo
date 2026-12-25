"""Unicode lowercase for contiguous UTF-8 columns."""
from max.gpu import global_idx
from std.memory import Pointer
from .lower_scalar import lower_scalar


def lower_utf8(
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    extent: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    # Each lead owns two slots per input byte, including continuations.
    # No Mojo 1.3 lowercase mapping needs more than this. 0xFF cannot
    # appear in UTF-8, so compaction preserves embedded zeros.
    var i = global_idx.x
    if i >= Int(extent):
        return
    var b = Int(data[unsafe_offset=i])
    if 128 <= b < 192:
        return
    var at = 2 * i
    if b < 128:
        output[unsafe_offset=at] = UInt8(b + 32 if 65 <= b <= 90 else b)
        output[unsafe_offset=at + 1] = 0xFF
        return
    var width = 2 if b < 224 else (3 if b < 240 else 4)
    if i + width > Int(extent):
        return
    var cp = b & (127 >> width)
    for j in range(1, width):
        cp = (cp << 6) | Int(data[unsafe_offset=i + j] & 63)
    for j in range(2 * width):
        output[unsafe_offset=at + j] = 0xFF
    if cp == 0x130:
        output[unsafe_offset=at] = 105
        output[unsafe_offset=at + 1] = 0xCC
        output[unsafe_offset=at + 2] = 0x87
        return
    cp = lower_scalar(cp)
    if cp < 128:
        output[unsafe_offset=at] = UInt8(cp)
        return
    if cp < 0x800:
        output[unsafe_offset=at] = UInt8(0xC0 | (cp >> 6))
    elif cp < 0x10000:
        output[unsafe_offset=at] = UInt8(0xE0 | (cp >> 12))
        at += 1
        output[unsafe_offset=at] = UInt8(0x80 | ((cp >> 6) & 63))
    else:
        output[unsafe_offset=at] = UInt8(0xF0 | (cp >> 18))
        output[unsafe_offset=at + 1] = UInt8(0x80 | ((cp >> 12) & 63))
        at += 2
        output[unsafe_offset=at] = UInt8(0x80 | ((cp >> 6) & 63))
    output[unsafe_offset=at + 1] = UInt8(0x80 | (cp & 63))
