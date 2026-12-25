"""Unicode case conversion for contiguous UTF-8 columns."""
from max.gpu import global_idx
from std.memory import Pointer
from .lower_scalar import lower_scalar
from .upper_scalar import upper_scalar


def case_utf8[
    upper: Bool
](
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    extent: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    # Each lead owns the slots of its entire UTF-8 scalar, including continuations.
    # The generator verifies both expansion bounds. 0xFF cannot
    # appear in UTF-8, so compaction preserves embedded zeros.
    var i = global_idx.x
    if i >= Int(extent):
        return
    var b = Int(data[unsafe_offset=i])
    if 128 <= b < 192:
        return
    comptime slots = 3 if upper else 2
    var at = slots * i
    if b < 128:
        comptime if upper:
            output[unsafe_offset=at] = UInt8(b - 32 if 97 <= b <= 122 else b)
            output[unsafe_offset=at + 2] = 0xFF
        else:
            output[unsafe_offset=at] = UInt8(b + 32 if 65 <= b <= 90 else b)
        output[unsafe_offset=at + 1] = 0xFF
        return
    var width = 2 if b < 224 else (3 if b < 240 else 4)
    if i + width > Int(extent):
        return
    var cp = b & (127 >> width)
    for j in range(1, width):
        cp = (cp << 6) | Int(data[unsafe_offset=i + j] & 63)
    for j in range(slots * width):
        output[unsafe_offset=at + j] = 0xFF
    comptime if upper:
        cp = upper_scalar(cp)
    else:
        cp = lower_scalar(cp)
    if cp < 0:
        var packed = -cp
        while packed:
            output[unsafe_offset=at] = UInt8(packed & 255)
            packed >>= 8
            at += 1
        return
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
