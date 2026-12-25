"""Reverse Unicode scalar order while preserving each UTF-8 byte sequence."""
from max.gpu import global_idx
from std.memory import Pointer


def reverse_utf8(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    extent: Int64,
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
    # In valid UTF-8 only a continuation byte has the high bits 10.
    # Read forward and write whole code points from the row's end.
    var left = Int(start - first)
    var right = Int(end - first)
    var dest = right
    while left < right:
        var next = left + 1
        while next < right and (data[unsafe_offset=next] & 0xC0) == 0x80:
            next += 1
        var width = next - left
        dest -= width
        for i in range(width):
            output[unsafe_offset=dest + i] = data[unsafe_offset=left + i]
        left = next
