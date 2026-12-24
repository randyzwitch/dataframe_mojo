"""Lengths from offsets with optional UTF-8 scalar counting."""
from max.gpu import global_idx
from std.memory import Pointer


def text_lengths(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    characters: UInt32,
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
    if characters:
        count = 0
        for at in range(Int(start - first), Int(end - first)):
            if (data[unsafe_offset=at] & 0xC0) != 0x80:
                count += 1
    output[unsafe_offset=row] = count
