"""Lengths and indexed bytes from window-relative offsets."""
from max.gpu import global_idx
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
        count = 0
        for at in range(Int(start - first), Int(end - first)):
            if (data[unsafe_offset=at] & 0xC0) != 0x80:
                count += 1
    output[unsafe_offset=row] = count
