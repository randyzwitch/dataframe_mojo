"""UTF-8 code-point counting and row-local insertion descriptors."""
from max.gpu import global_idx
from std.memory import Pointer

comptime Payload = Pointer[UInt8, UntrackedOrigin[mut=False]]


@always_inline
def count_utf8(data: Payload, start: Int, end: Int) -> Int64:
    var count = Int64(0)
    for at in range(start, end):
        if (data[unsafe_offset=at] & 0xC0) != 0x80:
            count += 1
    return count


def padding_descriptors(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Payload,
    rows: UInt32,
    width: Int64,
    signed_zero_fill: UInt32,
    extent: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var first = offsets[]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < first or right < left or right - first > extent:
        output[unsafe_offset=row] = -1
        return
    var start = Int(left - first)
    var end = Int(right - first)
    var count = count_utf8(data, start, end)
    var missing = max(width - count, Int64(0))
    # Preserve exactly one leading ASCII sign. It counts toward the width.
    var after_sign = Int64(0)
    if signed_zero_fill != 0 and start < end:
        var first_byte = data[unsafe_offset=start]
        after_sign = Int64(first_byte == 45 or first_byte == 43)
    output[unsafe_offset=row] = (missing << 1) | after_sign
