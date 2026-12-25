from max.gpu import global_idx
from std.memory import Pointer


def list_text(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    starts: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    child_first: Int64,
    base: Int64,
    bit_offset: UInt64,
    nullable: UInt32,
    needle: Pointer[UInt8, UntrackedOrigin[mut=False]],
    size: UInt32,
    count_mode: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var start = offsets[unsafe_offset=row] - child_first
    var end = offsets[unsafe_offset=row + 1] - child_first
    if start < 0 or end < start or end > Int64(child_rows):
        output[unsafe_offset=row] = UInt32.max
        return
    var matches = UInt32(0)
    for element in range(Int(start), Int(end)):
        var valid = True
        if nullable != 0:
            var bit = bit_offset + UInt64(element)
            valid = (
                (bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) != 0
        if not valid:
            continue
        var begin = starts[unsafe_offset=element] - base
        if starts[unsafe_offset=element + 1] - base - begin != Int64(size):
            continue
        var equal = True
        for i in range(Int(size)):
            if values[unsafe_offset=Int(begin) + i] != needle[unsafe_offset=i]:
                equal = False
                break
        if equal:
            matches += 1
            if count_mode == 0:
                break
    output[unsafe_offset=row] = matches
