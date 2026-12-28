from max.gpu import global_idx
from std.memory import Pointer, bitcast


def list_float_contains(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    child_first: Int64,
    child_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    target: Int64,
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
        var word = values[unsafe_offset=Int(child_offset) + element]
        # Dropping the sign makes both zeros equal and orders NaNs above infinity.
        var magnitude = bitcast[DType.uint64](word) << 1
        if magnitude > UInt64(0xFFE0000000000000):
            continue
        if word == target or (
            magnitude == 0 and (bitcast[DType.uint64](target) << 1) == 0
        ):
            matches = 1
            break
    output[unsafe_offset=row] = matches
