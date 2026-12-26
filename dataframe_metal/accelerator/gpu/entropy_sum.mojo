"""Native Int32 entropy partial sums with CPU three-valued null semantics."""
from max.gpu import global_idx
from std.memory import Pointer

comptime ReadValidity = Pointer[UInt8, UntrackedOrigin[mut=False]]


def entropy_sum_int32(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    input_validity: ReadValidity,
    sums: Pointer[Int64, MutUntrackedOrigin],
    rows: UInt32,
    value_offset: Int64,
    bit_offset: Int64,
    nullable: UInt32,
):
    var lane = global_idx.x
    var total = Int64(0)
    for row in range(lane * 64, min(Int(rows), lane * 64 + 64)):
        if nullable != 0:
            var bit = Int(bit_offset) + row
            if (
                input_validity[unsafe_offset=bit // 8]
                & (UInt8(1) << UInt8(bit % 8))
            ) == 0:
                continue
        total += Int64(values[unsafe_offset=Int(value_offset) + row])
    if lane * 64 < Int(rows):
        sums[unsafe_offset=lane] = total
