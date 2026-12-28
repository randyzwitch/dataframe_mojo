"""Native equality-boundary flags for ordered integer run projections."""
from max.gpu import global_idx
from std.memory import Pointer


def run_boundaries[
    D: DType
](
    values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    first: UInt32,
    length: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var lane = global_idx.x
    if lane >= Int(length):
        return
    var row = Int(first) + lane
    var boundary = row == 0
    if row > 0:
        var current_bit = bit_offset + UInt64(row)
        var prior_bit = current_bit - 1
        var current_valid = nullable == 0 or (
            (
                (
                    bits[unsafe_offset=Int(current_bit >> 3)]
                    >> UInt8(current_bit & 7)
                )
                & 1
            )
            != 0
        )
        var prior_valid = nullable == 0 or (
            (
                (
                    bits[unsafe_offset=Int(prior_bit >> 3)]
                    >> UInt8(prior_bit & 7)
                )
                & 1
            )
            != 0
        )
        boundary = current_valid != prior_valid
        if current_valid and prior_valid:
            boundary = (
                values[unsafe_offset=Int(value_offset) + row]
                != values[unsafe_offset=Int(value_offset) + row - 1]
            )
    output[unsafe_offset=lane] = UInt32(boundary)
