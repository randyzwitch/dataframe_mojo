"""Per-target binary insertion search over a sorted native integer view."""
from max.gpu import global_idx
from std.memory import Pointer


def search_sorted_int[
    D: DType
](
    sorted_values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    target_values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    target_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    sorted_offset: UInt64,
    target_offset: UInt64,
    target_bit_offset: UInt64,
    target_nullable: UInt32,
    lo_arg: UInt32,
    hi_arg: UInt32,
    null_at: UInt32,
    side_right: UInt32,
    descending: UInt32,
    length: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var local = global_idx.x
    if local >= Int(length):
        return
    var target_row = local
    var target_bit = target_bit_offset + UInt64(target_row)
    var target_valid = target_nullable == 0 or (
        (
            (
                target_bits[unsafe_offset=Int(target_bit >> 3)]
                >> UInt8(target_bit & 7)
            )
            & 1
        )
        != 0
    )
    if not target_valid:
        output[unsafe_offset=local] = null_at
        return
    var target = target_values[unsafe_offset=Int(target_offset) + target_row]
    var low = Int(lo_arg)
    var high = Int(hi_arg)
    while low < high:
        var mid = (low + high) // 2
        var value = sorted_values[unsafe_offset=Int(sorted_offset) + mid]
        var past = (
            value < target if descending != 0
            and side_right != 0 else target < value if descending == 0
            and side_right
            != 0 else not (target < value) if descending
            != 0 else not (value < target)
        )
        if past:
            high = mid
        else:
            low = mid + 1
    output[unsafe_offset=local] = UInt32(low)
