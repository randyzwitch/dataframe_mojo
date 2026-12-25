"""Ordered-key backward and forward as-of row matching."""
from max.gpu import global_idx
from std.memory import Pointer

comptime AsOfTickets = Pointer[UInt32, MutUntrackedOrigin]


def asof_search[
    dtype: DType,
](
    left: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    left_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    rows: UInt32,
    right_rows: UInt32,
    left_value_offset: Int64,
    left_bit_offset: Int64,
    right_value_offset: Int64,
    has_left_validity: UInt32,
    is_forward: UInt32,
    upper_bound: UInt32,
    has_tolerance: UInt32,
    tolerance: UInt64,
    matches: AsOfTickets,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    matches[unsafe_offset=row] = UInt32.max
    var key_row = Int(left_value_offset) + Int(row)
    if has_left_validity != 0:
        var bit = left_bit_offset + Int64(row)
        var byte = Int(bit // 8)
        var within = UInt8(bit % 8)
        if (left_validity[unsafe_offset=byte] & (UInt8(1) << within)) == 0:
            return
    var key = left[unsafe_offset=key_row]
    var low = 0
    var high = Int(right_rows)
    while low < high:
        var middle = low + (high - low) // 2
        var value = right[unsafe_offset=Int(right_value_offset) + middle]
        var move_right = value <= key if upper_bound != 0 else value < key
        if move_right:
            low = middle + 1
        else:
            high = middle
    var chosen = low if is_forward != 0 else low - 1
    if chosen >= 0 and chosen < Int(right_rows):
        if has_tolerance != 0:
            var matched_value = right[
                unsafe_offset=Int(right_value_offset) + chosen
            ]
            var ordered_key: UInt64
            var ordered_match: UInt64
            comptime if dtype == DType.int32:
                ordered_key = UInt64(Int64(key) - Int64(Int32.min))
                ordered_match = UInt64(Int64(matched_value) - Int64(Int32.min))
            else:
                ordered_key = key.cast[DType.uint64]() ^ UInt64(
                    0x8000000000000000
                )
                ordered_match = matched_value.cast[DType.uint64]() ^ UInt64(
                    0x8000000000000000
                )
            var distance = (
                ordered_key - ordered_match if ordered_key
                >= ordered_match else ordered_match - ordered_key
            )
            if distance > tolerance:
                return
        matches[unsafe_offset=row] = UInt32(chosen)
