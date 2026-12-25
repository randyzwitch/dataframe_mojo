"""Parallel stable merge ranks for two sorted integer key runs."""
from max.gpu import global_idx
from std.memory import Pointer


@always_inline
def _valid_at(
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    offset: UInt64,
    nullable: UInt32,
    row: Int,
) -> Bool:
    if nullable == 0:
        return True
    var bit = offset + UInt64(row)
    return ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) != 0


@always_inline
def _less[
    D: DType
](a: Scalar[D], a_valid: Bool, b: Scalar[D], b_valid: Bool) -> Bool:
    if not a_valid:
        return b_valid
    if not b_valid:
        return False
    return a < b


def merge_ordered_tickets[
    D: DType
](
    left_values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    left_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    left_offset: UInt64,
    left_bit_offset: UInt64,
    left_nullable: UInt32,
    left_rows: UInt32,
    right_values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    right_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right_offset: UInt64,
    right_bit_offset: UInt64,
    right_nullable: UInt32,
    right_rows: UInt32,
    output_rows: UInt32,
    tickets: Pointer[UInt32, MutUntrackedOrigin],
):
    var output_row = global_idx.x
    if output_row >= Int(output_rows):
        return
    if output_row < Int(left_rows):
        var row = output_row
        var left_valid = _valid_at(
            left_bits, left_bit_offset, left_nullable, row
        )
        var left_value = left_values[unsafe_offset=Int(left_offset) + row]
        var lo = 0
        var hi = Int(right_rows)
        # Number of right keys strictly before this left key. Equal left rows
        # precede right rows, and each run keeps its own source order.
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            var right_valid = _valid_at(
                right_bits, right_bit_offset, right_nullable, mid
            )
            var right_value = right_values[
                unsafe_offset=Int(right_offset) + mid
            ]
            if _less[D](right_value, right_valid, left_value, left_valid):
                lo = mid + 1
            else:
                hi = mid
        tickets[unsafe_offset=row + lo] = UInt32(row)
    else:
        var row = output_row - Int(left_rows)
        var right_valid = _valid_at(
            right_bits, right_bit_offset, right_nullable, row
        )
        var right_value = right_values[unsafe_offset=Int(right_offset) + row]
        var lo = 0
        var hi = Int(left_rows)
        # Number of left keys less than or equal to this right key.
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            var left_valid = _valid_at(
                left_bits, left_bit_offset, left_nullable, mid
            )
            var left_value = left_values[unsafe_offset=Int(left_offset) + mid]
            if not _less[D](right_value, right_valid, left_value, left_valid):
                lo = mid + 1
            else:
                hi = mid
        tickets[unsafe_offset=row + lo] = UInt32(Int(left_rows) + row)
