"""Reflected Int64 shifts with a per-row native integer count column."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.kernels.bitwise import _shifted


def reverse_shift[
    D: DType, OP: Int
](
    counts: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    count_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    count_offset: UInt64,
    validity_bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    literal: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
    output_validity: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var valid = nullable == 0 or (
        (
            (
                count_bits[
                    unsafe_offset=Int((validity_bit_offset + UInt64(row)) >> 3)
                ]
                >> UInt8((validity_bit_offset + UInt64(row)) & 7)
            )
            & 1
        )
        != 0
    )
    if not valid:
        output[unsafe_offset=row] = 0
        output_validity[unsafe_offset=row] = 0
        return
    var count = counts[unsafe_offset=Int(count_offset) + row]
    var places = Int64(0)
    comptime if D.is_signed():
        places = Int64(count)
        if places < 0:
            # Return the offending count with a distinct status so the
            # host can report the first error in input order.
            output[unsafe_offset=row] = places
            output_validity[unsafe_offset=row] = 2
            return
    else:
        var unsigned_places = UInt64(count)
        places = Int64(64) if unsigned_places >= 64 else Int64(unsigned_places)
    if places >= 64:
        places = 64
    output[unsafe_offset=row] = _shifted[OP, DType.int64](literal, Int(places))
    output_validity[unsafe_offset=row] = 1
