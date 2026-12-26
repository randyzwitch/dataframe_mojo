"""Null-aware fixed-width payload gather for bounded cross joins."""
from max.gpu import global_idx
from std.memory import Pointer


def cross_gather_i32(
    values: Pointer[Scalar[DType.int32], UntrackedOrigin[mut=False]],
    values_offset: UInt64,
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt64,
    has_validity: UInt32,
    left_rows: UInt32,
    right_rows: UInt32,
    output_rows: UInt32,
    left_side: UInt32,
    output: Pointer[Scalar[DType.int32], MutUntrackedOrigin],
    output_validity: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = UInt32(global_idx.x)
    if row < output_rows:
        var source_row = row % right_rows
        if left_side != 0:
            source_row = row // right_rows
        var is_valid = True
        if has_validity != 0:
            var bit = validity_offset + UInt64(source_row)
            is_valid = (
                (validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) != 0
        var value = Int32(0)
        if is_valid:
            value = values[
                unsafe_offset=Int(values_offset + UInt64(source_row))
            ]
        output[unsafe_offset=Int(row)] = value
        output_validity[unsafe_offset=Int(row)] = UInt8(is_valid)
