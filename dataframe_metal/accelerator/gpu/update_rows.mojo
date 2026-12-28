"""Null-aware fixed-width payload gather for bounded keyed or positional updates."""
from max.gpu import global_idx
from std.memory import Pointer


def update_i32(
    values: Pointer[Scalar[DType.int32], UntrackedOrigin[mut=False]],
    values_offset: UInt64,
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt64,
    has_validity: UInt32,
    other_values: Pointer[Scalar[DType.int32], UntrackedOrigin[mut=False]],
    other_values_offset: UInt64,
    other_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    other_validity_offset: UInt64,
    has_other_validity: UInt32,
    mapping: Pointer[Int32, UntrackedOrigin[mut=False]],
    mapping_rows: UInt32,
    right_rows: UInt32,
    output_rows: UInt32,
    include_nulls: UInt32,
    output: Pointer[Scalar[DType.int32], MutUntrackedOrigin],
    output_validity: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = UInt32(global_idx.x)
    if row < output_rows:
        var is_valid = True
        if has_validity != 0:
            var bit = validity_offset + UInt64(row)
            is_valid = (
                (validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) != 0
        var value = Int32(0)
        if is_valid:
            value = values[unsafe_offset=Int(values_offset + UInt64(row))]
        var patch_row = row
        if mapping_rows != 0:
            patch_row = UInt32(mapping[unsafe_offset=Int(row)])
        if patch_row < right_rows:
            var supplied = True
            if has_other_validity != 0:
                var other_bit = other_validity_offset + UInt64(patch_row)
                supplied = (
                    (
                        other_validity[unsafe_offset=Int(other_bit >> 3)]
                        >> UInt8(other_bit & 7)
                    )
                    & 1
                ) != 0
            if supplied:
                value = other_values[
                    unsafe_offset=Int(other_values_offset + UInt64(patch_row))
                ]
                is_valid = True
            elif include_nulls != 0:
                is_valid = False
        output[unsafe_offset=Int(row)] = value
        output_validity[unsafe_offset=Int(row)] = UInt8(is_valid)
