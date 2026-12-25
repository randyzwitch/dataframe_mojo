"""Typed, null-aware random gather for integer columns."""
from max.gpu import global_idx
from std.memory import Pointer


def gather_values[
    value_dtype: DType,
    index_dtype: DType,
](
    values: Pointer[Scalar[value_dtype], UntrackedOrigin[mut=False]],
    values_offset: UInt32,
    values_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    values_validity_offset: UInt32,
    values_have_validity: UInt32,
    value_rows: UInt32,
    indices: Pointer[Scalar[index_dtype], UntrackedOrigin[mut=False]],
    indices_offset: UInt32,
    indices_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    indices_validity_offset: UInt32,
    indices_have_validity: UInt32,
    output_rows: UInt32,
    output: Pointer[Scalar[value_dtype], MutUntrackedOrigin],
    output_validity: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = Int(global_idx.x)
    if row < Int(output_rows):
        var valid_index = True
        if indices_have_validity != 0:
            var bit = indices_validity_offset + UInt32(row)
            valid_index = (
                (
                    indices_validity[unsafe_offset=Int(bit >> 3)]
                    >> UInt8(bit & 7)
                )
                & 1
            ) != 0
        var keep = False
        var value: Scalar[value_dtype] = Scalar[value_dtype](0)
        if valid_index:
            var index = Int64(indices[unsafe_offset=Int(indices_offset) + row])
            if index < 0:
                index += Int64(value_rows)
            if index >= 0 and index < Int64(value_rows):
                var value_valid = True
                if values_have_validity != 0:
                    var bit = values_validity_offset + UInt32(index)
                    value_valid = (
                        (
                            values_validity[unsafe_offset=Int(bit >> 3)]
                            >> UInt8(bit & 7)
                        )
                        & 1
                    ) != 0
                if value_valid:
                    value = values[
                        unsafe_offset=Int(values_offset) + Int(index)
                    ]
                    keep = True
            else:
                # A null index yields null, an invalid non-null index raises.
                output[unsafe_offset=row] = 0
                output_validity[unsafe_offset=row] = 2
                return
        output[unsafe_offset=row] = value
        output_validity[unsafe_offset=row] = UInt8(keep)
