"""Shift native numeric values and validity without moving them through the CPU."""
from max.gpu import global_idx
from std.memory import Pointer

comptime ReadValidity = Pointer[UInt8, UntrackedOrigin[mut=False]]
comptime WriteValidity = Pointer[UInt8, MutUntrackedOrigin]


def shift_native[
    dtype: DType, result: DType
](
    values: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    input_validity: ReadValidity,
    output_values: Pointer[Scalar[result], MutUntrackedOrigin],
    output_validity: WriteValidity,
    rows: UInt32,
    period: Int32,
    value_offset: Int64,
    bit_offset: Int64,
    nullable: UInt32,
    fill: Scalar[result],
    fill_valid: UInt32,
):
    var output = global_idx.x
    if output < Int(rows):
        var source = Int64(output) - Int64(period)
        if source < 0 or source >= Int64(rows):
            output_values[unsafe_offset=output] = fill
            output_validity[unsafe_offset=output] = UInt8(fill_valid)
            return
        var valid = True
        if nullable != 0:
            var bit = Int(bit_offset + source)
            valid = (
                input_validity[unsafe_offset=bit // 8]
                & (UInt8(1) << UInt8(bit % 8))
            ) != 0
        output_validity[unsafe_offset=output] = UInt8(valid)
        output_values[unsafe_offset=output] = values[
            unsafe_offset=Int(value_offset + source)
        ].cast[result]() if valid else Scalar[result](0)
