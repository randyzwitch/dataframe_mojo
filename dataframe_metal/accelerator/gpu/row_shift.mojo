"""Shift native numeric values and validity without moving them through the CPU."""
from max.gpu import global_idx
from std.memory import Pointer

comptime ReadValidity = Pointer[UInt8, UntrackedOrigin[mut=False]]
comptime WriteValidity = Pointer[UInt8, MutUntrackedOrigin]


def shift_native[
    dtype: DType
](
    values: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    input_validity: ReadValidity,
    output_values: Pointer[Scalar[dtype], MutUntrackedOrigin],
    output_validity: WriteValidity,
    rows: UInt32,
    period: Int32,
    value_offset: Int64,
    bit_offset: Int64,
    nullable: UInt32,
):
    var output = global_idx.x
    if output < Int(rows):
        var source = Int64(output) - Int64(period)
        var valid = source >= 0 and source < Int64(rows)
        if valid and nullable != 0:
            var bit = Int(bit_offset + source)
            valid = (
                input_validity[unsafe_offset=bit // 8]
                & (UInt8(1) << UInt8(bit % 8))
            ) != 0
        output_validity[unsafe_offset=output] = UInt8(valid)
        output_values[unsafe_offset=output] = values[
            unsafe_offset=Int(value_offset + source)
        ] if valid else Scalar[dtype](0)
