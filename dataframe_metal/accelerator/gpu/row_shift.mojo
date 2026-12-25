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
    difference: UInt32,
    reverse: UInt32,
):
    var output = global_idx.x
    if output < Int(rows):
        var source = Int64(output) - Int64(period)
        if reverse:
            source = Int64(rows) - 1 - Int64(output)
        var valid = source >= 0 and source < Int64(rows)
        if valid and nullable != 0:
            var bit = Int(bit_offset + source)
            valid = (
                input_validity[unsafe_offset=bit // 8]
                & (UInt8(1) << UInt8(bit % 8))
            ) != 0
        if difference != 0 and nullable != 0 and valid:
            var current_bit = Int(bit_offset + Int64(output))
            valid = (
                input_validity[unsafe_offset=current_bit // 8]
                & (UInt8(1) << UInt8(current_bit % 8))
            ) != 0
        var result = Scalar[dtype](0)
        var state = UInt8(valid)
        if valid:
            var previous = values[unsafe_offset=Int(value_offset + source)]
            result = previous
            comptime if dtype == DType.int32 or dtype == DType.int64:
                if difference != 0:
                    var current = values[
                        unsafe_offset=Int(value_offset + Int64(output))
                    ]
                    if (
                        previous > 0 and current < Scalar[dtype].min + previous
                    ) or (
                        previous < 0 and current > Scalar[dtype].max + previous
                    ):
                        state = 2
                    else:
                        result = current - previous
        output_validity[unsafe_offset=output] = state
        output_values[unsafe_offset=output] = result
