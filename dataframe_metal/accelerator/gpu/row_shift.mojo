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
    difference: UInt32,
    fill: Scalar[result],
    fill_valid: UInt32,
    reverse: UInt32,
    skip_nulls: UInt32,
):
    var output = global_idx.x
    if skip_nulls:
        # One bounded exclusive scan carries the nearest valid value across
        # null runs, including at null output positions.
        if output != 0:
            return
        var carry = Scalar[result](0)
        var occupied = UInt8(0)
        for i in range(Int(rows)):
            var row = i if period > 0 else Int(rows) - 1 - i
            output_values[unsafe_offset=row] = carry
            output_validity[unsafe_offset=row] = occupied
            var bit_index = Int(bit_offset) + row
            if (
                nullable == 0
                or (
                    input_validity[unsafe_offset=bit_index // 8]
                    & (UInt8(1) << UInt8(bit_index % 8))
                )
                != 0
            ):
                carry = values[unsafe_offset=Int(value_offset) + row].cast[
                    result
                ]()
                occupied = 1
        return
    if output < Int(rows):
        var source = Int64(output) - Int64(period)
        if reverse:
            source = Int64(rows) - 1 - Int64(output)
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
        if difference != 0 and nullable != 0 and valid:
            var current_bit = Int(bit_offset + Int64(output))
            valid = (
                input_validity[unsafe_offset=current_bit // 8]
                & (UInt8(1) << UInt8(current_bit % 8))
            ) != 0
        var value = Scalar[dtype](0)
        var state = UInt8(valid)
        if valid:
            var previous = values[unsafe_offset=Int(value_offset + source)]
            value = previous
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
                        value = current - previous
        output_validity[unsafe_offset=output] = state
        output_values[unsafe_offset=output] = value.cast[result]()
