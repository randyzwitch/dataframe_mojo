from max.gpu import global_idx
from std.memory import Pointer

comptime ReadValidity = Pointer[UInt8, UntrackedOrigin[mut=False]]
comptime WriteValidity = Pointer[UInt8, MutUntrackedOrigin]


def extend_values(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    input_validity: ReadValidity,
    output_values: Pointer[Int32, MutUntrackedOrigin],
    output_validity: WriteValidity,
    rows: UInt32,
    length: UInt32,
    value_offset: Int64,
    bit_offset: Int64,
    nullable: UInt32,
    fill: Int32,
    fill_valid: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var value = fill
    var valid = fill_valid
    if row < Int(length):
        valid = 1
        if nullable:
            var bit = Int(bit_offset) + row
            valid = UInt32(
                (
                    input_validity[unsafe_offset=bit // 8]
                    & (UInt8(1) << UInt8(bit % 8))
                )
                != 0
            )
        value = 0
        if valid:
            value = values[unsafe_offset=Int(value_offset) + row]
    output_values[unsafe_offset=row] = value
    output_validity[unsafe_offset=row] = UInt8(valid)
