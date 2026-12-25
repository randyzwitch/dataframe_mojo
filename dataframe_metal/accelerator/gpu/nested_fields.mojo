from max.gpu import global_idx
from std.memory import Pointer


@always_inline
def _child_present(
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    offset: UInt64,
    nullable: UInt32,
    row: Int64,
) -> Bool:
    if nullable == 0:
        return True
    var bit = offset + UInt64(row)
    return ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) != 0


def gather_field(
    source_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    child_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    child_nullable: UInt32,
    rows: UInt32,
    field: Int64,
    output_values: Pointer[Int32, MutUntrackedOrigin],
    output_bits: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var index = source_offsets[unsafe_offset=row] + field
    output_bits[unsafe_offset=row] = 0
    output_values[unsafe_offset=row] = 0
    if index < source_offsets[unsafe_offset=row + 1]:
        if _child_present(child_bits, bit_offset, child_nullable, index):
            output_values[unsafe_offset=row] = values[
                unsafe_offset=Int(value_offset) + Int(index)
            ]
            output_bits[unsafe_offset=row] = 1
