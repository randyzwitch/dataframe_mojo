"""Gather Int32 list children with one thread per output child."""
from max.gpu import global_idx
from std.memory import Pointer


def list_gather_int32(
    source_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    output_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    positions: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    child_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    child_nullable: UInt32,
    rows: UInt32,
    child_count: UInt32,
    output_values: Pointer[Int32, MutUntrackedOrigin],
    output_bits: Pointer[UInt8, MutUntrackedOrigin],
):
    var output_row = global_idx.x
    if output_row >= Int(child_count):
        return
    var low = 0
    var high = Int(rows)
    while low < high:
        var mid = (low + high) // 2
        if output_offsets[unsafe_offset=mid + 1] <= Int64(output_row):
            low = mid + 1
        else:
            high = mid
    if low >= Int(rows):
        output_bits[unsafe_offset=output_row] = 0
        output_values[unsafe_offset=output_row] = 0
        return
    var output_start = output_offsets[unsafe_offset=low]
    var source_end = source_offsets[unsafe_offset=low + 1]
    var start = source_offsets[unsafe_offset=low]
    var index = positions[unsafe_offset=output_row - Int(output_start)]
    var count = source_end - start
    if index < -count or index >= count:
        output_bits[unsafe_offset=output_row] = 0
        output_values[unsafe_offset=output_row] = 0
        return
    var source_row = (source_end if index < 0 else start) + index
    var valid = child_nullable == 0 or (
        (
            (
                child_bits[
                    unsafe_offset=Int((bit_offset + UInt64(source_row)) >> 3)
                ]
                >> UInt8((bit_offset + UInt64(source_row)) & 7)
            )
            & 1
        )
        != 0
    )
    output_values[unsafe_offset=output_row] = values[
        unsafe_offset=Int(value_offset) + Int(source_row)
    ]
    output_bits[unsafe_offset=output_row] = UInt8(valid)
