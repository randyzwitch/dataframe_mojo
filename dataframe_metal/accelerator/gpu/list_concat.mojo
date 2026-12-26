"""Gather concatenated Int32 list children with one thread per output child."""
from max.gpu import global_idx
from std.memory import Pointer


def list_concat_int32(
    output_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    child_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    child_nullable: UInt32,
    right: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    start: UInt64,
    base: UInt64,
    nullable: UInt32,
    child_count: UInt32,
    output_values: Pointer[Int32, MutUntrackedOrigin],
    output_bits: Pointer[UInt8, MutUntrackedOrigin],
):
    var output_row = global_idx.x
    if output_row >= Int(child_count):
        return
    var source_row = output_offsets[unsafe_offset=output_row]
    if source_row < 0:
        source_row = -1 - source_row
        var valid = nullable == 0 or (
            (
                (
                    bits[unsafe_offset=Int((base + UInt64(source_row)) >> 3)]
                    >> UInt8((base + UInt64(source_row)) & 7)
                )
                & 1
            )
            != 0
        )
        output_values[unsafe_offset=output_row] = right[
            unsafe_offset=Int(start) + Int(source_row)
        ]
        output_bits[unsafe_offset=output_row] = UInt8(valid)
        return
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
