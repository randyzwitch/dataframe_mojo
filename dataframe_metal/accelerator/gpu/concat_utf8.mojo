"""Assemble two raw UTF8 columns with an optional separator."""
from max.gpu import global_idx
from std.memory import Pointer


def _copy_bytes(
    source: Pointer[UInt8, UntrackedOrigin[mut=False]],
    source_start: Int64,
    length: Int,
    output: Pointer[UInt8, MutUntrackedOrigin],
    destination: Int,
):
    for i in range(length):
        output[unsafe_offset=destination + i] = source[
            unsafe_offset=Int(source_start) + i
        ]


def concat_utf8(
    left_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    left_data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    left_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    right_data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    separator: Pointer[UInt8, UntrackedOrigin[mut=False]],
    output_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    left_bit_offset: UInt32,
    right_bit_offset: UInt32,
    left_has_validity: UInt32,
    right_has_validity: UInt32,
    separator_bytes: UInt32,
    prefix_bytes: UInt32,
    suffix_bytes: UInt32,
    ignore_nulls: UInt32,
    left_input_bytes: Int64,
    right_input_bytes: Int64,
    output_bytes: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var left_valid = True
    if left_has_validity != 0:
        var bit = left_bit_offset + UInt32(row)
        left_valid = (
            (left_validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
        ) != 0
    var right_valid = True
    if right_has_validity != 0:
        var bit = right_bit_offset + UInt32(row)
        right_valid = (
            (right_validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
        ) != 0
    var destination = Int(output_offsets[unsafe_offset=row])
    var destination_end = Int(output_offsets[unsafe_offset=row + 1])
    if (
        destination < 0
        or destination_end < destination
        or destination_end > Int(output_bytes)
    ):
        return
    if not ignore_nulls and (not left_valid or not right_valid):
        return
    var left_start = left_offsets[unsafe_offset=Int(row)]
    var left_end = left_offsets[unsafe_offset=Int(row + 1)]
    var right_start = right_offsets[unsafe_offset=Int(row)]
    var right_end = right_offsets[unsafe_offset=Int(row + 1)]
    if (
        left_start < 0
        or left_end < left_start
        or left_end > left_input_bytes
        or right_start < 0
        or right_end < right_start
        or right_end > right_input_bytes
    ):
        return
    var left_length = Int(left_end - left_start) if left_valid else 0
    var right_length = Int(right_end - right_start) if right_valid else 0
    var separator_length = (
        Int(separator_bytes) if left_valid and right_valid else 0
    )
    var expected = left_length + separator_length + right_length
    if expected != destination_end - destination:
        return
    var cursor = destination
    if left_valid and right_valid:
        for i in range(Int(prefix_bytes)):
            output[unsafe_offset=cursor + i] = separator[unsafe_offset=i]
        cursor += Int(prefix_bytes)
    if left_valid:
        _copy_bytes(left_data, left_start, left_length, output, cursor)
        cursor += left_length
    if left_valid and right_valid:
        var middle = separator_length - Int(prefix_bytes + suffix_bytes)
        for i in range(middle):
            output[unsafe_offset=cursor + i] = separator[
                unsafe_offset=Int(prefix_bytes) + i
            ]
        cursor += middle
    if right_valid:
        _copy_bytes(right_data, right_start, right_length, output, cursor)
        cursor += right_length
    if left_valid and right_valid:
        var start = separator_length - Int(suffix_bytes)
        for i in range(Int(suffix_bytes)):
            output[unsafe_offset=cursor + i] = separator[
                unsafe_offset=start + i
            ]
