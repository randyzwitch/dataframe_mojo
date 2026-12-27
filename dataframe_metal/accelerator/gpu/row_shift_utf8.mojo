"""Copy shifted raw UTF8 rows or a literal fill into bounded output bytes."""
from max.gpu import global_idx
from std.memory import Pointer


def shift_utf8(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    literal: Pointer[UInt8, UntrackedOrigin[mut=False]],
    output_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    bit_offset: UInt32,
    has_validity: UInt32,
    literal_bytes: UInt32,
    period: Int32,
    input_bytes: Int64,
    output_bytes: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var destination = Int(output_offsets[unsafe_offset=row])
    var destination_end = Int(output_offsets[unsafe_offset=row + 1])
    if (
        destination < 0
        or destination_end < destination
        or destination_end > Int(output_bytes)
    ):
        return
    var source = Int64(row) - Int64(period)
    if source < 0 or source >= Int64(rows):
        if destination_end - destination != Int(literal_bytes):
            return
        for i in range(Int(literal_bytes)):
            output[unsafe_offset=destination + i] = literal[unsafe_offset=i]
        return
    var valid = True
    if has_validity != 0:
        var bit = bit_offset + UInt32(source)
        valid = (
            (validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
        ) != 0
    if not valid:
        return
    var first = offsets[unsafe_offset=Int(source)]
    var last = offsets[unsafe_offset=Int(source + 1)]
    if first < 0 or last < first or last > input_bytes:
        return
    if last - first != Int64(destination_end - destination):
        return
    for i in range(Int(last - first)):
        output[unsafe_offset=destination + i] = data[
            unsafe_offset=Int(first) + i
        ]
