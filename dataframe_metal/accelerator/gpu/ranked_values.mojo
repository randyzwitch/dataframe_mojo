"""Gather only the ranked payload, retaining the stored representation."""
from max.gpu import global_idx
from std.memory import Pointer
from .topk import CLASS_BIT, NO_TICKET


def ranked_values(
    ids: Pointer[UInt32, UntrackedOrigin[mut=False]],
    source: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    count: UInt32,
    width: UInt32,
    value_bit: UInt32,
    validity_bit: UInt64,
    nullable: UInt32,
    values: Pointer[UInt8, MutUntrackedOrigin],
    valid: Pointer[UInt8, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(count):
        return
    var ticket = ids[unsafe_offset=i]
    var row = Int(ticket & ~CLASS_BIT)
    if ticket == NO_TICKET or row >= Int(rows):
        valid[unsafe_offset=i] = 2
        return
    var bit = Int(validity_bit) + row
    var present = UInt8(1)
    if nullable:
        present = (bits[unsafe_offset=bit // 8] >> UInt8(bit % 8)) & 1
    valid[unsafe_offset=i] = present
    if width == 0:
        var at = Int(value_bit) + row
        values[unsafe_offset=i] = (
            source[unsafe_offset=at // 8] >> UInt8(at % 8)
        ) & 1
    else:
        # Byte copies preserve Float64 payloads without GPU arithmetic.
        var size = Int(width)
        for j in range(size):
            values[unsafe_offset=i * size + j] = source[
                unsafe_offset=row * size + j
            ]
