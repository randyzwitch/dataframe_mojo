"""First non-null row per dictionary code, plus an invalid-code sentinel."""
from std.atomic import Atomic
from std.memory import Pointer
from max.gpu import global_idx


def first_codes[
    D: DType
](
    values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    base: UInt32,
    categories: UInt32,
    first: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    if nullable:
        var bit = Int(bit_offset) + row
        if not ((bits[unsafe_offset=bit >> 3] >> UInt8(bit & 7)) & 1):
            return
    var code = UInt32(values[unsafe_offset=Int(value_offset) + row])
    var address = first.unsafe_offset(Int(min(code, categories)))
    var ticket = base + UInt32(row)
    if ticket < Atomic[UInt32].load(address):
        _ = Atomic[UInt32].min(address, ticket)
