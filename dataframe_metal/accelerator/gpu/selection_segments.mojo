"""Select row tickets across independent spans without 64-bit atomic operations."""
from max.gpu import global_idx
from std.atomic import Atomic
from std.memory import Pointer
from .filter_sum import _valid
from .group_hash import NO_GROUP
from .multi_reduce import Bytes
from .ordered_value import float64_extreme_code, ordered_bits
from .word_group import claim_word_group

comptime Words = Pointer[UInt32, MutUntrackedOrigin]


@always_inline
def extreme_code(raw: UInt64, tag: UInt32, minimum: Bool) -> UInt64:
    if tag == 4:
        return float64_extreme_code(raw, minimum)
    var code = raw
    if tag == 2:
        var bits = UInt32(raw)
        var magnitude = bits & UInt32(0x7FFF_FFFF)
        if magnitude > UInt32(0x7F80_0000):
            return 0
        if magnitude == 0:
            bits = 0
        code = UInt64(~bits if bits >> 31 else bits ^ UInt32(0x8000_0000))
    elif tag == 1:
        code ^= UInt64(1) << 63
    elif tag == 0:
        code ^= UInt64(1) << 31
    return ~code if minimum else code


def selection_segment[
    phase: Int
](
    key: Bytes,
    key_bits: Bytes,
    values: Bytes,
    bits: Bytes,
    key_offset: UInt32,
    descriptor: UInt64,
    base: UInt32,
    rows: UInt32,
    keyed: UInt32,
    capacity: UInt32,
    fields: UInt32,
    field: UInt32,
    policy: UInt32,
    table: Words,
    first: Words,
    state: Words,
    control: Words,
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    if i == 0:
        _ = Atomic[UInt32].fetch_add(
            control.unsafe_offset(2 + phase), UInt32(1)
        )
    var slot = UInt32(0)
    if keyed == 3:
        slot = key.unsafe_bitcast[UInt32]()[unsafe_offset=i]
        if slot == NO_GROUP:
            return
    elif keyed:
        var present = keyed == 1 or _valid(key_bits, key_offset, i)
        var raw = key.unsafe_bitcast[UInt32]()[
            unsafe_offset=i
        ] if present else UInt32(0)
        slot = claim_word_group(raw, present, table, capacity, control)
        if slot == NO_GROUP:
            return
    var row = base + UInt32(i)
    var at = Int(slot) * Int(fields) + Int(field)
    var outp = state.unsafe_offset(8 * at)
    var lows = state.unsafe_offset(8 * Int(capacity) * Int(fields) + 2 * at)
    var valid = not ((descriptor >> 32) & 1) or _valid(
        bits, UInt32(descriptor), i
    )
    var included = valid or not (policy & 16)
    comptime if phase == 0:
        if field == 0:
            _ = Atomic[UInt32].max(first.unsafe_offset(Int(slot)), ~row)
        if included and policy & 1:
            _ = Atomic[UInt32].max(outp, ~row)
        if included and policy & 2:
            _ = Atomic[UInt32].max(outp.unsafe_offset(1), row + 1)
    if not (policy & 12):
        return
    comptime if phase == 3:
        comptime for side in range(2):
            if included and policy & UInt32(4 << side):
                var ticket = outp[unsafe_offset=2 + side]
                if ticket and row < ~ticket:
                    _ = Atomic[UInt32].fetch_add(
                        outp.unsafe_offset(4 + side), UInt32(1)
                    )
    else:
        if not valid:
            return
        var tag = UInt32(descriptor >> 33)
        var raw = ordered_bits(values, tag, i)
        comptime for side in range(2):
            if policy & UInt32(4 << side):
                var code = extreme_code(raw, tag, side == 0)
                var high = UInt32(code >> 32)
                var low = UInt32(code)
                comptime if phase == 0:
                    _ = Atomic[UInt32].max(outp.unsafe_offset(6 + side), high)
                elif phase == 1:
                    if high == outp[unsafe_offset=6 + side]:
                        _ = Atomic[UInt32].max(lows.unsafe_offset(side), low)
                else:
                    if (
                        high == outp[unsafe_offset=6 + side]
                        and low == lows[unsafe_offset=side]
                    ):
                        _ = Atomic[UInt32].max(
                            outp.unsafe_offset(2 + side), ~row
                        )
