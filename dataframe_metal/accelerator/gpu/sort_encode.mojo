"""Encode one physical native sort-key span, using integer loads even for floats."""
from max.gpu import global_idx
from std.memory import Pointer
from std.sys import size_of
from ...group_key_format import float_key_word

comptime ReadBytes = Pointer[UInt8, UntrackedOrigin[mut=False]]


def encode_sort_span[
    width: Int, signed_key: Bool, floating: Bool, C: DType
](
    values: ReadBytes,
    bits: ReadBytes,
    codes: Pointer[Scalar[C], MutUntrackedOrigin],
    rows: UInt32,
    span_rows: UInt32,
    base: UInt32,
    first_plane: UInt32,
    bit_offset: UInt64,
    flags: UInt32,
):
    comptime assert width <= 32 or C == DType.uint64
    var i = global_idx.x
    if i >= Int(span_rows):
        return
    var physical = 0 if flags & 8 else i
    var bit = bit_offset + UInt64(physical)
    var valid = (flags & 4) == 0 or (
        ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) != 0
    )
    var at = Int(first_plane) * Int(rows) + Int(base) + i
    var descending = Bool(flags & 1)
    var nulls_last = Bool(flags & 2)
    comptime if width >= 64:
        if flags & 16:
            codes[unsafe_offset=at] = Scalar[C](1) if valid else Scalar[C](
                2
            ) if nulls_last else Scalar[C](0)
            at += Int(rows)
    if not valid:
        comptime if width < 64:
            codes[unsafe_offset=at] = Scalar[C].max if nulls_last else Scalar[
                C
            ](0)
        else:
            codes[unsafe_offset=at] = 0
            comptime if width == 128:
                codes[unsafe_offset=at + Int(rows)] = 0
        return
    comptime if width == 1:
        var address = physical + Int(flags >> 5)
        var bit_value = (
            values[unsafe_offset=address >> 3] >> UInt8(address & 7)
        ) & 1
        codes[unsafe_offset=at] = Scalar[C](Bool(bit_value) != descending) + 1
    elif width == 128:
        # On Apple the original low limb precedes the high limb in memory.
        # The sort compares the high limb before deciding on the low limb.
        var raw = values.unsafe_bitcast[UInt64]()
        var low = raw[unsafe_offset=2 * physical]
        var high = raw[unsafe_offset=2 * physical + 1]
        comptime if signed_key:
            high ^= UInt64(1) << 63
        codes[unsafe_offset=at] = (~high if descending else high).cast[C]()
        codes[unsafe_offset=at + Int(rows)] = (
            ~low if descending else low
        ).cast[C]()
    else:
        comptime U = (
            DType.uint8 if width
            == 8 else DType.uint16 if width
            == 16 else DType.uint32 if width
            == 32 else DType.uint64
        )
        comptime SIGN = UInt64(1) << UInt64(width - 1)
        comptime MASK = UInt64(Scalar[U].max)
        var raw = UInt64(
            values.unsafe_bitcast[Scalar[U]]()[unsafe_offset=physical]
        )
        comptime if floating:
            # Canonicalize NaNs and both zeros only in the comparison key.
            raw = float_key_word[width](raw)
            raw = (~raw & MASK) if raw & SIGN else raw ^ SIGN
        elif signed_key:
            raw ^= SIGN
        if descending:
            raw = ~raw & MASK
        comptime if width < 8 * size_of[Scalar[C]]():
            # Leave both endpoints for nulls. Full-width compact keys
            # use every rank and require a validity-free source.
            raw += 1
        codes[unsafe_offset=at] = raw.cast[C]()
