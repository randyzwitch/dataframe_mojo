"""Binary64 partial sums and evidence for order-independent accumulation."""

from std.bit import count_leading_zeros, count_trailing_zeros
from std.memory import Pointer
from max.gpu import global_idx
from .filter_sum import _valid
from .soft_binary64 import add_binary64

# Two words per thread. At most 128 contributions fit in each 16-bit
# counter. Bit positions are expressed in units of the least subnormal.
comptime ROWS_PER_PARTIAL = 128
comptime NONFINITE = 4095


def double_partials(
    source: Pointer[UInt64, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    nullable: UInt32,
    offset: UInt32,
    n: UInt32,
    parts: UInt32,
    result: Pointer[UInt64, MutUntrackedOrigin],
):
    _partials(source, bits, bits, bits, nullable, offset, 0, n, parts, result)


def chain_partials(
    source: Pointer[UInt64, UntrackedOrigin[mut=False]],
    left: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: Pointer[UInt8, UntrackedOrigin[mut=False]],
    keep: Pointer[UInt8, UntrackedOrigin[mut=False]],
    flags: UInt32,
    left_offset: UInt32,
    right_offset: UInt32,
    n: UInt32,
    parts: UInt32,
    result: Pointer[UInt64, MutUntrackedOrigin],
):
    _partials(
        source,
        left,
        right,
        keep,
        flags,
        left_offset,
        right_offset,
        n,
        parts,
        result,
    )


@always_inline
def _partials(
    source: Pointer[UInt64, UntrackedOrigin[mut=False]],
    left: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: Pointer[UInt8, UntrackedOrigin[mut=False]],
    keep: Pointer[UInt8, UntrackedOrigin[mut=False]],
    flags: UInt32,
    left_offset: UInt32,
    right_offset: UInt32,
    n: UInt32,
    parts: UInt32,
    result: Pointer[UInt64, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(parts):
        return
    var total = UInt64(0)
    var valid = 0
    var nonzero = 0
    var low = NONFINITE
    var high = 0
    var row = i
    while row < Int(n):
        if (
            (not (flags & 1) or _valid(left, left_offset, row))
            and (not (flags & 2) or _valid(right, right_offset, row))
            and (not (flags & 4) or keep[unsafe_offset=row] != 0)
        ):
            valid += 1
            var raw = source[unsafe_offset=row]
            var exponent = Int((raw >> 52) & 2047)
            var significand = raw & ((UInt64(1) << 52) - 1)
            if exponent == 2047:
                high = NONFINITE
            else:
                if exponent:
                    significand |= UInt64(1) << 52
                if significand:
                    nonzero += 1
                    var shift = max(0, exponent - 1)
                    low = min(
                        low, shift + Int(count_trailing_zeros(significand))
                    )
                    high = max(
                        high, shift + 63 - Int(count_leading_zeros(significand))
                    )
                    total = add_binary64(total, raw)
        row += Int(parts)
    result[unsafe_offset=2 * i] = total
    result[unsafe_offset=2 * i + 1] = (
        UInt64(valid)
        | (UInt64(nonzero) << 16)
        | (UInt64(low) << 32)
        | (UInt64(high) << 48)
    )
