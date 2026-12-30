"""Binary64 totals, masked counts and stable extrema over bounded windows."""

from std.bit import count_leading_zeros, count_trailing_zeros
from std.memory import Pointer
from max.gpu import global_idx
from .filter_sum import _valid
from .soft_binary64 import add_binary64
from .ordered_value import float64_extreme_code

# One byte each for selected and valid counts. A local position counts
# selected rows, including null measures, across a contiguous partial.
comptime ROWS_PER_PARTIAL = 128
comptime NONFINITE = 4095
comptime TOTAL = UInt32(1)
comptime EXTREMA = UInt32(2)
# The resident filter can supply a packed bit or a UInt32 per row.
# The latter shares the numeric summary grid's existing selection.
comptime PACKED_SELECTION = UInt32(8)
comptime WORD_SELECTION = UInt32(16)


@always_inline
def partial_width(mode: UInt32) -> Int:
    # Metadata, optional sum, optional minimum, maximum and positions.
    return 1 + Int(mode & TOTAL) + 3 * Int(Bool(mode & EXTREMA))


def double_partials(
    source: Pointer[UInt64, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    mode: UInt32,
    nullable: UInt32,
    offset: UInt32,
    n: UInt32,
    parts: UInt32,
    result: Pointer[UInt64, MutUntrackedOrigin],
):
    _partials(
        source, bits, bits, bits, mode, 0, nullable, offset, 0, n, parts, result
    )


def chain_partials(
    source: Pointer[UInt64, UntrackedOrigin[mut=False]],
    left: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: Pointer[UInt8, UntrackedOrigin[mut=False]],
    keep: Pointer[UInt8, UntrackedOrigin[mut=False]],
    mode: UInt32,
    predicate: UInt32,
    measure: UInt32,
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
        mode,
        predicate,
        measure,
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
    mode: UInt32,
    predicate: UInt32,
    measure: UInt32,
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
    var selected = 0
    var minimum = UInt64(0)
    var maximum = UInt64(0)
    var arg_min = 0
    var arg_max = 0
    var special = UInt64(0)
    var extrema = Bool(mode & EXTREMA)
    # Keep coalesced loads for totals. Ordered partials must be contiguous
    # so their local ranks compose by adding the preceding selected counts.
    var row = i * ROWS_PER_PARTIAL if extrema else i
    var end = min(Int(n), row + ROWS_PER_PARTIAL) if extrema else Int(n)
    var step = 1 if extrema else Int(parts)
    while row < end:
        var at = row
        row += step
        if predicate & 4 and not keep[unsafe_offset=at]:
            continue
        if predicate & PACKED_SELECTION and not _valid(keep, 0, at):
            continue
        if (
            predicate & WORD_SELECTION
            and not keep.unsafe_bitcast[UInt32]()[unsafe_offset=at]
        ):
            continue
        var missing = UInt32(0)
        if (predicate | measure) & 1 and not _valid(left, left_offset, at):
            missing |= 1
        if (predicate | measure) & 2 and not _valid(right, right_offset, at):
            missing |= 2
        if missing & predicate:
            continue
        selected += 1
        if missing & measure:
            continue
        valid += 1
        var raw = source[unsafe_offset=at]
        if extrema:
            var lo = float64_extreme_code(raw, True)
            var hi = float64_extreme_code(raw, False)
            if valid == 1 or lo > float64_extreme_code(minimum, True):
                minimum = raw
                arg_min = selected - 1
            if valid == 1 or hi > float64_extreme_code(maximum, False):
                maximum = raw
                arg_max = selected - 1
            if lo == 0:
                special |= 1
            elif (raw << 1) == 0:
                # Track both zero signs and the final sign for nan_min/max.
                var sign = raw >> 63
                special = (special & 7) | (UInt64(2) << sign) | (sign << 3)
        if mode & TOTAL:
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
    var width = partial_width(mode)
    var base = width * i
    result[unsafe_offset=base] = (
        UInt64(valid)
        | (UInt64(selected) << 8)
        | (UInt64(nonzero) << 16)
        | (UInt64(low) << 32)
        | (UInt64(high) << 48)
    )
    if mode & TOTAL:
        result[unsafe_offset=base + 1] = total
    if extrema:
        result[unsafe_offset=base + width - 3] = minimum
        result[unsafe_offset=base + width - 2] = maximum
        result[unsafe_offset=base + width - 1] = (
            UInt64(arg_min) | (UInt64(arg_max) << 8) | (special << 16)
        )
