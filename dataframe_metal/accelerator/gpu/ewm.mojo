"""Preserve the CPU recurrence order, including decay across gaps."""
from std.math import sqrt
from std.memory import Pointer


@no_inline
def _product(a: Float32, b: Float32) -> Float32:
    return a * b


def weighted_rows(
    values: Pointer[Float32, UntrackedOrigin[mut=False]],
    valid: Pointer[UInt8, UntrackedOrigin[mut=False]],
    result: Pointer[Float32, MutUntrackedOrigin],
    mask: Pointer[UInt8, MutUntrackedOrigin],
    rows: UInt32,
    alpha: Float32,
    needed: UInt32,
    summed: UInt32,
    spread: UInt32,
    deviation: UInt32,
    biased: UInt32,
    adjust: UInt32,
    ignore: UInt32,
):
    var keep = Float32(1) - alpha
    var fresh = Float32(1) if adjust != 0 else alpha
    var weight = Float32(0)
    var state = Float32(0)
    var seen = UInt32(0)
    var carry = Float32(0)
    var cov = Float32(0)
    var weights = Float32(1)
    var squares = Float32(1)
    for i in range(Int(rows)):
        var live = valid[unsafe_offset=i] != 0
        if live:
            var x = values[unsafe_offset=i]
            if seen == 0:
                state = x
                weight = 1
            elif summed != 0:
                state = _product(state, keep) + x
            else:
                var grown = _product(weight, keep) + fresh
                var share = fresh / grown
                if spread != 0:
                    weight *= keep
                    weights *= keep
                    squares *= keep * keep
                    var apart = (x - state) - carry
                    var step = _product(share, apart) + carry
                    var updated = state + step
                    var moment = cov + _product(share * apart, apart)
                    cov = _product(weight / grown, moment) + (updated - updated)
                    var added = updated - state
                    carry = (state - (updated - added)) + (step - added)
                    weights += fresh
                    squares += _product(fresh, fresh)
                    if adjust == 0:
                        weights /= grown
                        squares /= grown * grown
                    state = updated
                else:
                    state += _product(x - state, share)
                weight = grown if adjust != 0 else Float32(1)
            seen += 1
        elif ignore == 0 and seen > 0:
            if summed != 0:
                state *= keep
            else:
                weight *= keep
                weights *= keep
                squares *= keep * keep
        var emit = live and seen >= needed
        var value = state
        if spread != 0 and emit:
            value = cov
            if biased == 0:
                var numerator = _product(weights, weights)
                var denominator = numerator - squares
                emit = denominator > 0
                if emit:
                    value = numerator / denominator * cov
            if deviation != 0:
                value = sqrt(value)
        result[unsafe_offset=i] = value if emit else Float32(0)
        mask[unsafe_offset=i] = UInt8(emit)
