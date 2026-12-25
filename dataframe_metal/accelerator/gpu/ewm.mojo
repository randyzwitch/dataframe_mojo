"""Preserve the CPU recurrence order, including decay across gaps."""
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
    adjust: UInt32,
    ignore: UInt32,
):
    var keep = Float32(1) - alpha
    var fresh = Float32(1) if adjust != 0 else alpha
    var weight = Float32(0)
    var state = Float32(0)
    var seen = UInt32(0)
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
                state += _product(x - state, fresh / grown)
                weight = grown if adjust != 0 else Float32(1)
            seen += 1
        elif ignore == 0 and seen > 0:
            if summed != 0:
                state *= keep
            else:
                weight *= keep
        var emit = live and seen >= needed
        result[unsafe_offset=i] = state if emit else Float32(0)
        mask[unsafe_offset=i] = UInt8(emit)
