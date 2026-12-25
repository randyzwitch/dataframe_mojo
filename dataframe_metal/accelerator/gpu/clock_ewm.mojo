from .ewm import _product
from std.memory import Pointer


def clock_rows(
    values: Pointer[Float32, UntrackedOrigin[mut=False]],
    valid: Pointer[UInt8, UntrackedOrigin[mut=False]],
    result: Pointer[Float32, MutUntrackedOrigin],
    mask: Pointer[UInt8, MutUntrackedOrigin],
    rows: UInt32,
    factors: Pointer[Float32, UntrackedOrigin[mut=False]],
    summed: UInt32,
):
    var state = Float32(0)
    var started = False
    for i in range(Int(rows)):
        mask[unsafe_offset=i] = valid[unsafe_offset=i]
        result[unsafe_offset=i] = 0
        if valid[unsafe_offset=i] != 0:
            var x = values[unsafe_offset=i]
            if not started:
                state = x
                started = True
            elif summed != 0 or x != state:
                var decay = factors[unsafe_offset=i]
                var gain = Float32(1) if summed != 0 else Float32(1) - decay
                state = _product(decay, state) + _product(gain, x)
            result[unsafe_offset=i] = state
