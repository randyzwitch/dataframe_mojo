"""Combine Int32 duration fields without overflowing intermediate products."""
from max.gpu import global_idx
from std.memory import Pointer


def _component(value: Int64, scale: Int64, per_tick: Int64) -> Int64:
    # The CPU truncates each component individually toward zero.
    var ticks = (abs(value) * scale) // per_tick
    return -ticks if value < 0 else ticks


def duration_ticks_int32(
    components: Pointer[Int32, UntrackedOrigin[mut=False]],
    rows: UInt32,
    per_tick: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
    errors: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var base = row * 8
    # Sum the integral seconds before scaling. The biggest possible
    # intermediate is below 2^51 for signed Int32 components.
    var seconds = Int64(components[unsafe_offset=base]) * 604800
    seconds += Int64(components[unsafe_offset=base + 1]) * 86400
    seconds += Int64(components[unsafe_offset=base + 2]) * 3600
    seconds += Int64(components[unsafe_offset=base + 3]) * 60
    seconds += Int64(components[unsafe_offset=base + 4])
    var ticks = _component(
        Int64(components[unsafe_offset=base + 5]), 1000000, per_tick
    )
    ticks += _component(
        Int64(components[unsafe_offset=base + 6]), 1000, per_tick
    )
    ticks += _component(Int64(components[unsafe_offset=base + 7]), 1, per_tick)
    var rate = Int64(1000000000) // per_tick
    var carry = ticks // rate
    seconds += carry
    ticks -= carry * rate
    # Express the final magnitude as two terms of the same sign. This
    # handles opposite-signed components and the asymmetric Int64 bound.
    if seconds < 0 and ticks > 0:
        seconds += 1
        ticks -= rate
    elif seconds > 0 and ticks < 0:
        seconds -= 1
        ticks += rate
    var negative = seconds < 0 or ticks < 0
    var limit = UInt64(Int64.max) + UInt64(negative)
    var rest = UInt64(abs(ticks))
    var overflow = UInt64(abs(seconds)) > (limit - rest) // UInt64(rate)
    errors[unsafe_offset=row] = UInt8(overflow)
    var value = Int64(0)
    if not overflow:
        var magnitude = UInt64(abs(seconds)) * UInt64(rate) + rest
        if magnitude > UInt64(Int64.max):
            value = Int64.min
        else:
            value = -Int64(magnitude) if negative else Int64(magnitude)
    output[unsafe_offset=row] = value
