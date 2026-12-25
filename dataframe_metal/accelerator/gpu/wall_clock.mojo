"""Resolve local wall-clock times against a bounded table of UTC transitions."""
from max.gpu import global_idx
from std.memory import Pointer


def resolve_wall_clock(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    table: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    rate: Int64,
    candidates: UInt32,
    transitions: UInt32,
    policy: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var ticks = values[unsafe_offset=row]
    # Valid rows are checked by the planner. Ignore arbitrary null payloads
    # before arithmetic. Reserve both extremes for null and policy errors.
    var margin = rate * 172800
    if ticks <= Int64.min + margin or ticks >= Int64.max - margin:
        output[unsafe_offset=row] = Int64.min
        return
    var local = ticks // rate
    var count = 0
    var chosen = Int64(0)
    var base = Int(candidates)
    for i in range(base):
        var offset = table[unsafe_offset=i]
        var instant = local - offset
        var lo = 0
        var hi = Int(transitions)
        while lo < hi:
            var mid = (lo + hi) // 2
            if table[unsafe_offset=base + 2 * mid] <= instant:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0 and table[unsafe_offset=base + 2 * lo - 1] == offset:
            var value = ticks - offset * rate
            if count == 0 or (
                value > chosen if (policy & 3) == 3 else value < chosen
            ):
                chosen = value
            count += 1
    if count == 0:
        chosen = Int64.min if policy & 4 else Int64.max
    elif count > 1:
        if (policy & 3) == 0:
            chosen = Int64.max
        elif (policy & 3) == 1:
            chosen = Int64.min
    output[unsafe_offset=row] = chosen
