"""Resolve local wall-clock times against a bounded table of UTC transitions."""
from max.gpu import global_idx
from std.memory import Pointer


@always_inline
def _offset(
    table: Pointer[Int64, UntrackedOrigin[mut=False]],
    base: Int,
    count: Int,
    instant: Int64,
) -> Int64:
    var lo = 0
    var hi = count
    while lo < hi:
        var mid = (lo + hi) // 2
        if table[unsafe_offset=base + 2 * mid] <= instant:
            lo = mid + 1
        else:
            hi = mid
    # Only invalid payloads can precede the table. The host ignores them.
    return table[unsafe_offset=base + 2 * lo - 1] if lo else Int64.max


def resolve_wall_clock(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    table: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    rate: Int64,
    candidates: UInt32,
    transitions: UInt32,
    source_transitions: UInt32,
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
    if source_transitions:
        var source_base = Int(candidates) + 2 * Int(transitions)
        var source_offset = _offset(
            table, source_base, Int(source_transitions), ticks // rate
        )
        if source_offset == Int64.max:
            output[unsafe_offset=row] = Int64.min
            return
        ticks += source_offset * rate
    var local = ticks // rate
    var count = 0
    var chosen = Int64(0)
    var base = Int(candidates)
    for i in range(base):
        var offset = table[unsafe_offset=i]
        var instant = local - offset
        if _offset(table, base, Int(transitions), instant) == offset:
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


@always_inline
def _resolve(
    table: Pointer[Int64, UntrackedOrigin[mut=False]],
    base: Int,
    transitions: Int,
    local: Int64,
) -> Tuple[Int, Int64, Int64]:
    var count = 0
    var first = Int64.max
    var last = Int64.min
    for i in range(base):
        var offset = table[unsafe_offset=i]
        var instant = local - offset
        if _offset(table, base, transitions, instant) == offset:
            first = min(first, instant)
            last = max(last, instant)
            count += 1
    return (count, first, last)


@always_inline
def relocalize_seconds(
    table: Pointer[Int64, UntrackedOrigin[mut=False]],
    base: Int,
    transitions: Int,
    local: Int64,
    original: Int64,
) -> Int64:
    # Mirror TimeZone.relocalize. The host pads the table and reserves
    # Int64.max for a failed localization to be adjudicated by the CPU.
    var found = _resolve(table, base, transitions, local)
    if found[0] == 1:
        return found[1]
    var saves = base + 2 * transitions
    var save = _offset(table, saves, transitions, original)
    if found[0] > 1:
        if _offset(table, saves, transitions, found[1]) == save:
            return found[1]
        if _offset(table, saves, transitions, found[2]) == save:
            return found[2]
        return Int64.max
    var shifted = local + save
    if save == 0:
        var later = _resolve(table, base, transitions, local + 3600)
        if later[0] == 0:
            return Int64.max
        shifted = local - _offset(table, saves, transitions, later[1])
    var result = _resolve(table, base, transitions, shifted)
    return result[1] if result[0] == 1 else Int64.max
