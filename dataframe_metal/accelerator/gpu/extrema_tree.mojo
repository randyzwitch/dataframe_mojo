"""Segment-tree search for nullable fixed and duration extrema."""
from max.gpu import global_idx
from std.memory import Pointer
from .lexicographic_sort import compare_codes
from .row_selection import ReadWords, WriteWords

comptime Keys = Pointer[UInt64, UntrackedOrigin[mut=False]]
comptime Nodes = Pointer[UInt64, MutUntrackedOrigin]
comptime NAN_TICKET = UInt32.max - 1


@always_inline
def _join_nodes(
    left: UInt64,
    right: UInt64,
    keys: Keys,
    rows: Int,
    planes: Int,
    minimum: UInt32,
) -> UInt64:
    # High word counts non-null observations. Low word is the earliest
    # winning ticket or a marker that forces either extreme to NaN.
    if not left:
        return right
    if not right:
        return left
    var a = UInt32(left)
    var b = UInt32(right)
    var winner = NAN_TICKET
    if a != NAN_TICKET and b != NAN_TICKET:
        var cmp = compare_codes[DType.uint64](
            keys, keys, rows, rows, planes, Int(a), Int(b)
        )
        if cmp == 0:
            winner = min(a, b)
        else:
            winner = a if (cmp < 0) == Bool(minimum) else b
    return (((left >> 32) + (right >> 32)) << 32) | UInt64(winner)


def build_extrema_level(
    keys: Keys,
    nodes: Nodes,
    length: UInt32,
    planes: UInt32,
    level: UInt32,
    minimum: UInt32,
    infinity: UInt64,
):
    var i = global_idx.x
    var rows = Int(length)
    var size = rows >> Int(level)
    if i >= size:
        return
    if level == 0:
        var leading = keys[unsafe_offset=i]
        var valid = leading == 1 if planes > 1 else leading != UInt64.max
        var leaf = UInt64(0)
        if valid:
            var word = keys[unsafe_offset=i + (rows if planes > 1 else 0)]
            var ticket = NAN_TICKET if word > infinity else UInt32(i)
            leaf = (UInt64(1) << 32) | UInt64(ticket)
        nodes[unsafe_offset=i] = leaf
        return
    # Only complete aligned runs are stored. Each level starts after the
    # previous level, with a single unused slot when its size was odd.
    var previous = 2 * (rows - (rows >> (Int(level) - 1)))
    var target = 2 * (rows - size)
    nodes[unsafe_offset=target + i] = _join_nodes(
        nodes[unsafe_offset=previous + 2 * i],
        nodes[unsafe_offset=previous + 2 * i + 1],
        keys,
        rows,
        Int(planes),
        minimum,
    )


def read_extrema_ranges(
    keys: Keys,
    nodes: Keys,
    bounds: ReadWords,
    length: UInt32,
    planes: UInt32,
    minimum: UInt32,
    width: UInt32,
    centered: UInt32,
    needed: UInt32,
    first: UInt32,
    count: UInt32,
    output: WriteWords,
):
    var i = global_idx.x
    if i >= Int(count):
        return
    var row = i + Int(first)
    var rows = Int(length)
    var after = (Int(width) + 1) // 2 if centered else 1
    var lo = max(0, row - (Int(width) - after))
    var hi = min(rows, row + after)
    if not width:
        lo = Int(bounds[unsafe_offset=2 * row])
        hi = Int(bounds[unsafe_offset=2 * row + 1])
    var size = rows
    var best = UInt64(0)
    while lo < hi:
        var base = 2 * (rows - size)
        if lo & 1:
            best = _join_nodes(
                best,
                nodes[unsafe_offset=base + lo],
                keys,
                rows,
                Int(planes),
                minimum,
            )
            lo += 1
        if hi & 1:
            hi -= 1
            best = _join_nodes(
                best,
                nodes[unsafe_offset=base + hi],
                keys,
                rows,
                Int(planes),
                minimum,
            )
        lo >>= 1
        hi >>= 1
        size >>= 1
    output[unsafe_offset=i] = (
        UInt32(best) if best != 0
        and UInt32(best >> 32) >= needed else UInt32.max
    )
