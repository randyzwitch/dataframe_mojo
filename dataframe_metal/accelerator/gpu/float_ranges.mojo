"""Device segment tree over nullable binary64 values in original row order."""
from std.memory import Pointer
from max.gpu import global_idx
from .soft_binary64 import add_binary64

comptime Words = Pointer[UInt64, MutUntrackedOrigin]
comptime ReadWords = Pointer[UInt64, UntrackedOrigin[mut=False]]
comptime FANOUT = 16


def build_float_nodes(
    tree: Words, source: UInt32, dest: UInt32, length: UInt32
):
    # Each level follows its children in one buffer. Host offsets skip
    # any incomplete group at the beginning of the input tile.
    var lane = global_idx.x
    if lane >= Int(length):
        return
    var total = UInt64(0)
    var count = UInt64(0)
    var at = (Int(source) + lane * FANOUT) * 2
    for i in range(FANOUT):
        var valid = tree[unsafe_offset=at + 1]
        if valid:
            total = add_binary64(total, tree[unsafe_offset=at])
            count += valid
        at += 2
    var out = 2 * (Int(dest) + lane)
    tree[unsafe_offset=out] = total
    tree[unsafe_offset=out + 1] = count


@always_inline
def _combine(
    tree: ReadWords,
    offset: Int,
    begin: Int,
    end: Int,
    mut total: UInt64,
    mut count: UInt64,
):
    for i in range(begin, end):
        var at = 2 * (offset + i)
        var valid = tree[unsafe_offset=at + 1]
        if valid:
            total = add_binary64(total, tree[unsafe_offset=at])
            count += valid


def float_ranges(
    tree: ReadWords,
    bounds: ReadWords,
    output: Words,
    base: UInt32,
    limit: UInt32,
    length: UInt32,
):
    var lane = global_idx.x
    if lane >= Int(length):
        return
    var interval = bounds[unsafe_offset=lane]
    var start = Int(UInt32(interval))
    var stop = Int(interval >> 32)
    var total = UInt64(0)
    var count = UInt64(0)
    # Follow WindowSegmentTree.evaluate_upper, then evaluate_leaves.
    # At each level combine the left and right fringes in that order.
    # Number nodes globally so cuts between tiles cannot alter rounding.
    var lo = (start + FANOUT - 1) // FANOUT
    var hi = stop // FANOUT
    var first = (Int(base) + FANOUT - 1) // FANOUT
    var last = Int(limit) // FANOUT
    var level = Int(limit) - Int(base)
    if lo < hi:
        while lo < hi:
            var parent_lo = (lo + FANOUT - 1) // FANOUT
            var parent_hi = hi // FANOUT
            if parent_lo >= parent_hi:
                _combine(tree, level - first, lo, hi, total, count)
                break
            _combine(tree, level - first, lo, parent_lo * FANOUT, total, count)
            _combine(tree, level - first, parent_hi * FANOUT, hi, total, count)
            level += last - first
            first = (first + FANOUT - 1) // FANOUT
            last = last // FANOUT
            lo = parent_lo
            hi = parent_hi
        _combine(
            tree,
            -Int(base),
            start,
            ((start + FANOUT - 1) // FANOUT) * FANOUT,
            total,
            count,
        )
        _combine(
            tree, -Int(base), (stop // FANOUT) * FANOUT, stop, total, count
        )
    else:
        _combine(tree, -Int(base), start, stop, total, count)
    output[unsafe_offset=lane * 2] = total
    output[unsafe_offset=lane * 2 + 1] = count
