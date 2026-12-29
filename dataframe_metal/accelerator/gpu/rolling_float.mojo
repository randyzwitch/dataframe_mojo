"""Fixed-row floating sums and counts in CPU segment tree order."""
from std.memory import Pointer
from max.gpu import global_idx
from .soft_binary64 import add_binary64

comptime Samples = Pointer[UInt64, UntrackedOrigin[mut=False]]
comptime Results = Pointer[UInt64, MutUntrackedOrigin]


def rolling_float(
    source: Samples,
    output: Results,
    base: UInt32,
    first: UInt32,
    rows: UInt32,
    length: UInt32,
    before: UInt32,
    after: UInt32,
):
    var lane = global_idx.x
    if lane >= Int(length):
        return
    var row = Int(first) + lane
    var start = max(0, row - Int(before))
    var stop = min(Int(rows), row + Int(after) + 1)
    # CPU window_segment_tree evaluates whole 16-row nodes before
    # updating ragged leaves, left edge then right. Below 256 rows
    # there is no complete second-level node. Align to original row
    # numbers even if a chunk or host tile starts inside a node.
    var middle = ((start + 15) // 16) * 16
    var end = (stop // 16) * 16
    var total = UInt64(0)
    var count = UInt64(0)
    for group in range(middle, end, 16):
        var partial = UInt64(0)
        for pos in range(group, group + 16):
            var at = 2 * (pos - Int(base))
            if source[unsafe_offset=at + 1]:
                partial = add_binary64(partial, source[unsafe_offset=at])
                count += 1
        total = add_binary64(total, partial)
    # A window with no complete group is a single run of leaves.
    var left_end = middle if middle < end else stop
    for pos in range(start, left_end):
        var at = 2 * (pos - Int(base))
        if source[unsafe_offset=at + 1]:
            total = add_binary64(total, source[unsafe_offset=at])
            count += 1
    if middle < end:
        for pos in range(end, stop):
            var at = 2 * (pos - Int(base))
            if source[unsafe_offset=at + 1]:
                total = add_binary64(total, source[unsafe_offset=at])
                count += 1
    output[unsafe_offset=2 * lane] = total
    output[unsafe_offset=2 * lane + 1] = count
