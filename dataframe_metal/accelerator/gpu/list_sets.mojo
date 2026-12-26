"""Each thread marks first occurrences in a concatenated pair of lists."""
from max.gpu import global_idx
from std.memory import Pointer


def mark_sets(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    bounds: Pointer[Int32, UntrackedOrigin[mut=False]],
    mode: UInt32,
    rows: UInt32,
    keep: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var begin = Int(bounds[unsafe_offset=2 * row])
    var split = Int(bounds[unsafe_offset=2 * row + 1])
    var end = Int(bounds[unsafe_offset=2 * row + 2])
    for i in range(begin, end):
        var sides = 0
        for j in range(begin, end):
            if values[unsafe_offset=i] == values[unsafe_offset=j]:
                if j < i:
                    sides = 0
                    break
                sides |= 1 if j < split else 2
        var chosen = sides != 0
        if mode == 1:
            chosen = sides == 3
        elif mode == 2:
            chosen = sides == 1
        elif mode == 3:
            chosen = sides == 1 or sides == 2
        keep[unsafe_offset=i] = UInt8(chosen)
