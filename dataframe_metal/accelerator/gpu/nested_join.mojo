"""Compute joined byte lengths and strict null propagation per parent."""
from max.gpu import global_idx
from std.memory import Pointer


def joined_sizes(
    parents: Pointer[Int64, UntrackedOrigin[mut=False]],
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    valid: Pointer[UInt8, UntrackedOrigin[mut=False]],
    base: Int64,
    rows: UInt32,
    separator: Int64,
    strict: UInt32,
    sizes: Pointer[Int64, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    var size = Int64(0)
    var seen = False
    var start = Int(parents[unsafe_offset=i] - base)
    var end = Int(parents[unsafe_offset=i + 1] - base)
    for j in range(start, end):
        if valid[unsafe_offset=j] == 0:
            if strict != 0:
                sizes[unsafe_offset=i] = -1
                return
            continue
        if seen:
            size += separator
        size += offsets[unsafe_offset=j + 1] - offsets[unsafe_offset=j]
        seen = True
    sizes[unsafe_offset=i] = size
