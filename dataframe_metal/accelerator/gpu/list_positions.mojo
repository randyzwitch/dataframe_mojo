"""Compute per-parent lengths or nullable child positions from Arrow offsets."""
from max.gpu import global_idx
from std.memory import Pointer


def list_positions(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    output: Pointer[Int64, MutUntrackedOrigin],
    rows: UInt32,
    index: Int64,
    lengths: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var start = offsets[unsafe_offset=row]
    var count = offsets[unsafe_offset=row + 1] - start
    if lengths:
        output[unsafe_offset=row] = count
        return
    var at = count + index if index < 0 else index
    output[unsafe_offset=row] = start + at if at >= 0 and at < count else -1


def list_bool_reduce(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    child_values: Pointer[UInt8, UntrackedOrigin[mut=False]],
    child_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    reduce_all: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    # The upload packs only the child span of this window from bit zero.
    var first = offsets[]
    var start = offsets[unsafe_offset=row] - first
    var end = offsets[unsafe_offset=row + 1] - first
    if start < 0 or end < start or end > Int64(child_rows):
        output[unsafe_offset=row] = 2
        return
    var result = reduce_all != 0
    for element in range(Int(start), Int(end)):
        var mask = UInt8(1) << UInt8(element & 7)
        if (child_validity[unsafe_offset=element >> 3] & mask) == 0:
            continue
        var value = (child_values[unsafe_offset=element >> 3] & mask) != 0
        if value != (reduce_all != 0):
            result = reduce_all == 0
            break
    output[unsafe_offset=row] = UInt8(result)
