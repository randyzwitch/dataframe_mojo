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
