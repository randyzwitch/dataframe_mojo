"""GPU construction of tiled Int64 row indices."""
from max.gpu import global_idx
from std.memory import Pointer


def row_index(
    output: Pointer[Int64, MutUntrackedOrigin],
    rows: UInt32,
    first: Int64,
):
    var row = global_idx.x
    if row < Int(rows):
        output[unsafe_offset=row] = first + Int64(row)
