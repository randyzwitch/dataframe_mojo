from max.gpu import global_idx
from std.memory import Pointer


def _increment(
    data: Pointer[Int32, MutUntrackedOrigin], rows: UInt32, delta: Int32
):
    var i = global_idx.x
    if i < Int(rows):
        data[unsafe_offset=i] += delta
