"""Fixed temporal shifts with host overflow validation."""
from max.gpu import global_idx
from std.memory import Pointer, bitcast


def offset_ticks(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    delta: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var value = values[unsafe_offset=row]
    var shifted = bitcast[DType.uint64](value) + bitcast[DType.uint64](delta)
    output[unsafe_offset=row] = bitcast[DType.int64](shifted)
