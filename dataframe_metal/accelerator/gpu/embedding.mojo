"""Score one query and encode signed integer keys for the stable Top-K kernel."""

from max.gpu import global_idx
from std.math import sqrt
from std.memory import Pointer, bitcast

comptime DOT = 0
comptime COSINE = 1
comptime DISTANCE = 2


def score_rows(
    matrix: Pointer[Float32, UntrackedOrigin[mut=False]],
    queries: Pointer[Float32, UntrackedOrigin[mut=False]],
    mask: Pointer[UInt8, UntrackedOrigin[mut=False]],
    keys: Pointer[Int32, MutUntrackedOrigin],
    selected: Pointer[UInt32, MutUntrackedOrigin],
    rows: Int32,
    width: Int32,
    offset: Int32,
    metric: Int32,
    masked: Int32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    selected[unsafe_offset=row] = 0
    if masked and not mask[unsafe_offset=row]:
        return
    var score = Float32(0)
    var xx = Float32(0)
    var yy = Float32(0)
    for j in range(Int(width)):
        var x = matrix[unsafe_offset=row * Int(width) + j]
        var y = queries[unsafe_offset=Int(offset) + j]
        if metric == DISTANCE:
            score += (x - y) * (x - y)
        else:
            score += x * y
            if metric == COSINE:
                xx += x * x
                yy += y * y
    if metric == COSINE:
        if xx == 0 or yy == 0:
            return
        score = min(Float32(1), max(Float32(-1), score / sqrt(xx * yy)))
    elif metric == DISTANCE:
        score = sqrt(score)
    # Flip the magnitude bits of negative floats so signed integer order
    # matches numeric order. Both signed zeros get the same tie key.
    var bits = bitcast[DType.int32](score)
    keys[unsafe_offset=row] = Int32(0) if score == 0 else (
        bits ^ Int32.max if bits < 0 else bits
    )
    selected[unsafe_offset=row] = 1
