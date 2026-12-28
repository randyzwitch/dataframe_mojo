"""One row per fixed-width Float32 pair, with array-row null propagation."""
from std.math import sqrt
from std.memory import bitcast
from dataframe.expr import VECTOR_DISTANCE, VECTOR_COSINE_SIMILARITY
from max.gpu import global_idx
from std.memory import Pointer


def array_metric_rows(
    left: Pointer[Float32, UntrackedOrigin[mut=False]],
    right: Pointer[Float32, UntrackedOrigin[mut=False]],
    left_offset: UInt64,
    right_offset: UInt64,
    rows: UInt32,
    width: UInt32,
    kind: UInt32,
    output: Pointer[Float32, MutUntrackedOrigin],
    output_valid: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var dot = Float32(0)
    var aa = Float32(0)
    var bb = Float32(0)
    var state = UInt8(1)
    for j in range(Int(width)):
        var x = left[unsafe_offset=Int(left_offset) + Int(row) * Int(width) + j]
        var y = right[
            unsafe_offset=Int(right_offset) + Int(row) * Int(width) + j
        ]
        var xm = bitcast[DType.uint32](x) & 0x7FFF_FFFF
        var ym = bitcast[DType.uint32](y) & 0x7FFF_FFFF
        if (
            xm >= 0x7F80_0000
            or ym >= 0x7F80_0000
            or (xm != 0 and xm < 0x0080_0000)
            or (ym != 0 and ym < 0x0080_0000)
        ):
            state = 2
        if kind == UInt32(VECTOR_DISTANCE):
            var delta = x - y
            dot += delta * delta
        else:
            dot += x * y
            if kind == UInt32(VECTOR_COSINE_SIMILARITY):
                aa += x * x
                bb += y * y
    if kind == UInt32(VECTOR_COSINE_SIMILARITY):
        var norms = aa * bb
        var magnitude = bitcast[DType.uint32](norms) & 0x7FFF_FFFF
        # Leave zero vectors and the rescaled cosine path to the CPU.
        if magnitude < 0x0080_0000 or magnitude >= 0x7F80_0000:
            state = 2
        else:
            dot = max(Float32(-1), min(Float32(1), dot / sqrt(norms)))
    elif kind == UInt32(VECTOR_DISTANCE):
        dot = sqrt(dot)
    if (bitcast[DType.uint32](dot) & 0x7FFF_FFFF) >= 0x7F80_0000:
        state = 2
    output[unsafe_offset=Int(row)] = dot
    output_valid[unsafe_offset=Int(row)] = state
