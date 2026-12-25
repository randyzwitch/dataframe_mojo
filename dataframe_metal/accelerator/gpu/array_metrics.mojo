"""One row per fixed-width Float32 pair, with array-row null propagation."""
from std.math import isfinite, nan, sqrt
from max.gpu import global_idx
from std.memory import Pointer

comptime VECTOR_INNER = 0
comptime VECTOR_COS = 1
comptime VECTOR_DIST = 2


def array_metric_rows(
    left: Pointer[Float32, UntrackedOrigin[mut=False]],
    right: Pointer[Float32, UntrackedOrigin[mut=False]],
    row_valid: Pointer[UInt8, UntrackedOrigin[mut=False]],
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
    output_valid[unsafe_offset=Int(row)] = row_valid[unsafe_offset=Int(row)]
    if row_valid[unsafe_offset=Int(row)] == 0:
        output[unsafe_offset=Int(row)] = 0
        return
    var dot = Float32(0)
    var aa = Float32(0)
    var bb = Float32(0)
    for j in range(Int(width)):
        var x = left[unsafe_offset=Int(left_offset) + Int(row) * Int(width) + j]
        var y = right[unsafe_offset=Int(right_offset) + Int(row) * Int(width) + j]
        if kind == VECTOR_DIST:
            var delta = x - y
            dot += delta * delta
        else:
            dot += x * y
            if kind == VECTOR_COS:
                aa += x * x
                bb += y * y
    if kind == VECTOR_COS:
        var norms = aa * bb
        if isfinite(dot) and isfinite(norms) and norms >= Float32(1.1754943508222875e-38):
            dot = max(Float32(-1), min(Float32(1), dot / sqrt(norms)))
        else:
            var scale_a = Float32(0)
            var scale_b = Float32(0)
            for j in range(Int(width)):
                var x = abs(left[unsafe_offset=Int(left_offset) + Int(row) * Int(width) + j])
                var y = abs(right[unsafe_offset=Int(right_offset) + Int(row) * Int(width) + j])
                scale_a = max(scale_a, x)
                scale_b = max(scale_b, y)
            if scale_a == 0 or scale_b == 0 or not isfinite(scale_a) or not isfinite(scale_b):
                dot = nan[DType.float32]()
            else:
                dot = 0
                aa = 0
                bb = 0
                for j in range(Int(width)):
                    var x = left[unsafe_offset=Int(left_offset) + Int(row) * Int(width) + j] / scale_a
                    var y = right[unsafe_offset=Int(right_offset) + Int(row) * Int(width) + j] / scale_b
                    dot += x * y
                    aa += x * x
                    bb += y * y
                dot = max(Float32(-1), min(Float32(1), dot / sqrt(aa * bb)))
    elif kind == VECTOR_DIST:
        dot = sqrt(dot)
    output[unsafe_offset=Int(row)] = dot
