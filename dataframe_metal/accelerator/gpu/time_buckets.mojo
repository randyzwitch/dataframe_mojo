"""Signed fixed-width temporal bucket arithmetic."""
from dataframe.time.calendar import civil_from_days
from max.gpu import global_idx
from std.memory import Pointer, bitcast


def temporal_bucket(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    step: Int64,
    origin: Int64,
    rounded: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
    faults: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var value = values[unsafe_offset=row]
    if step == 0:
        # Month start preserves the clock, but truncation returns midnight.
        var days = value // origin
        var day = civil_from_days(days)[2]
        var elapsed = (day - 1) * origin + (value % origin)
        var start = bitcast[DType.uint64](value) - bitcast[DType.uint64](
            elapsed
        )
        var boundary = bitcast[DType.int64](start)
        output[unsafe_offset=row] = boundary
        faults[unsafe_offset=row] = UInt32(boundary > value)
        return
    # Avoid subtracting the origin from a potentially minimal timestamp.
    # Distances stay in [0, step). Rounding can select a representable upper
    # boundary even when the lower boundary itself is below Int64.min.
    var remainder = value % step
    if remainder < 0:
        remainder += step
    var distance = remainder - origin
    if distance < 0:
        distance += step
    var up = rounded != 0 and distance >= step - step // 2
    var delta = step - distance if up else -distance
    var bits = bitcast[DType.uint64](value) + bitcast[DType.uint64](delta)
    var result = bitcast[DType.int64](bits)
    output[unsafe_offset=row] = result
    faults[unsafe_offset=row] = UInt32(result < value if up else result > value)
