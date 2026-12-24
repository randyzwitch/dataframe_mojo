"""Small fixed-row integer rolling extrema windows."""
from max.gpu import global_idx
from std.memory import Pointer


def rolling_extrema[
    D: DType,
](
    values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    width: UInt32,
    needed: UInt32,
    centered: UInt32,
    minimum: UInt32,
    output: Pointer[Scalar[D], MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var after = 1 if centered == 0 else (Int(width) + 1) // 2
    var before = Int(width) - after
    var lo = max(0, Int(row) - before)
    var hi = min(Int(rows), Int(row) + after)
    var count = 0
    var has_value = False
    var best = Scalar[D](0)
    for at in range(lo, hi):
        var present = (
            nullable == 0
            or (
                (
                    bits[unsafe_offset=Int((bit_offset + UInt64(at)) >> 3)]
                    >> UInt8((bit_offset + UInt64(at)) & 7)
                )
                & 1
            )
            != 0
        )
        if present:
            var value = values[unsafe_offset=Int(value_offset) + at]
            if not has_value:
                best = value
                has_value = True
            else:
                if minimum != 0:
                    if value < best:
                        best = value
                else:
                    if value > best:
                        best = value
            count += 1
    var valid = has_value and count >= Int(needed)
    output[unsafe_offset=Int(row)] = best if valid else Scalar[D](0)
    status[unsafe_offset=Int(row)] = UInt8(valid)
