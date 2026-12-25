"""Bounded-ratio four-quadrant angles for normal Float32 inputs."""
from std.memory import bitcast, Pointer
from std.math import atan
from max.gpu import global_idx
from .close_columns import _valid


def angles(
    ys: Pointer[Float32, UntrackedOrigin[mut=False]],
    xs: Pointer[Float32, UntrackedOrigin[mut=False]],
    ybits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    xbits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    y_offset: UInt64,
    x_offset: UInt64,
    y_bit: UInt64,
    x_bit: UInt64,
    yn: UInt32,
    xn: UInt32,
    first: UInt32,
    size: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(size):
        return
    var row = Int(first) + i
    if not _valid(ybits, y_bit, yn, row) or not _valid(xbits, x_bit, xn, row):
        output[unsafe_offset=i] = 0xFFFF_FFFF
        return
    var y = bitcast[DType.uint32](ys[unsafe_offset=Int(y_offset) + row])
    var x = bitcast[DType.uint32](xs[unsafe_offset=Int(x_offset) + row])
    var ay = y & UInt32(0x7FFF_FFFF)
    var ax = x & UInt32(0x7FFF_FFFF)
    var small = min(ax, ay)
    var large = max(ax, ay)
    # Preserve the CPU signed-axis, nonfinite and gradual-underflow rules.
    # Neither marker is a finite angle.
    if (
        small < 0x0080_0000
        or large >= 0x7F80_0000
        or (large >> 23) - (small >> 23) > 124
    ):
        output[unsafe_offset=i] = 0x7FFF_FFFF
        return
    var ratio = bitcast[DType.float32](small) / bitcast[DType.float32](large)
    var angle = atan(ratio)
    if ay > ax:
        angle = Float32(1.5707963267948966) - angle
    if x >> 31:
        angle = Float32(3.141592653589793) - angle
    output[unsafe_offset=i] = bitcast[DType.uint32](angle) | (
        y & UInt32(0x8000_0000)
    )
