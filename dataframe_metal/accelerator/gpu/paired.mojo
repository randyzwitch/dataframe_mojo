"""Pairwise-valid sufficient statistics for two resident Int32 columns."""
from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.primitives import block
from std.memory import Pointer
from .filter_sum import BLOCK_SIZE, _valid

comptime PAIR_WORDS = 9


def pair_partials(
    x: Pointer[Int32, UntrackedOrigin[mut=False]],
    y: Pointer[Int32, UntrackedOrigin[mut=False]],
    xb: Pointer[UInt8, UntrackedOrigin[mut=False]],
    yb: Pointer[UInt8, UntrackedOrigin[mut=False]],
    selected: Pointer[UInt32, UntrackedOrigin[mut=False]],
    output: Pointer[Int64, MutUntrackedOrigin],
    rows: UInt32,
    stride: UInt32,
    flags: UInt32,
    x_offset: UInt32,
    y_offset: UInt32,
):
    # Products fit signed Int64 individually. Accumulate their arithmetic
    # high halves and unsigned low halves separately. Even (2**31 - 1)
    # contributions of 0xffffffff fit in one signed 64-bit partial.
    var sums = SIMD[DType.int64, 16](0)
    var row = global_idx.x
    while row < Int(rows):
        var keep = True
        if flags & 8:
            keep = Bool(
                selected[unsafe_offset=row >> 5]
                & (UInt32(1) << UInt32(row & 31))
            )
        elif flags & 4:
            keep = selected[unsafe_offset=row] != 0
        if (
            keep
            and (not (flags & 1) or _valid(xb, x_offset, row))
            and (not (flags & 2) or _valid(yb, y_offset, row))
        ):
            var a = Int64(x[unsafe_offset=row])
            var b = Int64(y[unsafe_offset=row])
            sums[0] += 1
            sums[1] += a
            sums[2] += b
            var xx = a * a
            var yy = b * b
            var xy = a * b
            sums[3] += xx >> 32
            sums[4] += xx & 0xFFFF_FFFF
            sums[5] += yy >> 32
            sums[6] += yy & 0xFFFF_FFFF
            sums[7] += xy >> 32
            sums[8] += xy & 0xFFFF_FFFF
        row += Int(stride)
    comptime for i in range(PAIR_WORDS):
        var total = block.sum[block_size=BLOCK_SIZE, broadcast=False](sums[i])
        if thread_idx.x == 0:
            output[unsafe_offset=block_idx.x * PAIR_WORDS + i] = total
