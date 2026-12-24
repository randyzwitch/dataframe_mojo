"""Per-element counts using the same width and sign rules as the CPU."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.kernels.bitwise import bit_count
from dataframe.expr import (
    BIT_COUNT_ONES,
    BIT_COUNT_ZEROS,
    BIT_LEADING_ONES,
    BIT_LEADING_ZEROS,
    BIT_TRAILING_ONES,
    BIT_TRAILING_ZEROS,
)

comptime COUNTS: Array[Int, 6] = [
    BIT_COUNT_ONES,
    BIT_COUNT_ZEROS,
    BIT_LEADING_ONES,
    BIT_LEADING_ZEROS,
    BIT_TRAILING_ONES,
    BIT_TRAILING_ZEROS,
]


def count_bits[
    D: DType
](
    source: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    rows: UInt32,
    op: Int32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i < Int(rows):
        var value = source[unsafe_offset=i]
        comptime for j in range(len(COUNTS)):
            comptime operation = COUNTS[j]
            if op == Int32(operation):
                output[unsafe_offset=i] = bit_count[operation, D](value)
