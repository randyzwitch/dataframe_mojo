"""Per-element counts using the same width and sign rules as the CPU."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.kernels.bitwise import bit_count, _shifted
from dataframe.expr import (
    SHIFT_LEFT,
    SHIFT_RIGHT,
    AND,
    OR,
    XOR,
    NOT,
    BITWISE_AND,
    BITWISE_OR,
    BITWISE_XOR,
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


def transform_bits[
    D: DType, O: DType
](
    source: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    rows: UInt32,
    op: Int32,
    literal: Int64,
    output: Pointer[Scalar[O], MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    var value = source[unsafe_offset=i].cast[O]()
    var mask = literal.cast[O]()
    if op == Int32(SHIFT_LEFT):
        value = _shifted[SHIFT_LEFT, O](value, Int(literal))
    elif op == Int32(SHIFT_RIGHT):
        value = _shifted[SHIFT_RIGHT, O](value, Int(literal))
    elif op == Int32(AND):
        value &= mask
    elif op == Int32(OR):
        value |= mask
    elif op == Int32(XOR):
        value ^= mask
    elif op == Int32(NOT):
        value = ~value
    output[unsafe_offset=i] = value


@always_inline
def merge_bits[D: DType](a: Scalar[D], b: Scalar[D], op: Int32) -> Scalar[D]:
    if op == Int32(BITWISE_AND):
        return a & b
    if op == Int32(BITWISE_OR):
        return a | b
    return a ^ b


def reduce_bits[
    D: DType
](
    source: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    op: Int32,
    stride: UInt32,
    values: Pointer[Scalar[D], MutUntrackedOrigin],
    occupied: Pointer[UInt8, MutUntrackedOrigin],
):
    var lane = Int(global_idx.x)
    if lane >= Int(stride):
        return
    var total = Scalar[D](0)
    var found = False
    var row = lane
    while row < Int(rows):
        var bit = offset + UInt64(row)
        if (
            nullable == 0
            or ((validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1)
            != 0
        ):
            var value = source[unsafe_offset=row]
            total = merge_bits[D](total, value, op) if found else value
            found = True
        row += Int(stride)
    values[unsafe_offset=lane] = total
    occupied[unsafe_offset=lane] = UInt8(found)
