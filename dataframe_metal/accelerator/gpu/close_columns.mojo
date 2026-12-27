"""Three-way tolerance comparison. Uncertain rows use the CPU Float64 rule."""
from std.memory import Pointer, bitcast
from max.gpu import global_idx


@always_inline
def _valid(
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    offset: UInt64,
    nullable: UInt32,
    row: Int,
) -> Bool:
    if not nullable:
        return True
    var bit = Int(offset) + row
    return Bool((bits[unsafe_offset=bit >> 3] >> UInt8(bit & 7)) & 1)


def close_columns[
    D: DType
](
    x: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    xb: Pointer[UInt8, UntrackedOrigin[mut=False]],
    y: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    yb: Pointer[UInt8, UntrackedOrigin[mut=False]],
    x_offset: UInt64,
    x_bit_offset: UInt64,
    x_nullable: UInt32,
    y_offset: UInt64,
    y_bit_offset: UInt64,
    y_nullable: UInt32,
    absolute: Float32,
    relative: Float32,
    first: UInt32,
    length: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var lane = global_idx.x
    if lane >= Int(length):
        return
    var row = Int(first) + lane
    if not _valid(xb, x_bit_offset, x_nullable, row) or not _valid(
        yb, y_bit_offset, y_nullable, row
    ):
        output[unsafe_offset=lane] = 2
        return
    var a = x[unsafe_offset=Int(x_offset) + row]
    var b = y[unsafe_offset=Int(y_offset) + row]
    var delta: Float32
    comptime if D == DType.float32:
        # Detect subnormal and nonfinite inputs from bits, even if the GPU
        # flushes denormals or permits fast floating-point comparisons.
        var ax = bitcast[DType.uint32](a) & 0x7FFF_FFFF
        var bx = bitcast[DType.uint32](b) & 0x7FFF_FFFF
        if (
            (ax and ax < 0x0080_0000)
            or (bx and bx < 0x0080_0000)
            or max(ax, bx) >= 0x7F80_0000
        ):
            output[unsafe_offset=lane] = 3
            return
        delta = Float32(abs(a - b))
    else:
        # Widen before subtracting so adjacent large integers remain distinct.
        delta = Float32(abs(Int64(a) - Int64(b)))
    if a == b:
        output[unsafe_offset=lane] = 1
        return
    var scale = max(abs(Float32(a)), abs(Float32(b)))
    var bound = max(absolute, relative * scale)
    var largest = max(bound, delta)
    # Each side has at most three Float32 roundings. Use a wider band
    # than that accumulated error and defer underflow and overflow.
    if (
        bitcast[DType.uint32](largest) >= 0x7F80_0000
        or largest < Float32(1e-35)
        or abs(delta - bound) <= largest * Float32(2e-6)
    ):
        output[unsafe_offset=lane] = 3
    else:
        output[unsafe_offset=lane] = UInt8(delta < bound)
