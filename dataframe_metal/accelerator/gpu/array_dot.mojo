"""Per-row typed Array.dot kernels with null-pair skipping."""
from max.gpu import global_idx
from std.memory import Pointer, bitcast


@always_inline
def _ordinary(x: Float32) -> Bool:
    var magnitude = bitcast[DType.uint32](x) & 0x7FFFFFFF
    return magnitude == 0 or (
        magnitude >= 0x00800000 and magnitude < 0x7F800000
    )


def array_dot[
    D: DType, R: DType
](
    left: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    right: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    left_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    left_value_offset: UInt64,
    right_value_offset: UInt64,
    left_bit_offset: UInt64,
    right_bit_offset: UInt64,
    left_nullable: UInt32,
    right_nullable: UInt32,
    rows: UInt32,
    width: UInt32,
    output: Pointer[Scalar[R], MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var total = Scalar[R](0)
    var state = UInt8(1)
    for j in range(Int(width)):
        var li = row * Int(width) + j
        var ri = li
        if left_nullable != 0:
            var bit = left_bit_offset + UInt64(li)
            if (
                (left_bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) == 0:
                continue
        if right_nullable != 0:
            var bit = right_bit_offset + UInt64(ri)
            if (
                (right_bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) == 0:
                continue
        var x = left[unsafe_offset=Int(left_value_offset) + li]
        var y = right[unsafe_offset=Int(right_value_offset) + ri]
        comptime if D == DType.int32:
            var product = Int64(x) * Int64(y)
            if product < Int64(Int32.min) or product > Int64(Int32.max):
                state = 2
                break
            # At most 4096 valid Int32 products fit in an Int64 total.
            total += product.cast[R]()
        else:
            if not _ordinary(Float32(x)) or not _ordinary(Float32(y)):
                state = 2
                break
            var product = Float32(x) * Float32(y)
            # CPU list_product rounds before list_sum. Keep that
            # intermediate observable and replay exceptional values.
            if not _ordinary(product) or (product == 0 and x != 0 and y != 0):
                state = 2
                break
            var previous = Float32(total)
            total += product.cast[R]()
            if not _ordinary(Float32(total)) or (
                total == 0 and previous != -product
            ):
                state = 2
                break
    output[unsafe_offset=row] = total
    status[unsafe_offset=row] = state
