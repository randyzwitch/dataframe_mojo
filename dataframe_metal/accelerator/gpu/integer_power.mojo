"""Checked signed integer exponentiation by squaring for resident widths."""
from max.gpu import global_idx
from std.memory import Pointer
from .arithmetic_sum import multiply_overflows


@always_inline
def _checked_power_product[D: DType](a: Int64, b: Int64) -> Tuple[Int64, Bool]:
    var product = Int64(UInt64(a) * UInt64(b))
    comptime if D == DType.int32:
        return (
            product,
            product < Int64(Int32.min) or product > Int64(Int32.max),
        )
    else:
        return (product, multiply_overflows(a, b))


@always_inline
def _integer_power[
    D: DType
](base: Int64, exponent: Int64) -> Tuple[Int64, UInt8]:
    if exponent < 0:
        return (0, 1)
    var result = Int64(1)
    var factor = base
    var remaining = exponent
    while remaining > 0:
        if remaining & 1 == 1:
            var step = _checked_power_product[D](result, factor)
            if step[1]:
                return (0, 2)
            result = step[0]
        remaining >>= 1
        if remaining > 0:
            var squared = _checked_power_product[D](factor, factor)
            if squared[1]:
                return (0, 2)
            factor = squared[0]
    return (result, 0)


def integer_power[
    D: DType
](
    left_values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    left_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right_values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    right_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    left_offset: UInt64,
    left_bit_offset: UInt64,
    left_nullable: UInt32,
    right_offset: UInt64,
    right_bit_offset: UInt64,
    right_nullable: UInt32,
    left_is_literal: UInt32,
    right_is_literal: UInt32,
    left_literal: Int64,
    right_literal: Int64,
    rows: UInt32,
    output: Pointer[Scalar[D], MutUntrackedOrigin],
    output_validity: Pointer[UInt8, MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var left_valid = (
        left_is_literal != 0
        or left_nullable == 0
        or (
            (
                (
                    left_bits[
                        unsafe_offset=Int((left_bit_offset + UInt64(row)) >> 3)
                    ]
                    >> UInt8((left_bit_offset + UInt64(row)) & 7)
                )
                & 1
            )
            != 0
        )
    )
    var right_valid = (
        right_is_literal != 0
        or right_nullable == 0
        or (
            (
                (
                    right_bits[
                        unsafe_offset=Int((right_bit_offset + UInt64(row)) >> 3)
                    ]
                    >> UInt8((right_bit_offset + UInt64(row)) & 7)
                )
                & 1
            )
            != 0
        )
    )
    if not left_valid or not right_valid:
        output[unsafe_offset=row] = 0
        output_validity[unsafe_offset=row] = 0
        status[unsafe_offset=row] = 0
        return
    var base = left_literal if left_is_literal != 0 else Int64(
        left_values[unsafe_offset=Int(left_offset) + row]
    )
    var exponent = right_literal if right_is_literal != 0 else Int64(
        right_values[unsafe_offset=Int(right_offset) + row]
    )
    var result = _integer_power[D](base, exponent)
    output[unsafe_offset=row] = result[0].cast[D]()
    output_validity[unsafe_offset=row] = UInt8(result[1] == 0)
    status[unsafe_offset=row] = result[1]
