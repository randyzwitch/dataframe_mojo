"""Native numeric value operations without device Float64 arithmetic."""
from std.memory import bitcast
from std.math import (
    sqrt,
    exp,
    log,
    sin,
    cos,
    tan,
    asin,
    acos,
    atan,
    tanh,
    sinh,
    cosh,
    asinh,
    acosh,
    atanh,
    log1p,
)
from std.bit import count_trailing_zeros
from dataframe.expr import (
    NEG,
    ABS,
    SIGN,
    FLOOR,
    CEIL,
    TRUNCATE,
    ROUND,
    CLIP_LOW,
    CLIP_HIGH,
    DIV,
    FLOORDIV,
    MOD,
    SIN,
    COS,
    TAN,
    CBRT,
    COT,
    ARCSIN,
    ARCCOS,
    ARCTAN,
    TANH,
    SINH,
    COSH,
    ARCSINH,
    ARCCOSH,
    ARCTANH,
    LOG1P,
    SQRT,
    EXP,
    LOG,
    LOG_BASE,
    DEGREES,
    RADIANS,
)


@always_inline
def numeric_unary(op: Int) -> Bool:
    return (
        op == NEG
        or op == ABS
        or op == SIGN
        or op == FLOOR
        or op == CEIL
        or op == TRUNCATE
        or op == ROUND
    )


@always_inline
def float32_unary_bits(raw: UInt32, op: Int) -> UInt32:
    """Exact bit operations, including subnormals and signed zero.

    ROUND is the CPU's zero-decimal half-away operation. In particular,
    ROUND(-0.0) produces +0.0, while rounding a small negative value can
    produce -0.0. No floating arithmetic may flush a subnormal operand.
    """
    var sign = raw & 0x8000_0000
    var magnitude = raw & 0x7FFF_FFFF
    if op == NEG:
        return raw ^ 0x8000_0000
    if op == ABS:
        return magnitude
    if op == SIGN:
        return (
            raw if magnitude == 0
            or magnitude > 0x7F80_0000 else sign | 0x3F80_0000
        )
    if magnitude >= 0x7F80_0000:
        return raw
    if op == ROUND and magnitude == 0:
        return 0
    var exponent = Int(magnitude >> 23) - 127
    if exponent >= 23:
        return raw
    if exponent < 0:
        if magnitude == 0:
            return raw
        var unit = (op == FLOOR and sign != 0) or (op == CEIL and sign == 0)
        unit = unit or (op == ROUND and exponent == -1)
        return sign | (UInt32(0x3F80_0000) if unit else UInt32(0))
    var unit = UInt32(1) << UInt32(23 - exponent)
    var fraction = magnitude & (unit - 1)
    var whole = magnitude - fraction
    if fraction != 0 and (
        (op == FLOOR and sign != 0)
        or (op == CEIL and sign == 0)
        or (op == ROUND and fraction >= unit >> 1)
    ):
        whole += unit
    return sign | whole


@always_inline
def integer_unary_bits(
    bits: UInt64, tag: UInt32, op: Int
) -> Tuple[UInt64, Bool]:
    var value = bitcast[DType.int64](bits)
    if op == NEG or op == ABS:
        if value == (Int64(Int32.min) if tag == 0 else Int64.min):
            return (UInt64(0), True)
        if op == NEG or value < 0:
            return (UInt64(0) - bits, False)
    elif op == SIGN:
        return (
            bitcast[DType.uint64](
                Int64(-1 if value < 0 else 1 if value > 0 else 0)
            ),
            False,
        )
    return (bits, False)


@always_inline
def float32_clip_bits(a: UInt32, b: UInt32, op: Int) -> UInt32:
    var am = a & 0x7FFF_FFFF
    var bm = b & 0x7FFF_FFFF
    if am > 0x7F80_0000 or bm > 0x7F80_0000 or (am == 0 and bm == 0):
        return a
    var ak = ~a if a >> 31 else a ^ 0x8000_0000
    var bk = ~b if b >> 31 else b ^ 0x8000_0000
    return b if (ak < bk if op == CLIP_LOW else ak > bk) else a


@always_inline
def integer_divmod_bits(
    a: Int64, b: Int64, tag: UInt32, op: Int
) -> Tuple[UInt64, Bool, Bool]:
    """Floor quotient/remainder: result bits, validity, checked fault."""
    if b == 0:
        return (UInt64(0), False, False)
    if a == Int64.min and b == -1:
        return (UInt64(0), True, op == FLOORDIV)
    var x = UInt64(0) - UInt64(a) if a < 0 else UInt64(a)
    var y = UInt64(0) - UInt64(b) if b < 0 else UInt64(b)
    var quotient: UInt64
    var remainder: UInt64
    if (y & (y - 1)) == 0:
        quotient = x >> count_trailing_zeros(y)
        remainder = x & (y - 1)
    elif tag == 0:
        # Int32 magnitudes fit UInt32, including abs(Int32.min).
        var narrow = UInt32(x) // UInt32(y)
        quotient = UInt64(narrow)
        remainder = UInt64(UInt32(x) - narrow * UInt32(y))
    else:
        quotient = x // y
        remainder = x - quotient * y
    var opposite = (a < 0) != (b < 0)
    var result: UInt64
    if op == FLOORDIV:
        result = (
            UInt64(0)
            - quotient
            - UInt64(remainder != 0) if opposite else quotient
        )
    else:
        result = y - remainder if opposite and remainder != 0 else remainder
        if b < 0:
            result = UInt64(0) - result
    var value = bitcast[DType.int64](result)
    var fault = tag == 0 and (
        value < Int64(Int32.min) or value > Int64(Int32.max)
    )
    return (result, True, fault)


@always_inline
def float32_divide_bits(a: UInt32, b: UInt32) -> Tuple[UInt32, Bool]:
    """Round a finite binary32 ratio once, ties-to-even, using integer words.

    The flag requests CPU adjudication for non-finite operands or a zero
    divisor, preserving the CPU's IEEE payload/error behavior. Subnormal
    operands and results are handled directly, without flushing or Float64.
    """
    var sign = (a ^ b) & 0x8000_0000
    var am = a & 0x7FFF_FFFF
    var bm = b & 0x7FFF_FFFF
    if am >= 0x7F80_0000 or bm >= 0x7F80_0000 or bm == 0:
        return (UInt32(0), True)
    if am == 0:
        return (sign, False)
    var ae = Int(am >> 23)
    var be = Int(bm >> 23)
    var av = am & 0x7FFFFF
    var bv = bm & 0x7FFFFF
    if ae:
        av |= 0x800000
    else:
        ae = 1
        while av < 0x800000:
            av <<= 1
            ae -= 1
    if be:
        bv |= 0x800000
    else:
        be = 1
        while bv < 0x800000:
            bv <<= 1
            be -= 1
    var exponent = ae - be + 127
    if av < bv:
        av <<= 1
        exponent -= 1
    if exponent >= 255:
        return (sign | 0x7F80_0000, False)
    if exponent < -23:
        return (sign, False)
    var shift = 23 if exponent > 0 else exponent + 22
    var numerator = UInt64(av) << UInt64(max(shift, 0))
    var denominator = UInt64(bv) << UInt64(max(-shift, 0))
    # All estimate operands/results are normal binary32 values. Correct the
    # estimate using exact integer products before deciding the final rounding;
    # the hardware division's approximation cannot change the result bits.
    var scale = bitcast[DType.float32](UInt32(127 + shift) << 23)
    var estimate = (Float32(av) / Float32(bv)) * scale
    var quotient = UInt64(UInt32(estimate))
    var product = quotient * denominator
    while product > numerator:
        quotient -= 1
        product -= denominator
    var remainder = numerator - product
    while remainder >= denominator:
        quotient += 1
        remainder -= denominator
    if remainder * 2 > denominator or (
        remainder * 2 == denominator and Bool(quotient & 1)
    ):
        quotient += 1
    if exponent <= 0:
        return (sign | UInt32(quotient), False)
    if quotient == UInt64(1) << 24:
        quotient >>= 1
        exponent += 1
    if exponent >= 255:
        return (sign | 0x7F80_0000, False)
    return (
        sign | (UInt32(exponent) << 23) | (UInt32(quotient) & 0x7FFFFF),
        False,
    )


@always_inline
def native_numeric_binary(
    a: UInt64, b: UInt64, tag: UInt32, op: Int
) -> Tuple[UInt64, Bool, UInt32]:
    """Advanced binary value bits, validity, and existing data-fault flags."""
    if tag != 2:
        var left = bitcast[DType.int64](a)
        var right = bitcast[DType.int64](b)
        if op == CLIP_LOW or op == CLIP_HIGH:
            return (
                b if (left < right if op == CLIP_LOW else left > right) else a,
                True,
                UInt32(0),
            )
        var divided = integer_divmod_bits(left, right, tag, op)
        return (divided[0], divided[1], UInt32(divided[2]))
    var left = UInt32(a)
    var right = UInt32(b)
    if op == CLIP_LOW or op == CLIP_HIGH:
        return (UInt64(float32_clip_bits(left, right, op)), True, UInt32(0))
    var divided = float32_divide_bits(left, right)
    if divided[1]:
        return (UInt64(0), True, UInt32(2))
    if op == DIV:
        return (UInt64(divided[0]), True, UInt32(0))
    if op == FLOORDIV:
        return (UInt64(float32_unary_bits(divided[0], FLOOR)), True, UInt32(0))
    # Zero modulo a finite nonzero divisor is positive zero on CPU. No
    # arithmetic or gradual-underflow handling is needed, even for tiny divisors.
    if left & 0x7FFF_FFFF == 0:
        return (UInt64(0), True, UInt32(0))
    # The CPU SIMD remainder truncates the rounded quotient, uses a fused
    # multiply-subtract, then adds the divisor for opposite-sign operands.
    # It is not an exact mathematical remainder. Reproduce that recurrence.
    # Small exponent windows can require gradual underflow in FMA/add; keep
    # those cases on CPU rather than letting Metal flush their residual.
    var le = (left >> 23) & 255
    var re = (right >> 23) & 255
    if le <= 24 or re <= 24 or divided[0] & 0x7FFF_FFFF >= 0x7F80_0000:
        return (UInt64(0), True, UInt32(2))
    var quotient = float32_unary_bits(divided[0], TRUNCATE)
    var residual = bitcast[DType.float32](quotient ^ 0x8000_0000).fma(
        bitcast[DType.float32](right), bitcast[DType.float32](left)
    )
    if (left >> 31) != (right >> 31) and residual != 0:
        residual = residual + bitcast[DType.float32](right)
    var result = bitcast[DType.uint32](residual)
    return (UInt64(0 if result & 0x7FFF_FFFF == 0 else result), True, UInt32(0))


@always_inline
def float32_math_bits(
    raw: UInt32, op: Int, parameter: UInt32 = 0
) -> Tuple[UInt32, Bool]:
    """Use IEEE identities at the boundaries and request CPU evaluation for
    subnormals or exponential values near underflow and overflow."""
    var magnitude = raw & 0x7FFF_FFFF
    var sign = raw >> 31
    if magnitude > 0x7F80_0000:
        return (raw, False)
    if op == CBRT:
        if magnitude == 0 or magnitude == 0x7F80_0000:
            return (raw, False)
        if magnitude < 0x0080_0000:
            return (UInt32(0), True)
        # Write the unbiased exponent as 3*k+r without signed division.
        # E-127 = (E-1)-126, hence k+127 = (E-1)//3 + 85.
        # Newton iteration on [1, 8) avoids extreme intermediate values.
        var e = (magnitude >> 23) - 1
        var scale = bitcast[DType.float32](((e // 3) + 85) << 23)
        var a = bitcast[DType.float32](
            ((127 + e % 3) << 23) | (magnitude & 0x007F_FFFF)
        )
        var root = 1 + (a - 1) / 7
        comptime for _ in range(4):
            root = (2 * root + a / (root * root)) / 3
        return (
            bitcast[DType.uint32](root * scale) | (raw & 0x8000_0000),
            False,
        )
    if op == COT:
        if magnitude == 0:
            return ((raw & 0x8000_0000) | 0x7F80_0000, False)
        if magnitude == 0x7F80_0000:
            return (UInt32(0x7FC0_0000), False)
        var angle = bitcast[DType.float32](raw)
        # Guard both the tangent pole and division by a tiny tangent.
        if (
            magnitude < 0x0080_0000
            or abs(angle) > 8
            or abs(sin(angle)) < Float32(0.25)
            or abs(cos(angle)) < Float32(0.25)
        ):
            return (UInt32(0), True)
        return (bitcast[DType.uint32](Float32(1) / tan(angle)), False)
    if op == DEGREES or op == RADIANS:
        if magnitude == 0 or magnitude == 0x7F80_0000:
            return (raw, False)
        if magnitude < 0x0080_0000 or (
            op == RADIANS and magnitude < 0x0380_0000
        ):
            return (UInt32(0), True)
        var x = bitcast[DType.float32](raw)
        var scale = Float32(57.29577951308232) if op == DEGREES else Float32(
            0.017453292519943295
        )
        return (bitcast[DType.uint32](x * scale), False)
    if op == LOG_BASE:
        var denominator = bitcast[DType.float32](parameter)
        if parameter == 0:
            # The CPU casts the base to Float32 before taking its log.
            # Classify log(x) / +0 without relying on Metal division or
            # a rounded device log near one. Both signed zeros give -inf.
            if (sign != 0 and magnitude != 0) or magnitude == 0x3F80_0000:
                return (UInt32(0x7FC0_0000), False)
            if magnitude < 0x3F80_0000:
                return (UInt32(0xFF80_0000), False)
            return (UInt32(0x7F80_0000), False)
        if magnitude == 0:
            return (
                UInt32(0x7F80_0000 if denominator < 0 else 0xFF80_0000),
                False,
            )
        if sign != 0:
            return (UInt32(0x7FC0_0000), False)
        if magnitude == 0x7F80_0000:
            return (UInt32(0xFF80_0000) if denominator < 0 else raw, False)
        if magnitude < 0x0080_0000:
            return (UInt32(0), True)
        var x = bitcast[DType.float32](raw)
        if parameter == 0x3F31_7218 and (magnitude & 0x007F_FFFF) == 0:
            # Match CPU log2f exactly for normal powers of two.
            var exponent = Int32(magnitude >> 23) - 127
            return (bitcast[DType.uint32](Float32(exponent)), False)
        return (bitcast[DType.uint32](log(x) / denominator), False)
    if op == ARCSIN or op == ARCCOS or op == ARCTAN:
        comptime HALF_PI = UInt32(0x3FC9_0FDB)
        if op == ARCTAN:
            # Beyond 2^26 the distance to pi/2 is below the rounding
            # boundary for Float32. This also handles both infinities.
            if magnitude >= 0x4C80_0000:
                return (HALF_PI | (raw & 0x8000_0000), False)
        elif magnitude > 0x3F80_0000:
            return (UInt32(0x7FC0_0000), False)
        if magnitude == 0:
            return (HALF_PI if op == ARCCOS else raw, False)
        if magnitude < 0x0080_0000:
            return (UInt32(0), True)
        var x = bitcast[DType.float32](raw)
        if op == ARCTAN:
            return (bitcast[DType.uint32](atan(x)), False)
        if op == ARCCOS:
            return (bitcast[DType.uint32](acos(x)), False)
        return (bitcast[DType.uint32](asin(x)), False)
    if op == ARCSINH or op == ARCCOSH or op == ARCTANH:
        if op == ARCCOSH:
            if sign != 0 or magnitude < 0x3F80_0000:
                return (UInt32(0x7FC0_0000), False)
            if magnitude == 0x3F80_0000:
                return (UInt32(0), False)
        elif op == ARCTANH:
            if magnitude > 0x3F80_0000:
                return (UInt32(0x7FC0_0000), False)
            if magnitude == 0x3F80_0000:
                return (UInt32(0x7F80_0000) | (raw & 0x8000_0000), False)
            if magnitude == 0:
                return (raw, False)
        elif magnitude == 0:
            return (raw, False)
        if magnitude == 0x7F80_0000:
            # Negative acosh and out-of-domain atanh returned above.
            return (raw, False)
        if magnitude < 0x0080_0000:
            return (UInt32(0), True)
        var x = bitcast[DType.float32](raw)
        if op == ARCSINH:
            return (bitcast[DType.uint32](asinh(x)), False)
        if op == ARCCOSH:
            return (bitcast[DType.uint32](acosh(x)), False)
        return (bitcast[DType.uint32](atanh(x)), False)
    if op == SINH or op == COSH:
        if magnitude == 0:
            return (UInt32(0x3F80_0000) if op == COSH else raw, False)
        if magnitude == 0x7F80_0000:
            return (
                UInt32(0x7F80_0000) if op == COSH else raw,
                False,
            )
        if magnitude < 0x0080_0000:
            return (UInt32(0), True)
        return (
            bitcast[DType.uint32](
                sinh(bitcast[DType.float32](raw)) if op
                == SINH else cosh(bitcast[DType.float32](raw))
            ),
            False,
        )
    if op == SIN or op == COS or op == TAN or op == TANH or op == LOG1P:
        if magnitude == 0:
            return (UInt32(0x3F80_0000) if op == COS else raw, False)
        if magnitude < 0x0080_0000:
            return (UInt32(0), True)
        var x = bitcast[DType.float32](raw)
        if op == SIN or op == COS or op == TAN:
            if magnitude == 0x7F80_0000:
                return (UInt32(0x7FC0_0000), False)
            # Keep periodic features within the checked reduction range.
            if abs(x) > 8:
                return (UInt32(0), True)
            if op == TAN:
                # Avoid magnifying argument-reduction error close to poles.
                if abs(cos(x)) < Float32(0.25):
                    return (UInt32(0), True)
                return (bitcast[DType.uint32](tan(x)), False)
            return (
                bitcast[DType.uint32](sin(x) if op == SIN else cos(x)),
                False,
            )
        if op == TANH:
            if magnitude == 0x7F80_0000:
                return (UInt32(0x3F80_0000) | (raw & 0x8000_0000), False)
            return (bitcast[DType.uint32](tanh(x)), False)
        if x == -1:
            return (UInt32(0xFF80_0000), False)
        if x < -1:
            return (UInt32(0x7FC0_0000), False)
        if magnitude == 0x7F80_0000:
            return (raw, False)
        return (bitcast[DType.uint32](log1p(x)), False)
    if op == SQRT:
        if magnitude == 0:
            return (raw, False)
        if sign != 0:
            return (UInt32(0x7FC0_0000), False)
        if magnitude == 0x7F80_0000:
            return (raw, False)
        if magnitude < 0x0080_0000:
            return (UInt32(0), True)
        return (
            bitcast[DType.uint32](sqrt(bitcast[DType.float32](raw))),
            False,
        )
    if op == EXP:
        if magnitude == 0:
            return (UInt32(0x3F80_0000), False)
        if magnitude == 0x7F80_0000:
            return (UInt32(0) if sign != 0 else raw, False)
        if magnitude < 0x0080_0000 or magnitude > 0x42A0_0000:
            return (UInt32(0), True)
        return (
            bitcast[DType.uint32](exp(bitcast[DType.float32](raw))),
            False,
        )
    if magnitude == 0:
        return (UInt32(0xFF80_0000), False)
    if magnitude == 0x7F80_0000:
        return (
            UInt32(0x7FC0_0000) if sign != 0 else raw,
            False,
        )
    if sign != 0:
        return (UInt32(0x7FC0_0000), False)
    if magnitude < 0x0080_0000:
        return (UInt32(0), True)
    return (
        bitcast[DType.uint32](log(bitcast[DType.float32](raw))),
        False,
    )
