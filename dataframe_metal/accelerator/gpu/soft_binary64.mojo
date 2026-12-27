"""Round-to-nearest binary64 arithmetic for Metal devices without Float64."""

from std.bit import count_leading_zeros


comptime _SIGN = UInt64(1) << 63
comptime _HIDDEN = UInt64(1) << 52
comptime _FRACTION = _HIDDEN - 1
comptime _INFINITY = UInt64(0x7FF0000000000000)
comptime _QUIET = UInt64(1) << 51


@always_inline
def widen_binary32(bits: UInt32) -> UInt64:
    """Promote IEEE binary32 to binary64, including subnormals and signed zero."""
    var sign = UInt64(bits >> 31) << 63
    var exponent = Int((bits >> 23) & 255)
    var fraction = UInt64(bits & 0x7FFFFF)
    if exponent == 255:
        if fraction:
            return sign | _INFINITY | _QUIET | (fraction << 29)
        return sign | _INFINITY
    if exponent:
        return sign | (UInt64(exponent + 896) << 52) | (fraction << 29)
    if fraction == 0:
        return sign
    var top = 63 - Int(count_leading_zeros(fraction))
    return (
        sign
        | (UInt64(top + 874) << 52)
        | ((fraction << UInt64(52 - top)) & _FRACTION)
    )


@always_inline
def _shift_right_sticky(value: UInt64, shift: Int) -> UInt64:
    """Shift right and fold any discarded nonzero bits into bit zero."""
    if shift == 0:
        return value
    if shift >= 64:
        return UInt64(value != 0)
    return (value >> UInt64(shift)) | UInt64((value << UInt64(64 - shift)) != 0)


@always_inline
def add_binary64(a: UInt64, b: UInt64) -> UInt64:
    """Add two binary64 bit patterns with one round to nearest, ties to even."""
    var a_mag = a & ~_SIGN
    var b_mag = b & ~_SIGN
    if a_mag > _INFINITY:
        return a | _QUIET
    if b_mag > _INFINITY:
        return b | _QUIET
    if a_mag == _INFINITY and b_mag == _INFINITY and a != b:
        return _INFINITY | _QUIET
    # The larger magnitude determines the sign unless the operands cancel.
    var large = a if a_mag >= b_mag else b
    var small = b if a_mag >= b_mag else a
    var sign = large & _SIGN
    if (large & ~_SIGN) == _INFINITY:
        return large
    if (small & ~_SIGN) == 0:
        if (large & ~_SIGN) == 0:
            return a & b & _SIGN
        return large
    var large_exp = Int((large >> 52) & 2047)
    var small_exp = Int((small >> 52) & 2047)
    var left = large & _FRACTION
    var right = small & _FRACTION
    if large_exp:
        left |= _HIDDEN
    if small_exp:
        right |= _HIDDEN
    # Subnormal and minimum-normal values share the same effective exponent.
    var exponent = max(1, large_exp)
    left <<= 3
    right = _shift_right_sticky(right << 3, exponent - max(1, small_exp))
    var result: UInt64
    if (small & _SIGN) == sign:
        result = left + right
        if result & (_HIDDEN << 4):
            result = _shift_right_sticky(result, 1)
            exponent += 1
    else:
        result = left - right
        if result == 0:
            return 0
        var shift = min(exponent - 1, Int(count_leading_zeros(result)) - 8)
        result <<= UInt64(shift)
        exponent -= shift
    var significand = result >> 3
    var discarded = result & 7
    if discarded > 4 or (discarded == 4 and Bool(significand & 1)):
        significand += 1
        if significand == (_HIDDEN << 1):
            significand >>= 1
            exponent += 1
    if exponent >= 2047:
        return sign | _INFINITY
    if significand < _HIDDEN:
        return sign | significand
    return sign | (UInt64(exponent) << 52) | (significand & _FRACTION)


@always_inline
def _normalize(magnitude: UInt64) -> Tuple[UInt64, Int]:
    # Nonzero finite input. Return a 53-bit significand and the biased
    # exponent it would have if subnormals also had an implicit bit.
    var exponent = Int(magnitude >> 52)
    if exponent:
        return ((magnitude & _FRACTION) | _HIDDEN, exponent)
    var shift = Int(count_leading_zeros(magnitude)) - 11
    return (magnitude << UInt64(shift), 1 - shift)


@always_inline
def _rounded_product(
    sign: UInt64, var extended: UInt64, var exponent: Int
) -> UInt64:
    # Keep guard, round and sticky until after the gradual-underflow
    # shift. A carry out of a subnormal can produce the smallest normal.
    if exponent < 1:
        extended = _shift_right_sticky(extended, 1 - exponent)
        exponent = 1
    var result = extended >> 3
    var tail = extended & 7
    if tail > 4 or (tail == 4 and Bool(result & 1)):
        result += 1
    if result == _HIDDEN << 1:
        result >>= 1
        exponent += 1
    if exponent >= 2047:
        return sign | _INFINITY
    if result < _HIDDEN:
        return sign | result
    return sign | (UInt64(exponent) << 52) | (result & _FRACTION)


@always_inline
def multiply_binary64(a: UInt64, b: UInt64) -> UInt64:
    var sign = (a ^ b) & _SIGN
    var x = a & ~_SIGN
    var y = b & ~_SIGN
    if x > _INFINITY:
        return a | _QUIET
    if y > _INFINITY:
        return b | _QUIET
    if x == _INFINITY or y == _INFINITY:
        return (_INFINITY | _QUIET) if x == 0 or y == 0 else (sign | _INFINITY)
    if x == 0 or y == 0:
        return sign
    var left = _normalize(x)
    var right = _normalize(y)
    # 53 x 53 -> 106 bits. The sum of the two cross-products and the
    # carry from the low product fits comfortably in 55 bits.
    var a0 = left[0] & 0xFFFFFFFF
    var a1 = left[0] >> 32
    var b0 = right[0] & 0xFFFFFFFF
    var b1 = right[0] >> 32
    var base = a0 * b0
    var mid = a0 * b1 + a1 * b0 + (base >> 32)
    var lo = (base & 0xFFFFFFFF) | (mid << 32)
    var hi = a1 * b1 + (mid >> 32)
    # Product bit 104 or 105 becomes the leading bit at position 55.
    var raised = Int(hi >> 41)
    var shift = UInt64(49 + raised)
    var extended = (hi << (64 - shift)) | _shift_right_sticky(lo, Int(shift))
    return _rounded_product(sign, extended, left[1] + right[1] - 1023 + raised)


@always_inline
def divide_binary64(a: UInt64, b: UInt64) -> UInt64:
    var sign = (a ^ b) & _SIGN
    var x = a & ~_SIGN
    var y = b & ~_SIGN
    if x > _INFINITY:
        return a | _QUIET
    if y > _INFINITY:
        return b | _QUIET
    if (x == 0 and y == 0) or (x == _INFINITY and y == _INFINITY):
        return _INFINITY | _QUIET
    if x == _INFINITY or y == 0:
        return sign | _INFINITY
    if x == 0 or y == _INFINITY:
        return sign
    var left = _normalize(x)
    var right = _normalize(y)
    var exponent = left[1] - right[1] + 1023
    var rem = left[0]
    var divisor = right[0]
    if rem < divisor:
        rem <<= 1
        exponent -= 1
    # The leading bit is now one. Keep the next 54 bits, then use the
    # entire remaining fraction for the sticky bit. rem stays below 2^54.
    rem -= divisor
    var q = UInt64(1)
    for _ in range(54):
        rem <<= 1
        var bit = rem >= divisor
        if bit:
            rem -= divisor
        q = (q << 1) | UInt64(bit)
    return _rounded_product(sign, (q << 1) | UInt64(rem != 0), exponent)


@always_inline
def sqrt_binary64(raw: UInt64) -> UInt64:
    var mag = raw & ~_SIGN
    if mag == 0 or raw == _INFINITY:
        return raw
    if mag > _INFINITY:
        return raw | _QUIET
    if raw & _SIGN:
        return _INFINITY | _QUIET

    # Make the exponent even. With this scaling the correctly rounded
    # significand is the nearest integer to sqrt(mantissa * 2**52).
    var parts = _normalize(mag)
    var exponent = parts[1] - 1023
    var odd = exponent & 1
    var pairs = parts[0] << UInt64(10 + odd)
    var root = UInt64(0)
    var rem = UInt64(0)
    # Consume the 106-bit radicand two bits at a time. After the top
    # 54 bits the shift register supplies the 52 implicit zero bits.
    # Advancing from 2r to 2r+1 increases the square by 4r+1.
    for _ in range(53):
        rem = (rem << 2) | (pairs >> 62)
        pairs <<= 2
        var delta = (root << 2) | 1
        var bit = rem >= delta
        if bit:
            rem -= delta
        root = (root << 1) | UInt64(bit)
    # The midpoint squared is r**2 + r + 1/4. An integer radicand
    # cannot tie. Every nonzero finite root is a normal number.
    root += UInt64(rem > root)
    var biased = (exponent - odd) // 2 + 1023
    return (UInt64(biased - 1) << 52) + root
