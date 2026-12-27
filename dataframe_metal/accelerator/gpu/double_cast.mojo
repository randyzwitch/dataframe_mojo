"""Conversions to and from binary64 encodings on Metal."""
from std.bit import count_leading_zeros


@always_inline
def _rounded_shift(value: UInt64, shift: Int) -> UInt64:
    # The caller keeps the shift below 64. Round ties to even.
    if not shift:
        return value
    var retained = value >> UInt64(shift)
    var half = UInt64(1) << UInt64(shift - 1)
    var discarded = value & ((half << 1) - 1)
    return retained + UInt64(
        discarded > half or (discarded == half and Bool(retained & 1))
    )


@always_inline
def signed_to_double(value: Int64) -> UInt64:
    if value == 0:
        return 0
    var sign = UInt64(value < 0) << 63
    var mag = UInt64(0) - UInt64(value) if sign else UInt64(value)
    var top = 63 - Int(count_leading_zeros(mag))
    var mantissa = _rounded_shift(mag, max(0, top - 52)) << UInt64(
        max(0, 52 - top)
    )
    # Adding the hidden bit also propagates a carry into the exponent.
    return sign | ((UInt64(top + 1022) << 52) + mantissa)


@always_inline
def double_to_float(raw: UInt64) -> UInt32:
    var sign = UInt32(raw >> 63) << 31
    var exponent = Int((raw >> 52) & 2047) - 1023
    var fraction = raw & UInt64(0x000FFFFFFFFFFFFF)
    if exponent == 1024 and fraction:
        return sign | 0x7FC00000 | UInt32(fraction >> 29)
    if exponent > 127:
        return sign | 0x7F800000
    if exponent < -150:
        return sign
    var shift = 29 + max(0, -126 - exponent)
    var rounded = _rounded_shift(fraction | (UInt64(1) << 52), shift)
    # This also rounds the largest subnormal up to the smallest normal.
    return sign | ((UInt32(max(0, exponent + 126)) << 23) + UInt32(rounded))


@always_inline
def double_to_signed(raw: UInt64, narrow: Bool) -> Tuple[UInt64, Bool]:
    var exponent = Int((raw >> 52) & 2047) - 1023
    if exponent < 0:
        return (UInt64(0), False)
    var top = 31 if narrow else 63
    if exponent > top:
        return (UInt64(0), True)
    var mantissa = (raw & UInt64(0x000FFFFFFFFFFFFF)) | (UInt64(1) << 52)
    var mag = mantissa << UInt64(
        exponent - 52
    ) if exponent >= 52 else mantissa >> UInt64(52 - exponent)
    var negative = Bool(raw >> 63)
    if mag > (UInt64(1) << UInt64(top)) - UInt64(not negative):
        return (UInt64(0), True)
    return (UInt64(0) - mag if negative else mag, False)
