"""Fixed-point decimal128 parsing, formatting, and arithmetic helpers."""
from std.math import isinf, isnan, trunc
from dataframe.checked import wide_add
from .dtype import DataType


def common_decimal(left: DataType, right: DataType) raises -> DataType:
    """The common type for either of two decimal inputs, such as the
    branches of a conditional or the operands of `fill_null`: preserve an
    identical type, otherwise use the larger scale and larger integer
    part, capped at 38 digits so either value fits without rounding."""
    if left == right:
        return left
    var scale = max(left.scale(), right.scale())
    var integral = max(
        left.precision() - left.scale(), right.precision() - right.scale()
    )
    var precision = min(38, integral + scale)
    return DataType.decimal(precision, scale, decimal_width_for(precision))


def decimal_width_for(precision: Int) -> Int:
    """Storage width for a decimal with `precision` digits: 32 bits up to
    9 digits, 64 bits up to 18, and 128 bits above that."""
    if precision <= 9:
        return 32
    if precision <= 18:
        return 64
    return 128


def decimal_add_type(left: DataType, right: DataType) raises -> DataType:
    """Result type for a decimal sum or difference: the larger scale,
    with room for the larger integer part plus a carry digit, capped at 38
    digits. A carry past 18 digits widens the result to 128 bits, so a sum
    of two 18-digit values never overflows."""
    var scale = max(left.scale(), right.scale())
    var integral = max(
        left.precision() - left.scale(), right.precision() - right.scale()
    )
    var precision = min(38, integral + scale + 1)
    return DataType.decimal(precision, scale, decimal_width_for(precision))


def decimal_mod_type(left: DataType, right: DataType) raises -> DataType:
    """Result type for a decimal remainder: the larger scale, with room for
    the larger integer part and at least the wider input's digits. The
    remainder is smaller in magnitude than the divisor, so it needs no
    carry digit. Past 38 digits the operands at their common scale may not
    fit a decimal at all, and the result is Float64."""
    var scale = max(left.scale(), right.scale())
    var integral = max(
        left.precision() - left.scale(), right.precision() - right.scale()
    )
    var precision = max(
        integral + scale, max(left.precision(), right.precision())
    )
    if precision > 38:
        return DataType.FLOAT64
    return DataType.decimal(precision, scale, decimal_width_for(precision))


def decimal_mul_type(left: DataType, right: DataType) raises -> DataType:
    """Result type for a decimal product: add input scales and precisions
    exactly, with precision capped at 38 (18 when both inputs fit 64 bits
    and the scale is below 18)."""
    var scale = left.scale() + right.scale()
    if scale > 38:
        raise Error(
            "decimal product needs scale "
            + String(scale)
            + ", past the maximum of 38; cast an operand first"
        )
    var precision = min(38, max(left.precision() + right.precision(), scale))
    # As for sums: 64-bit inputs keep a 64-bit product, checked for
    # overflow, when its scale leaves room for an integer digit.
    if (
        precision > 18
        and max(left.precision(), right.precision()) <= 18
        and scale < 18
    ):
        precision = 18
    return DataType.decimal(precision, scale, decimal_width_for(precision))


@always_inline
def pow10(scale: Int) -> Int128:
    """10**scale (1 for scale <= 0). Built from 10**18 steps and a short
    64-bit loop: at most two 128-bit multiplies, where a loop of 38 of them
    for `check_precision`'s 10**38 was most of a decimal sum (#385)."""
    var value = Int128(1)
    var left = scale
    while left >= 18:
        value *= Int128(1_000_000_000_000_000_000)
        left -= 18
    var small = Int64(1)
    for _ in range(left):
        small *= 10
    return value * Int128(small)


def precision_limit(precision: Int) -> Int128:
    return pow10(precision)


def check_precision(value: Int128, dtype: DataType) raises -> Int128:
    return check_limit(value, precision_limit(dtype.precision()), dtype)


@always_inline
def check_limit(value: Int128, limit: Int128, dtype: DataType) raises -> Int128:
    """`check_precision` with `limit` (`precision_limit` of `dtype`) read
    once per column by the caller, not computed again for every row."""
    if value <= -limit or value >= limit:
        raise Error(
            "value exceeds decimal precision " + String(dtype.precision())
        )
    return value


@always_inline
def add_total(
    total: Int128, value: Int128, limit: Int128, dtype: DataType
) raises -> Int128:
    """`total + value` for a 128-bit state of `dtype`: for a decimal an
    error when the sum leaves the precision whose bound `limit` is, for
    Int128 or UInt128 (held by its bits) an error when it leaves 128 bits.
    Decimal totals and values stay
    below 10^38, so a sum that wraps past 2^127 lands beyond the bound too
    and needs no overflow test of its own."""
    if dtype.is_decimal():
        return check_limit(total + value, limit, dtype)
    if dtype == DataType.UINT128:
        var unsigned = wide_add(
            total.cast[DType.uint128](), value.cast[DType.uint128]()
        )
        if unsigned[1]:
            raise Error("uint128 sum overflow")
        return unsigned[0].cast[DType.int128]()
    var sum = wide_add(total, value)
    if sum[1]:
        raise Error("int128 sum overflow")
    return sum[0]


def parse_decimal(text: StringSpan, dtype: DataType) raises -> Int128:
    """The unscaled decimal for decimal text at dtype.scale().

    The text is an optional sign, digits, an optional point with more digits,
    and an optional exponent ("1.5e-3"), which shifts the point first. Digits past the scale round half to even, as every other cast
    that drops decimal digits does (#342), so "1.250" at scale 2 is 1.25
    and "0.125" is 0.12. The digits past the scale only decide the rounding:
    the first one is compared with 5 and the rest only matter when they are
    not all zero (a tie is exactly 5 followed by zeros), so any number of
    them can follow without growing the value. A value outside the
    precision, before or after rounding, raises.
    """
    var bytes = text.as_bytes()
    if len(bytes) == 0:
        raise Error("empty decimal value")
    var scale = dtype.scale()
    # An integer part with more significant digits than precision - scale is
    # at least 10^precision once scaled. Rejecting it while reading keeps the
    # running value below 10^precision <= 10^38, inside Int128.
    var integral_room = dtype.precision() - scale
    var i = 0
    var negative = False
    if bytes[0] == 45 or bytes[0] == 43:
        negative = bytes[0] == 45
        i = 1
    var value = Int128(0)
    var digits = 0
    var integral = 0
    var fraction = -1
    # The first digit past the scale, and whether any later one is nonzero.
    var first_dropped = -1
    var later_nonzero = False
    while i < len(bytes):
        var byte = bytes[i]
        if byte == 46 and fraction < 0:
            fraction = 0
            i += 1
            continue
        if byte == 101 or byte == 69:
            return _parse_exponent_decimal(text, dtype)
        if byte < 48 or byte > 57:
            raise Error("invalid decimal value '" + String(text) + "'")
        var digit = Int(byte - 48)
        digits += 1
        i += 1
        if fraction < 0:
            if value != 0 or digit != 0:
                integral += 1
                if integral > integral_room:
                    # Too long as written, but a negative exponent may follow.
                    return _parse_exponent_decimal(text, dtype)
        elif fraction < scale:
            fraction += 1
        else:
            if first_dropped < 0:
                first_dropped = digit
            elif digit != 0:
                later_nonzero = True
            continue
        value = value * 10 + Int128(digit)
    if digits == 0:
        raise Error("invalid decimal value '" + String(text) + "'")
    value *= pow10(scale - max(fraction, 0))
    return _round_parsed(value, negative, first_dropped, later_nonzero, dtype)


@always_inline
def _round_parsed(
    magnitude: Int128,
    negative: Bool,
    first_dropped: Int,
    later_nonzero: Bool,
    dtype: DataType,
) raises -> Int128:
    """Round parsed digits half to even by the digits past the scale: the
    first of them, and whether any later one is nonzero."""
    var value = magnitude
    if first_dropped > 5 or (
        first_dropped == 5 and (later_nonzero or value % 2 == 1)
    ):
        value += 1
    if negative:
        value = -value
    return check_precision(value, dtype)


@no_inline
def _parse_exponent_decimal(text: StringSpan, dtype: DataType) raises -> Int128:
    """`parse_decimal` for text that may have an exponent. The exponent comes
    last but decides which digits are kept, so it is read first."""
    var bytes = text.as_bytes()
    var start = 1 if bytes[0] == 45 or bytes[0] == 43 else 0
    var point = -1
    var end = start
    while end < len(bytes) and bytes[end] != 101 and bytes[end] != 69:
        if bytes[end] == 46 and point < 0:
            point = end
        end += 1
    if point < 0:
        point = end
    var exponent = 0
    if end < len(bytes):
        var i = end + 1
        var shrinks = i < len(bytes) and bytes[i] == 45
        if i < len(bytes) and (bytes[i] == 45 or bytes[i] == 43):
            i += 1
        if i == len(bytes):
            raise Error("invalid decimal value '" + String(text) + "'")
        while i < len(bytes):
            if bytes[i] < 48 or bytes[i] > 57:
                raise Error("invalid decimal value '" + String(text) + "'")
            # Larger exponents already move every digit out of range.
            if exponent < 1_000_000_000_000:
                exponent = exponent * 10 + Int(bytes[i] - 48)
            i += 1
        if shrinks:
            exponent = -exponent
    # The next digit's power of ten in the unscaled value; negative once past
    # the scale.
    var place = point - start - 1 + exponent + dtype.scale()
    var value = Int128(0)
    var digits = 0
    var first_dropped = 0
    var later_nonzero = False
    for i in range(start, end):
        if i == point:
            continue
        if bytes[i] < 48 or bytes[i] > 57:
            raise Error("invalid decimal value '" + String(text) + "'")
        var digit = Int(bytes[i] - 48)
        digits += 1
        if place >= 0:
            # A leading digit at or above the precision is out of range, so
            # the value stays below 10^precision, inside Int128.
            if value == 0 and digit != 0 and place >= dtype.precision():
                raise Error(
                    "value exceeds decimal precision "
                    + String(dtype.precision())
                )
            value = value * 10 + Int128(digit)
        elif place == -1:
            first_dropped = digit
        elif digit != 0:
            later_nonzero = True
        place -= 1
    if digits == 0:
        raise Error("invalid decimal value '" + String(text) + "'")
    if value != 0:
        value *= pow10(place + 1)
    return _round_parsed(
        value,
        negative=bytes[0] == 45,
        first_dropped=first_dropped,
        later_nonzero=later_nonzero,
        dtype=dtype,
    )


def format_decimal(value: Int128, scale: Int) -> String:
    var negative = value < 0
    var magnitude = -value if negative else value
    var digits = String(magnitude)
    if scale == 0:
        return ("-" if negative else "") + digits
    while digits.byte_length() <= scale:
        digits = "0" + digits.copy()
    var split = digits.byte_length() - scale
    return (
        ("-" if negative else "")
        + String(digits[byte=0:split])
        + "."
        + String(digits[byte = split : digits.byte_length()])
    )


def decimal_mean(total: Int128, count: Int64, scale: Int) -> Float64:
    """The mean of `count` decimals whose unscaled sum is `total`, as the
    nearest Float64 up to the final addition (#341).

    Dividing first by the count and then by 10^scale, in Int128 and keeping
    both remainders, never forms count x 10^scale (which overflows Int128
    at large scales) and rounds only when the parts are converted and added.
    Converting `total` to Float64 first would lose digits above 2^53.
    """
    # Work on the magnitude so the whole and fractional parts share a sign;
    # floor division of a negative total would subtract them and cancel
    # digits. Int128.min has no magnitude, but check_precision keeps sums
    # within 38 digits, far from it.
    var negative = total < 0
    var magnitude = -total if negative else total
    var divisor = Int128(count)
    var per_row = magnitude // divisor
    var left = magnitude - per_row * divisor
    var unit = Int128(1)
    for _ in range(scale):
        unit *= 10
    var whole = per_row // unit
    var digits = per_row - whole * unit
    var mean = Float64(whole) + (
        Float64(digits) + Float64(left) / Float64(count)
    ) / Float64(unit)
    return -mean if negative else mean


def decimal_round_type(input: DataType, decimals: Int) raises -> DataType:
    """The type of a decimal rounded to `decimals` places (0 for floor and
    ceil). The places dropped make room for a carry, as from 99.95 to 100.0;
    rounding left of the decimal point drops none, so it adds a digit."""
    var scale = min(max(decimals, 0), input.scale())
    return DataType.decimal(
        min(input.precision() + Int(decimals < 0), 38),
        scale,
        input.decimal_width() if decimals >= 0 else 128,
    )


def round_half_even(
    magnitude: Int128, remainder: Int128, divisor: Int128
) -> Int128:
    """Round `magnitude` half to even using the nonnegative `remainder`
    from division by `divisor` (#342). Decimal products, quotients, and
    scale-reducing casts use this rule."""
    var rest = (
        divisor - remainder
    )  # compared without doubling, which could overflow
    if remainder > rest or (remainder == rest and magnitude % 2 == 1):
        return magnitude + 1
    return magnitude


def divide_half_even(numerator: Int128, divisor: Int128) -> Int128:
    """The quotient numerator / divisor rounded half to even; divisor must be positive.
    Works on the magnitude, so a negative tie rounds like a positive one
    (-0.625 to -0.62, as 0.625 to 0.62)."""
    var negative = numerator < 0
    var magnitude = -numerator if negative else numerator
    # Both fit 64 bits: one hardware division, not a 128-bit library call.
    if magnitude <= Int128(Int64.max) and divisor <= Int128(Int64.max):
        var m = Int64(magnitude)
        var d = Int64(divisor)
        var q = m // d
        var r = m - q * d
        var rest = d - r
        if r > rest or (r == rest and q % 2 == 1):
            q += 1
        return Int128(-q) if negative else Int128(q)
    var quotient = magnitude // divisor
    var rounded = round_half_even(
        quotient, magnitude - quotient * divisor, divisor
    )
    return -rounded if negative else rounded


def float_to_decimal(value: Float64, dtype: DataType) raises -> Int128:
    """The unscaled decimal for a float at dtype.scale().

    A float is a binary fraction, so most decimal fractions (0.1, 2/7) have
    no exact value at any scale and must round. The value is multiplied by
    the nearest double to 10**scale in Float64, so that product is the only
    rounding before the last step, and the product is then rounded to an
    integer half to even, as scale-reducing decimal casts round (#342).
    Past the float's precision the digits are the product's exact binary
    value: 0.1 at scale 38 is 0.10000000000000000719354278919532445696.
    NaN and infinities have no decimal value and raise; so does a result
    outside the precision, as for every other decimal cast.
    """
    if isnan(value) or isinf(value):
        raise Error("non-finite value has no decimal value")
    var scaled = value * Float64(pow10(dtype.scale()))
    var whole = trunc(scaled)
    # Both differences are exact in Float64: `scaled - whole` is the
    # fraction, and halving an integer-valued double is exact.
    var fraction = abs(scaled - whole)
    var step = Float64(1) if scaled >= 0 else Float64(-1)
    if fraction > 0.5:
        whole += step
    elif fraction == 0.5 and whole != 2 * trunc(whole / 2):
        whole += step
    # 2**127 bounds Int128; anything that large is past precision 38 anyway.
    if abs(whole) >= 1.7014118346046923e38:
        raise Error(
            "value exceeds decimal precision " + String(dtype.precision())
        )
    return check_precision(whole.cast[DType.int128](), dtype)
