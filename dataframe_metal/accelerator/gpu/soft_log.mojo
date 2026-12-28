"""Range-reduced logarithms for direct Float64 projections."""
from max.gpu import global_idx
from std.memory import Pointer, bitcast
from .soft_binary64 import (
    add_binary64,
    divide_binary64,
    multiply_binary64,
    widen_binary32,
    _normalize,
)

comptime _SIGN = UInt64(1) << 63
comptime _INF = UInt64(0x7FF0000000000000)
comptime _ONE = UInt64(0x3FF0000000000000)


comptime NATURAL = UInt32(0)
comptime BINARY = UInt32(1)
comptime DECIMAL = UInt32(2)
comptime CHANGE_BASE = UInt32(3)
comptime PLUS_ONE = UInt32(4)


def _coefficient(i: Int) -> UInt64:
    # Rounded binary64 representations of 2/(2*i+1).
    if i == 1:
        return UInt64(0x3FE5555555555555)
    if i == 2:
        return UInt64(0x3FD999999999999A)
    if i == 3:
        return UInt64(0x3FD2492492492492)
    if i == 4:
        return UInt64(0x3FCC71C71C71C71C)
    if i == 5:
        return UInt64(0x3FC745D1745D1746)
    if i == 6:
        return UInt64(0x3FC3B13B13B13B14)
    if i == 7:
        return UInt64(0x3FC1111111111111)
    if i == 8:
        return UInt64(0x3FBE1E1E1E1E1E1E)
    if i == 9:
        return UInt64(0x3FBAF286BCA1AF28)
    return UInt64(0x3FB8618618618618)


def _log(raw: UInt64, kind: UInt32) -> UInt64:
    var mag = raw & ~_SIGN
    if mag > _INF:
        return raw | (UInt64(1) << 51)
    if mag == 0:
        return _SIGN | _INF
    if raw & _SIGN:
        return _INF | (UInt64(1) << 51)
    if raw == _INF:
        return raw
    # x = m * 2**k, with m in [sqrt(1/2), sqrt(2)]. The same
    # normalization handles subnormal inputs without flushing them.
    var parts = _normalize(raw)
    var k = parts[1] - 1023
    var m = _ONE | (parts[0] & UInt64(0x000FFFFFFFFFFFFF))
    if m >= UInt64(0x3FF6A09E667F3BCD):
        m -= UInt64(1) << 52
        k += 1
    # f is exact. Evaluate log(m) = f - s*(f-R), where s=f/(m+1)
    # and R = 2*(s**2/3 + s**4/5 + ...). Since |s| < 0.172, the
    # omitted tail of log(m) is below 2*0.172**23/(23*(1-0.172**2)).
    var f = add_binary64(m, _SIGN | _ONE)
    var s = divide_binary64(f, add_binary64(m, _ONE))
    var z = multiply_binary64(s, s)
    var r = _coefficient(10)
    for j in range(9):
        r = add_binary64(_coefficient(9 - j), multiply_binary64(z, r))
    r = multiply_binary64(z, r)
    var correction = multiply_binary64(s, add_binary64(f, r ^ _SIGN))
    var reduced = add_binary64(f, correction ^ _SIGN)
    # All integer exponents fit exactly in binary32, even for subnormals.
    var power = widen_binary32(bitcast[DType.uint32](Float32(k)))
    if kind == BINARY:
        # m == 1 gives an exact integer for every power of two.
        return add_binary64(
            power, divide_binary64(reduced, UInt64(0x3FE62E42FEFA39EF))
        )
    if kind == DECIMAL:
        # Split log10(2) after 35 significant bits. k*hi is exact, and
        # the small residual joins log(m)/log(10) before the final round.
        var major = multiply_binary64(power, UInt64(0x3FD34413509C0000))
        var minor = multiply_binary64(power, UInt64(0x3DABCFF7988F895A))
        var fraction = divide_binary64(reduced, UInt64(0x40026BB1BBB55516))
        return add_binary64(major, add_binary64(minor, fraction))
    if k == 0:
        return reduced
    # Split ln(2) so the high product is exact for all possible k.
    # |hi| > |f|, so recover the part of f lost in the addition.
    var hi = multiply_binary64(power, UInt64(0x3FE62E42FEFA0000))
    var lo = multiply_binary64(power, UInt64(0x3D7CF79ABC9E3B3A))
    var total = add_binary64(hi, f)
    var rest = add_binary64(add_binary64(hi, total ^ _SIGN), f)
    return add_binary64(
        total, add_binary64(rest, add_binary64(lo, correction ^ _SIGN))
    )


@always_inline
def _apply_sign(value: UInt64, rule: UInt32) -> UInt64:
    # Bit 1 clears the sign before bit 0 toggles it. Both operations
    # are exact even for subnormal values and signed zeros.
    var bits = value & ~_SIGN if rule & 2 else value
    return bits ^ (UInt64(rule & 1) << 63)


def project_log_binary64(
    data: Pointer[UInt64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    kind: UInt32,
    denominator: UInt64,
    input_sign: UInt32,
    output_sign: UInt32,
    output: Pointer[UInt64, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    var x = _apply_sign(data[unsafe_offset=i], input_sign)
    var u = x
    if kind == PLUS_ONE:
        u = add_binary64(_ONE, x)
        if u == _ONE:
            # The lost increment is the result at this precision. Keep
            # subnormals and the sign of zero.
            output[unsafe_offset=i] = _apply_sign(x, output_sign)
            return
    var result = _log(u, kind)
    if kind == CHANGE_BASE:
        result = divide_binary64(result, denominator)
    elif kind == PLUS_ONE and u > 0 and u < _INF:
        # Recover (1+x)-u with the larger operand first (FastTwoSum),
        # then correct log(u) by the relative addition error.
        var big = x if x > _ONE and x < _INF else _ONE
        var small = _ONE if big == x else x
        var error = add_binary64(add_binary64(big, u ^ _SIGN), small)
        result = add_binary64(result, divide_binary64(error, u))
    output[unsafe_offset=i] = _apply_sign(result, output_sign)
