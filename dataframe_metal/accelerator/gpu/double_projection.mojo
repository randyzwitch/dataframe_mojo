"""Float64 projection through integer representations on Apple GPUs."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.expr import (
    ADD,
    SUB,
    MUL,
    DIV,
    NEG,
    ABS,
    SIGN,
    FLOOR,
    CEIL,
    ROUND,
)
from .soft_binary64 import add_binary64, multiply_binary64, divide_binary64

comptime _SIGN_BIT = UInt64(1) << 63
comptime _ONE = UInt64(0x3FF0000000000000)
comptime _INF = UInt64(0x7FF0000000000000)


@always_inline
def _unary(raw: UInt64, op: Int) -> UInt64:
    var sign = raw & _SIGN_BIT
    var mag = raw & ~_SIGN_BIT
    if op == NEG:
        return raw ^ _SIGN_BIT
    if op == ABS:
        return mag
    if op == SIGN:
        return raw if mag == 0 or mag > _INF else sign | _ONE
    if mag == 0:
        return UInt64(0) if op == ROUND else raw
    if mag >= UInt64(0x4330000000000000):
        # At 2**52 every finite value is integral. Pass through NaNs
        # and infinities without inspecting their fraction.
        return raw
    if op == ROUND:
        # Match CPU floor(abs(x) + 0.5), including rounding of the
        # addition itself for the representable value just below 0.5.
        mag = add_binary64(mag, UInt64(0x3FE0000000000000))
    var exponent = Int(mag >> 52) - 1023
    var away = (op == FLOOR and sign != 0) or (op == CEIL and sign == 0)
    if exponent < 0:
        return sign | (_ONE if away else UInt64(0))
    var unit = UInt64(1) << UInt64(52 - exponent)
    var fraction = mag & (unit - 1)
    var whole = mag - fraction
    if fraction and away:
        whole += unit
    return sign | whole


def project_binary64(
    a: Pointer[UInt64, UntrackedOrigin[mut=False]],
    b: Pointer[UInt64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    operation: Int32,
    output: Pointer[UInt64, MutUntrackedOrigin],
):
    var at = global_idx.x
    if at >= Int(rows):
        return
    var op = Int(operation)
    var raw = a[unsafe_offset=at]
    if op == MUL:
        output[unsafe_offset=at] = multiply_binary64(raw, b[unsafe_offset=at])
    elif op == DIV:
        output[unsafe_offset=at] = divide_binary64(raw, b[unsafe_offset=at])
    elif op == ADD or op == SUB:
        var right = b[unsafe_offset=at]
        if op == SUB:
            right ^= _SIGN_BIT
        output[unsafe_offset=at] = add_binary64(raw, right)
    else:
        output[unsafe_offset=at] = _unary(raw, op)
