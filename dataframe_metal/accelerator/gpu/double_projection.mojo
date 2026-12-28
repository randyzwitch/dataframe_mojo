"""Float64 projection through integer representations on Apple GPUs."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.expr import (
    IS_NAN,
    IS_NOT_NAN,
    IS_FINITE,
    IS_INFINITE,
    IS_CLOSE,
    COL,
    LIT_FLOAT,
    ADD,
    SUB,
    MUL,
    DIV,
    SQRT,
    NEG,
    ABS,
    SIGN,
    FLOOR,
    CEIL,
    ROUND,
)
from dataframe.kernels.float_ops import compare
from .ordered_value import float64_extreme_code
from .soft_binary64 import sqrt_binary64
from .soft_binary64 import add_binary64, multiply_binary64, divide_binary64

comptime _SIGN_BIT = UInt64(1) << 63
comptime _ONE = UInt64(0x3FF0000000000000)
comptime _INF = UInt64(0x7FF0000000000000)


@always_inline
def _unary(raw: UInt64, op: Int) -> UInt64:
    var sign = raw & _SIGN_BIT
    var mag = raw & ~_SIGN_BIT
    if op == SQRT:
        return sqrt_binary64(raw)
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


@always_inline
def _binary(left: UInt64, right: UInt64, op: Int) -> UInt64:
    if op == MUL:
        return multiply_binary64(left, right)
    if op == DIV:
        return divide_binary64(left, right)
    return add_binary64(left, right ^ _SIGN_BIT if op == SUB else right)


@always_inline
def _comparison_key(raw: UInt64) -> UInt64:
    # The extrema key ranks NaNs below numbers. CPU comparisons rank
    # them above +inf, with every NaN equal and both signed zeros equal.
    var key = float64_extreme_code(raw, False)
    return ~UInt64(0) if key == 0 else key


@always_inline
def _close(
    x: UInt64, y: UInt64, absolute: UInt64, relative: UInt64, nans_equal: Bool
) -> Bool:
    var a = x & ~_SIGN_BIT
    var b = y & ~_SIGN_BIT
    if a > _INF or b > _INF:
        return nans_equal and a > _INF and b > _INF
    if x == y or (a == 0 and b == 0):
        return True
    if a == _INF or b == _INF:
        return False
    # Nonnegative binary64 encodings sort as unsigned integer words.
    var bound = max(absolute, multiply_binary64(relative, max(a, b)))
    var distance = add_binary64(x, y ^ _SIGN_BIT) & ~_SIGN_BIT
    return distance <= bound


def evaluate_binary64[
    D: DType
](
    a: Pointer[UInt64, UntrackedOrigin[mut=False]],
    b: Pointer[UInt64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    program: Pointer[UInt64, UntrackedOrigin[mut=False]],
    steps: UInt32,
    output: Pointer[Scalar[D], MutUntrackedOrigin],
):
    var at = global_idx.x
    if at >= Int(rows):
        return
    var x = a[unsafe_offset=at]
    var y = b[unsafe_offset=at]
    # The host validates the postfix tree and maximum stack depth before
    # upload. Every operation propagates nulls from both arguments.
    var values = SIMD[DType.uint64, 8](0)
    var depth = 0
    var end = Int(steps) - Int(D == DType.uint8)
    for i in range(end):
        var op = Int(program[unsafe_offset=2 * i])
        if op == COL or op == LIT_FLOAT:
            var arg = program[unsafe_offset=2 * i + 1]
            values[depth] = arg if op == LIT_FLOAT else (x if arg == 0 else y)
            depth += 1
        elif op == ADD or op == SUB or op == MUL or op == DIV:
            depth -= 1
            values[depth - 1] = _binary(values[depth - 1], values[depth], op)
        else:
            values[depth - 1] = _unary(values[depth - 1], op)
    comptime if D == DType.uint8:
        var op = Int(program[unsafe_offset=2 * end])
        if IS_NAN <= op <= IS_INFINITE:
            # The sign does not affect classification. The encodings
            # immediately above infinity are exactly the NaN payloads.
            var mag = values[0] & ~_SIGN_BIT
            var hit = mag == _INF
            if op == IS_NAN:
                hit = mag > _INF
            elif op == IS_NOT_NAN:
                hit = mag <= _INF
            elif op == IS_FINITE:
                hit = mag < _INF
            output[unsafe_offset=at] = Scalar[D](hit)
            return
        if op == IS_CLOSE:
            output[unsafe_offset=at] = Scalar[D](
                _close(
                    values[0],
                    values[1],
                    values[2],
                    values[3],
                    program[unsafe_offset=2 * end + 1] != 0,
                )
            )
            return
        output[unsafe_offset=at] = Scalar[D](
            compare[DType.uint64, 1](
                op, _comparison_key(values[0]), _comparison_key(values[1])
            )[0]
        )
    else:
        output[unsafe_offset=at] = Scalar[D](values[0])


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
    if op == ADD or op == SUB or op == MUL or op == DIV:
        output[unsafe_offset=at] = _binary(raw, b[unsafe_offset=at], op)
    else:
        output[unsafe_offset=at] = _unary(raw, op)
