"""Batch kernels: operation/dtype dispatch occurs outside element loops."""
from dataframe._native import SHARED_ENGINE
from std.memory import Pointer
from dataframe.expr import ROUND
from dataframe.checked import (
    OVERFLOW,
    wide_add,
    wide_mul,
    wide_sub,
    add as _int64_add,
    sub as _int64_sub,
    mul as _int64_mul,
)
from dataframe.storage.bitmap import _bitmap_word
from dataframe.storage.buffer import _Buffer, _BufferData
from std.math import sqrt, exp, log, floor, ceil, pow, isinf, isnan
from std.ffi import external_call
from std.sys import size_of
from std.sys.info import simd_width_of
from std.memory import pack_bits
from dataframe.kernels.float_ops import arithmetic, compare, ordered
from dataframe.text.parse import parse_integer
from dataframe.storage.nested import ListColumn, StructColumn
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import (
    Column,
    _bit,
    _copy_validity,
    _pack_bits,
    _append_validity,
)
from dataframe.dtype import DataType, NUMERIC_DTYPES
from dataframe.kernels.cast import _decimal_to_float
from dataframe.kernels.numeric_input import _NumericInput
from dataframe.kernels.physical_input import _has_physical_storage
from dataframe.kernels.bitmap_input import (
    _ValidityInput,
    _BoolInput,
    _write_bitmap_byte,
)
from dataframe.decimal import (
    common_decimal,
    decimal_add_type,
    decimal_mod_type,
    decimal_mul_type,
    check_limit,
    decimal_round_type,
    precision_limit,
    divide_half_even,
    pow10,
)
from dataframe.storage.string import StringColumn, StringBuilder
from dataframe.series import Series, FixedElements, Storage
from dataframe.text.predicates import compare_with_literal
from dataframe.text.comparisons import compare_chunked_strings
from dataframe.expr import (
    ADD,
    SUB,
    MUL,
    GT,
    EQ,
    NE,
    EQ_MISSING,
    NE_MISSING,
    LT,
    GE,
    LE,
    DIV,
    FLOORDIV,
    MOD,
    REMAINDER,
    POW,
    CLIP_LOW,
    CLIP_HIGH,
    NEG,
    ABS,
    SQRT,
    EXP,
    LOG,
    FLOOR,
    CEIL,
    AND,
    OR,
    XOR,
    FILL_NULL,
    FILL_NAN,
    KEEP_NULLS,
    NOT,
    IS_NULL,
    IS_NOT_NULL,
    IS_NAN,
    IS_NOT_NAN,
    IS_FINITE,
    IS_INFINITE,
    is_comparison,
    is_logical,
    LOG_BASE,
    LOG1P,
    SIGN,
    CBRT,
    TRUNCATE,
    SIN,
    COS,
    TAN,
    ARCSIN,
    ARCCOS,
    ARCTAN,
    SINH,
    COSH,
    TANH,
    ARCSINH,
    ARCCOSH,
    ARCTANH,
    COT,
    DEGREES,
    RADIANS,
)

comptime INT64_MIN = Int64(-9223372036854775807) - 1
comptime INT64_MAX = Int64(9223372036854775807)


def checked_add(a: Int64, b: Int64) raises -> Int64:
    """Raise before signed 64-bit overflow; never silently promote to float."""
    return _int64_add["Int64 sum" + OVERFLOW](a, b)


def _checked_sub(a: Int64, b: Int64) raises -> Int64:
    return _int64_sub["Int64 subtraction" + OVERFLOW](a, b)


def _checked_mul(a: Int64, b: Int64) raises -> Int64:
    return _int64_mul["Int64 multiplication" + OVERFLOW](a, b)


def _checked_pow(base: Int64, exponent: Int64) raises -> Int64:
    if exponent < 0:
        raise Error("Int64 pow requires a nonnegative exponent")
    var result = Int64(1)
    var factor = base
    var remaining = exponent
    while remaining > 0:
        if remaining & 1 == 1:
            result = _checked_mul(result, factor)
        remaining >>= 1
        if remaining > 0:
            factor = _checked_mul(factor, factor)
    return result


def _round_half_away(value: Float64, decimals: Int) -> Float64:
    # Values at or beyond 2**52 are already integral; scaling could overflow.
    if isnan(value) or isinf(value) or abs(value) >= 4503599627370496.0:
        return value
    var scale = pow(Float64(10), Float64(abs(decimals)))
    var scaled = value * scale if decimals >= 0 else value / scale
    var rounded = floor(abs(scaled) + 0.5)
    if scaled < 0:
        rounded = -rounded
    return rounded / scale if decimals >= 0 else rounded * scale


def _length(left: Int, right: Int) raises -> Int:
    if left != right and left != 1 and right != 1:
        raise Error("Incompatible expression lengths")
    if left == 0 or right == 0:
        return 0
    return max(left, right)


def fit_mask(mask: List[Bool], n: Int) -> List[Bool]:
    """Resize an evaluation mask to a kernel's output length.

    Empty means every row is active. A scalar result is active when any row
    that could observe it is active.
    """
    if len(mask) == 0 or len(mask) == n:
        return mask.copy()
    if n == 1:
        var any_active = False
        for active in mask:
            any_active = any_active or active
        return [any_active]
    return List[Bool](length=n, fill=mask[0])


def _float_scalar[op: Int, D: DType](x: Scalar[D], y: Scalar[D]) -> Scalar[D]:
    comptime if op == FLOORDIV:
        return floor(x / y)
    elif op == MOD:
        if y == 0 or isnan(x) or isnan(y) or isinf(x):
            return Scalar[D](0) / Scalar[D](0)
        if isinf(y):
            # Python's divisor-sign remainder: opposite signs select the
            # infinite divisor; zero keeps the divisor's sign.
            if x == 0:
                return Scalar[D](-0.0) if y < 0 else Scalar[D](0.0)
            return y if (x < 0) != (y < 0) else x
        return x % y
    elif op == POW:
        # Use sqrt for exponent 0.5 and left-to-right multiplication for
        # integer exponents 2 through 9. This defines the rounding sequence
        # explicitly; a general power function can differ by an ulp even for a
        # square.
        if y == 0.5:
            return sqrt(x)
        if y > 1 and y < 10 and y == floor(y):
            var product = x
            for _ in range(1, Int(y)):
                product = product * x
            return product
        # The toolchain approximation violates NaN/infinity rules and loses
        # accuracy even for 10**0.5. Use the platform floating implementation.
        comptime if D == DType.float32:
            return external_call["powf", Float32](
                x.cast[DType.float32](), y.cast[DType.float32]()
            ).cast[D]()
        else:
            return external_call["pow", Float64](
                x.cast[DType.float64](), y.cast[DType.float64]()
            ).cast[D]()
    elif op == CLIP_LOW:
        if x != x or y != y:
            return x
        return y if x < y else x
    else:
        if x != x or y != y:
            return x
        return y if x > y else x


def float_remainder(x: Float64, y: Float64) -> Float64:
    """What is left of `x` after taking `y` a whole number of times, with the
    sign of `x`, and NaN for a zero `y`."""
    var size = _float_scalar[MOD, DType.float64](abs(x), abs(y))
    return -size if x < 0 else size


def _lanes[
    D: DType, width: Int
](column: Column[Scalar[D]], start: Int) -> SIMD[D, width]:
    """`width` payloads from row `start` read straight from the buffer, or a
    splat of the single value of a broadcast (one-row) operand."""
    if len(column) == 1:
        return SIMD[D, width](column._get(0))
    return column._ptr().unsafe_load[width=width](start)


def _mask[width: Int](valid: List[Bool], start: Int) -> SIMD[DType.bool, width]:
    """Validity flags for rows [start, start + width) as a vector mask."""
    return (
        valid.unsafe_ptr()
        .unsafe_offset(start)
        .unsafe_bitcast[Scalar[DType.bool]]()
        .unsafe_load[width=width]()
    )


@always_inline
def _packed_mask[
    width: Int
](bits: Span[UInt8, _], start: Int) -> SIMD[DType.bool, width]:
    """Expand only the current register's validity; absence means all valid."""
    if len(bits) == 0:
        return SIMD[DType.bool, width](fill=True)
    var result = SIMD[DType.bool, width](fill=False)
    comptime if width % 8 == 0:
        # A register starting on a byte of the bitmap (every block of a
        # kernel whose validity starts at row 0): each byte spreads to its
        # eight lanes with one vector compare, not a bit at a time.
        var first = start >> 3
        if start & 7 == 0 and first + width // 8 <= len(bits):
            var at = bits.unsafe_ptr().unsafe_offset(first)
            var lanes = SIMD[DType.uint8, 8](1, 2, 4, 8, 16, 32, 64, 128)
            comptime for byte in range(width // 8):
                var spread = (
                    SIMD[DType.uint8, 8](at[unsafe_offset=byte]) & lanes
                ).ne(SIMD[DType.uint8, 8](0))
                comptime for lane in range(8):
                    result[8 * byte + lane] = spread[lane]
            return result
    comptime for byte in range((width + 7) // 8):
        var value = _window_byte(bits, start + 8 * byte, 255)
        comptime for lane in range(min(8, width - 8 * byte)):
            result[8 * byte + lane] = (value >> UInt8(lane)) & 1 != 0
    return result


def _binary_validity[
    T: Copyable & Deinitable, U: Copyable & Deinitable
](left: Column[T], right: Column[U], n: Int) -> List[UInt8]:
    """AND operand windows without expanding validity or packing it again."""
    if len(left._bits[]) == 0:
        if len(right._bits[]) == 0:
            return List[UInt8]()
        return _window_bytes(right._bits[], right._offset, len(right), n, 255)
    var bits = _window_bytes(left._bits[], left._offset, len(left), n, 255)
    if len(right._bits[]) == 0:
        return bits^
    var scalar = len(right) == 1
    if not scalar and right._offset % 8 == 0:
        # Both bitmaps now start on a byte (the left was copied to row 0):
        # AND them a vector of bytes at a time.
        var dst = bits.unsafe_ptr()
        var src = right._bits[].unsafe_ptr().unsafe_offset(right._offset // 8)
        var count = min(len(bits), len(right._bits[]) - right._offset // 8)
        var k = 0
        while k + 32 <= count:
            dst.unsafe_offset(k).unsafe_store(
                dst.unsafe_offset(k).unsafe_load[width=32]()
                & src.unsafe_offset(k).unsafe_load[width=32]()
            )
            k += 32
        while k < count:
            dst.unsafe_offset(k)[] &= src.unsafe_offset(k)[]
            k += 1
        for rest in range(count, len(bits)):
            bits[rest] = 0
        return bits^
    var fill = UInt8(255) if scalar and right._valid(0) else UInt8(0)
    for k in range(len(bits)):
        bits[k] &= fill if scalar else _window_byte(
            right._bits[], right._offset + 8 * k, 255
        )
    return bits^


def _apply_mask(mut bits: List[UInt8], n: Int, mask: List[Bool]):
    """Intersect in place using fit_mask's scalar rules, without its copy."""
    if len(mask) == 0 or n == 0:
        return
    if len(mask) != n or n == 1:
        var active = mask[0]
        if n == 1:
            active = False
            for flag in mask:
                if flag:
                    active = True
                    break
        if not active:
            if len(bits) == 0:
                bits.resize((n + 7) // 8, 0)
            else:
                for k in range(len(bits)):
                    bits[k] = 0
        return
    if len(bits) == 0:
        bits.resize((n + 7) // 8, 255)
    var source = mask.unsafe_ptr().unsafe_bitcast[UInt8]()
    for k in range(n // 8):
        bits[k] &= pack_bits[DType.uint8](
            source.unsafe_load[width=8](8 * k).ne(SIMD[DType.uint8, 8](0))
        )
    for i in range(n - n % 8, n):
        if not mask[i]:
            bits[i // 8] &= ~(UInt8(1) << UInt8(i % 8))


def _clear_validity(mut bits: List[UInt8], n: Int, row: Int):
    if len(bits) == 0:
        bits.resize((n + 7) // 8, 255)
    bits[row // 8] &= ~(UInt8(1) << UInt8(row % 8))


def _numeric_float[
    op: Int, width: Int, D: DType
](left: Column[Scalar[D]], right: Column[Scalar[D]]) raises -> Series:
    """Float binary kernel with contiguous SIMD loads from the source
    buffers (no gather or copy). Null lanes are computed on their payload
    slots (harmless for floats) and zeroed in the output; the final
    `n % width` rows run one lane at a time, so no load passes the end."""
    var n = _length(len(left), len(right))
    var valid = _binary_validity(left, right, n)
    comptime predicate = is_comparison(op)
    var values = List[Scalar[D]](unsafe_uninit_length=0 if predicate else n)
    var predicates = List[Bool](length=n if predicate else 0, fill=False)
    var main = n - n % width
    for start in range(0, main, width):
        _float_block[op, width, D](
            left, right, start, valid, values, predicates
        )
    for start in range(main, n):
        _float_block[op, 1, D](left, right, start, valid, values, predicates)
    comptime if predicate:
        return Series(
            "", BoolColumn(values=_pack_bits(predicates), bits=valid^, length=n)
        )
    else:
        return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _float_block[
    op: Int, width: Int, D: DType
](
    left: Column[Scalar[D]],
    right: Column[Scalar[D]],
    start: Int,
    valid: List[UInt8],
    mut values: List[Scalar[D]],
    mut predicates: List[Bool],
):
    var x = _lanes[D, width](left, start)
    var y = _lanes[D, width](right, start)
    comptime if is_comparison(op):
        var result = compare[D, width](op, x, y)
        var mask = _packed_mask[width](Span(valid), start)
        predicates.unsafe_ptr().unsafe_offset(start).unsafe_bitcast[
            Scalar[DType.bool]
        ]().unsafe_store(result & mask)
    else:
        var result: SIMD[D, width]
        comptime if op == ADD or op == SUB or op == MUL or op == DIV:
            result = arithmetic[D, width](op, x, y)
        else:
            result = SIMD[D, width](0)
            comptime for lane in range(width):
                result[lane] = _float_scalar[op, D](x[lane], y[lane])
        values.unsafe_ptr().unsafe_offset(start).unsafe_store(
            _packed_mask[width](Span(valid), start).select(
                result, SIMD[D, width](0)
            )
        )


# Integer widths other than Int64 compute in 128 bits (signed or unsigned to
# match the operand) and range-check the result, which covers MIN // -1,
# unsigned underflow, and every product of two 64-bit magnitudes.


def _wide_type(D: DType) -> DType:
    return DType.int128 if D.is_signed() else DType.uint128


def _narrow[
    D: DType, W: DType
](value: Scalar[W], what: String) raises -> Scalar[D]:
    if value > Scalar[D].max.cast[W]() or value < Scalar[D].min.cast[W]():
        raise Error(String(D) + " " + what + OVERFLOW)
    return value.cast[D]()


def _int_binary[
    op: Int, D: DType
](x: Scalar[D], y: Scalar[D]) raises -> Scalar[D]:
    """Checked + - * ** // % for one integer width; // and % assume y != 0."""
    comptime if D == DType.int64:
        var a = rebind[Int64](x)
        var b = rebind[Int64](y)
        var r: Int64
        comptime if op == ADD:
            r = checked_add(a, b)
        elif op == SUB:
            r = _checked_sub(a, b)
        elif op == MUL:
            r = _checked_mul(a, b)
        elif op == POW:
            r = _checked_pow(a, b)
        elif op == FLOORDIV:
            if b == -1:
                if a == INT64_MIN:
                    raise Error("Int64 floor division overflow")
                r = -a
            else:
                r = a // b
        else:
            r = 0 if b == -1 else a % b
        return rebind[Scalar[D]](r)
    elif size_of[Scalar[D]]() == 16:
        return _int128_binary[op, D](x, y)
    else:
        comptime W = _wide_type(D)
        var a = x.cast[W]()
        var b = y.cast[W]()
        comptime if op == ADD:
            return _narrow[D, W](a + b, "addition")
        elif op == SUB:
            comptime if not D.is_signed():
                if b > a:
                    raise Error(String(D) + " subtraction" + OVERFLOW)
            return _narrow[D, W](a - b, "subtraction")
        elif op == MUL:
            return _narrow[D, W](a * b, "multiplication")
        elif op == FLOORDIV:
            return _narrow[D, W](a // b, "floor division")
        elif op == MOD:
            return (a % b).cast[D]()
        else:
            comptime if D.is_signed():
                if b < 0:
                    raise Error(
                        String(D) + " pow requires a nonnegative exponent"
                    )
            var result = Scalar[W](1)
            var factor = a
            var remaining = b
            while remaining > 0:
                if remaining & 1 == 1:
                    result = _narrow[D, W](result * factor, "pow").cast[W]()
                remaining >>= 1
                if remaining > 0:
                    factor = _narrow[D, W](factor * factor, "pow").cast[W]()
            return result.cast[D]()


def _int128_binary[
    op: Int, D: DType
](x: Scalar[D], y: Scalar[D]) raises -> Scalar[D]:
    """Checked + - * ** // % for a 128-bit integer, which has no wider
    type: the operations report overflow themselves."""
    comptime if op == ADD:
        var r = wide_add(x, y)
        if r[1]:
            raise Error(String(D) + " addition overflow")
        return r[0]
    elif op == SUB:
        var r = wide_sub(x, y)
        if r[1]:
            raise Error(String(D) + " subtraction overflow")
        return r[0]
    elif op == MUL:
        var r = wide_mul(x, y)
        if r[1]:
            raise Error(String(D) + " multiplication overflow")
        return r[0]
    elif op == FLOORDIV:
        comptime if D.is_signed():
            if y == -1:
                if x == Scalar[D].min:
                    raise Error(String(D) + " floor division overflow")
                return -x
        return x // y
    elif op == MOD:
        comptime if D.is_signed():
            if y == -1:
                return 0
        return x % y
    else:
        comptime if D.is_signed():
            if y < 0:
                raise Error(String(D) + " pow requires a nonnegative exponent")
        var result = Scalar[D](1)
        var factor = x
        var remaining = y
        while remaining > 0:
            if remaining & 1 == 1:
                var r = wide_mul(result, factor)
                if r[1]:
                    raise Error(String(D) + " pow overflow")
                result = r[0]
            remaining >>= 1
            if remaining > 0:
                var f = wide_mul(factor, factor)
                if f[1]:
                    raise Error(String(D) + " pow overflow")
                factor = f[0]
        return result


@always_inline
def _lane_op[
    op: Int, L: DType, lanes: Int
](x: SIMD[L, lanes], y: SIMD[L, lanes]) -> SIMD[L, lanes]:
    comptime if op == ADD:
        return x + y
    elif op == SUB:
        return x - y
    else:
        return x * y


def _vector_int[
    op: Int, D: DType, nullable: Bool = False
](
    left: Column[Scalar[D]],
    right: Column[Scalar[D]],
    n: Int,
    var valid: List[UInt8] = List[UInt8](),
) raises -> Series:
    """Checked `+`, `-` or `*` in widened lanes, with one range check per
    block (#384). Nullable inputs substitute zero before arithmetic; only
    observed rows in an overflowing block are redone with scalar checks."""
    # 8- and 16-bit values add, subtract and multiply within Int32, so their
    # lanes are Int32: half the registers of Int64 lanes, so twice the values
    # per instruction.
    comptime L = DType.int32 if size_of[Scalar[D]]() <= 2 else DType.int64
    # Nullable selection and overflow masks stay in a native register.
    # Dense inputs retain the existing 16-row widening kernel.
    comptime lanes = simd_width_of[L]() if nullable else 16
    var values = List[Scalar[D]](unsafe_uninit_length=n)
    var out = values.unsafe_ptr()
    var a = left._ptr()
    var b = right._ptr()
    var a_scalar = len(left) == 1
    var b_scalar = len(right) == 1
    var low = SIMD[L, lanes](Scalar[L](Scalar[D].min))
    var high = SIMD[L, lanes](Scalar[L](Scalar[D].max))
    var i = 0
    while i + lanes <= n:
        var x = SIMD[L, lanes](Scalar[L](a[])) if a_scalar else a.unsafe_load[
            width=lanes
        ](i).cast[L]()
        var y = SIMD[L, lanes](Scalar[L](b[])) if b_scalar else b.unsafe_load[
            width=lanes
        ](i).cast[L]()
        comptime if nullable:
            var active = _packed_mask[lanes](Span(valid), i)
            x = active.select(x, SIMD[L, lanes](0))
            y = active.select(y, SIMD[L, lanes](0))
        var r = _lane_op[op, L, lanes](x, y)
        if (r.lt(low) | r.gt(high)).reduce_or():
            for k in range(lanes):
                comptime if nullable:
                    if len(valid) > 0 and not _bit(Span(valid), i + k):
                        continue
                _ = _int_binary[op, D](
                    left._get(0 if a_scalar else i + k),
                    right._get(0 if b_scalar else i + k),
                )
        out.unsafe_store(i, r.cast[D]())
        i += lanes
    while i < n:
        comptime if nullable:
            if len(valid) > 0 and not _bit(Span(valid), i):
                out.unsafe_offset(i)[] = 0
                i += 1
                continue
        out.unsafe_offset(i)[] = _int_binary[op, D](
            left._get(0 if a_scalar else i), right._get(0 if b_scalar else i)
        )
        i += 1
    return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _numeric_int[
    op: Int, D: DType
](
    left: Column[Scalar[D]], right: Column[Scalar[D]], mask: List[Bool]
) raises -> Series:
    var n = _length(len(left), len(right))
    comptime if (op == ADD or op == SUB or op == MUL) and (
        D == DType.int8 or D == DType.int16 or D == DType.int32
    ):
        if (
            len(mask) == 0
            and n > 0
            and left.null_count() == 0
            and right.null_count() == 0
        ):
            return _vector_int[op, D](left, right, n)
    var valid = _binary_validity(left, right, n)
    _apply_mask(valid, n, mask)
    comptime if (op == ADD or op == SUB or op == MUL) and (
        D == DType.int8 or D == DType.int16 or D == DType.int32
    ):
        return _vector_int[op, D, True](left, right, n, valid^)
    comptime predicate = is_comparison(op)
    comptime floating = op == DIV
    var values = List[Scalar[D]](
        length=0 if predicate or floating else n, fill=0
    )
    var floats = List[Float64](length=n if floating else 0, fill=0)
    var predicates = List[Bool](length=n if predicate else 0, fill=False)
    # Wider integers and other operations keep their scalar checks. Validity
    # is combined once; no null or inactive payload enters arithmetic.
    for i in range(n):
        var a = 0 if len(left) == 1 else i
        var b = 0 if len(right) == 1 else i
        if len(valid) > 0 and not _bit(Span(valid), i):
            continue
        var x = left._get(a)
        var y = right._get(b)
        comptime if op == ADD or op == SUB or op == MUL or op == POW:
            values[i] = _int_binary[op, D](x, y)
        elif op == DIV:
            floats[i] = x.cast[DType.float64]() / y.cast[DType.float64]()
        elif op == FLOORDIV or op == MOD:
            if y == 0:
                _clear_validity(valid, n, i)
            else:
                values[i] = _int_binary[op, D](x, y)
        elif op == CLIP_LOW:
            values[i] = max(x, y)
        elif op == CLIP_HIGH:
            values[i] = min(x, y)
        elif op == GT:
            predicates[i] = x > y
        elif op == LT:
            predicates[i] = x < y
        elif op == GE:
            predicates[i] = x >= y
        elif op == LE:
            predicates[i] = x <= y
        elif op == EQ:
            predicates[i] = x == y
        else:
            predicates[i] = x != y
    comptime if predicate:
        return Series(
            "", BoolColumn(values=_pack_bits(predicates), bits=valid^, length=n)
        )
    elif floating:
        return Series("", Column[Float64](values=floats^, bits=valid^))
    else:
        return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _compare_bools[
    op: Int
](left: BoolColumn, right: BoolColumn) raises -> Series:
    var n = _length(len(left), len(right))
    var values = List[Bool](length=n, fill=False)
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        var a = 0 if len(left) == 1 else i
        var b = 0 if len(right) == 1 else i
        valid[i] = left._valid(a) and right._valid(b)
        if valid[i]:
            var x = Int(left._get(a))
            var y = Int(right._get(b))
            comptime if op == GT:
                values[i] = x > y
            elif op == LT:
                values[i] = x < y
            elif op == GE:
                values[i] = x >= y
            elif op == LE:
                values[i] = x <= y
            elif op == EQ:
                values[i] = x == y
            else:
                values[i] = x != y
    return Series("", BoolColumn(values, valid))


def _fill_null_bools(left: BoolColumn, right: BoolColumn) raises -> BoolColumn:
    """Left where it is valid, else right, on bitmaps a byte (eight rows) at
    a time. Numeric `is_in` runs this once per listed value."""
    var n = _length(len(left), len(right))
    var count = (n + 7) // 8
    var values = _window_bytes(left._data[], left._offset, len(left), n, 0)
    var valid = _window_bytes(left._bits[], left._offset, len(left), n, 255)
    var other = _window_bytes(right._data[], right._offset, len(right), n, 0)
    var other_valid = _window_bytes(
        right._bits[], right._offset, len(right), n, 255
    )
    var v = values.unsafe_ptr()
    var m = valid.unsafe_ptr()
    var w = other.unsafe_ptr()
    var p = other_valid.unsafe_ptr()
    for k in range(count):
        var mine = m.unsafe_offset(k)[]
        var either = mine | p.unsafe_offset(k)[]
        v.unsafe_offset(k)[] = (
            (v.unsafe_offset(k)[] & mine) | (w.unsafe_offset(k)[] & ~mine)
        ) & either
        m.unsafe_offset(k)[] = either
    return BoolColumn(values=values^, bits=valid^, length=n)


def _validity_bytes(series: Series, n: Int) -> List[UInt8]:
    """A series' validity as an n-row bitmap, read from its column."""
    if series.is_chunked():
        var result = List[UInt8](length=(n + 7) // 8, fill=0)
        var input = _ValidityInput(series)
        comptime W = simd_width_of[DType.uint8]()
        var row = 0
        while row < n:
            var count = input.available(n - row)
            if row % 8 == 0 and count >= 8 * W:
                result.unsafe_ptr().unsafe_store(
                    row // 8, input.valid_bytes[W]()
                )
                count = 8 * W
            else:
                count = min(count, 8 - row % 8)
                _write_bitmap_byte(result, row, input.valid(count), count)
            input.advance(count)
            row += count
        return result^
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if series._data.isa[Column[Scalar[D]]]():
            ref column = series._data[Column[Scalar[D]]]
            return _window_bytes(
                column._bits[], column._offset, len(column), n, 255
            )
    if series._data.isa[Column[Int128]]():
        ref wide = series._data[Column[Int128]]
        return _window_bytes(wide._bits[], wide._offset, len(wide), n, 255)
    if series._data.isa[BoolColumn]():
        ref bools = series._data[BoolColumn]
        return _window_bytes(bools._bits[], bools._offset, len(bools), n, 255)
    if series._data.isa[StringColumn]():
        ref text = series._data[StringColumn]
        return _window_bytes(text._bits[], text._offset, len(text), n, 255)
    return _pack_bits(validity(series))


def _null_test[present: Bool](input: Series) -> Series:
    """IS NOT NULL (present) or IS NULL, read from the validity bitmap a
    byte at a time; the
    result is never null. No decimal widening: only validity is read."""
    var n = len(input)
    var count = (n + 7) // 8
    var values = _validity_bytes(input, n)
    comptime if not present:
        for k in range(count):
            values[k] = ~values[k]
    if count > 0 and n % 8 != 0:
        values[count - 1] &= UInt8((1 << (n % 8)) - 1)
    return Series(
        "",
        BoolColumn(
            values=values^,
            bits=List[UInt8](length=count, fill=255),
            length=n,
        ),
    )


def _keep_nulls_bits(left: Series, right: BoolColumn) raises -> BoolColumn:
    """Right's values, null where left is null: bitmaps, a byte at a time."""
    var n = _length(len(left), len(right))
    var count = (n + 7) // 8
    var mask = _validity_bytes(left, n)
    var values = _window_bytes(right._data[], right._offset, len(right), n, 0)
    var valid = _window_bytes(right._bits[], right._offset, len(right), n, 255)
    var v = values.unsafe_ptr()
    var m = valid.unsafe_ptr()
    var l = mask.unsafe_ptr()
    for k in range(count):
        var keep = m.unsafe_offset(k)[] & l.unsafe_offset(k)[]
        m.unsafe_offset(k)[] = keep
        v.unsafe_offset(k)[] &= keep
    return BoolColumn(values=values^, bits=valid^, length=n)


def _keep_nulls_bools(mask: List[Bool], right: BoolColumn) raises -> BoolColumn:
    var n = _length(len(mask), len(right))
    var values = List[Bool](capacity=n)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        var a = 0 if len(mask) == 1 else i
        var b = 0 if len(right) == 1 else i
        values.append(right._get(b))
        valid.append(mask[a] and right._valid(b))
    return BoolColumn(values, valid)


def _choose_bools(
    selected: List[Bool], then: BoolColumn, other: BoolColumn
) raises -> BoolColumn:
    var n = len(selected)
    var values = List[Bool](capacity=n)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        if selected[i]:
            var a = 0 if len(then) == 1 else i
            values.append(then._get(a))
            valid.append(then._valid(a))
        else:
            var b = 0 if len(other) == 1 else i
            values.append(other._get(b))
            valid.append(other._valid(b))
    return BoolColumn(values, valid)


def _compare_strings[
    op: Int
](left: StringColumn, right: StringColumn) raises -> Series:
    """Byte-wise comparison of borrowed UTF-8 rows (code point order)."""
    # A column against a literal runs on every worker over raw bytes (#373).
    if len(right) == 1 and len(left) != 1 and right._valid(0):
        return compare_with_literal(left, op, right._get(0), False)
    if len(left) == 1 and len(right) != 1 and left._valid(0):
        return compare_with_literal(right, op, left._get(0), True)
    var n = _length(len(left), len(right))
    var values = List[Bool](length=n, fill=False)
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        var a = 0 if len(left) == 1 else i
        var b = 0 if len(right) == 1 else i
        valid[i] = left._valid(a) and right._valid(b)
        if valid[i]:
            var x = left._get(a)
            var y = right._get(b)
            # StringSpan lacks a slice-to-slice >=, so derive it from <.
            comptime if op == GT:
                values[i] = y < x
            elif op == LT:
                values[i] = x < y
            elif op == GE:
                values[i] = not (x < y)
            elif op == LE:
                values[i] = not (y < x)
            elif op == EQ:
                values[i] = x == y
            else:
                values[i] = x != y
    return Series("", BoolColumn(values, valid))


def _decimal_result(
    op: Int, left: DataType, right: DataType
) raises -> DataType:
    if is_comparison(op):
        return DataType.BOOL
    if op == ADD or op == SUB:
        return decimal_add_type(left, right)
    if op == MUL:
        return decimal_mul_type(left, right)
    if op == DIV or op == FLOORDIV:
        return DataType.FLOAT64
    if op == MOD or op == REMAINDER:
        return decimal_mod_type(left, right)
    raise Error("decimal operation is not supported")


def _decimal_output(
    var values: List[Int128], var valid: List[Bool], dtype: DataType
) raises -> Series:
    """Exact decimal results stored at `dtype`'s width; each already fits
    its precision (`check_limit`), so narrowing loses nothing. `valid` is
    empty when every row is valid."""
    var width = dtype.decimal_width()
    if width == 128:
        if len(valid) == 0:
            return Series("", Column[Int128](values^)).with_dtype(dtype)
        return Series("", Column[Int128](values^, valid)).with_dtype(dtype)
    var n = len(values)
    if width == 64:
        var narrow = List[Int64](unsafe_uninit_length=n)
        for i in range(n):
            narrow[i] = Int64(values[i])
        if len(valid) == 0:
            return Series("", Column[Int64](narrow^)).with_dtype(dtype)
        return Series("", Column[Int64](narrow^, valid)).with_dtype(dtype)
    var narrow = List[Int32](unsafe_uninit_length=n)
    for i in range(n):
        narrow[i] = Int32(values[i])
    if len(valid) == 0:
        return Series("", Column[Int32](narrow^)).with_dtype(dtype)
    return Series("", Column[Int32](narrow^, valid)).with_dtype(dtype)


def _decimal_output_bits(
    var values: List[Int128], var bits: List[UInt8], dtype: DataType
) raises -> Series:
    """`_decimal_output` with validity as a bitmap aligned to row 0 (empty
    when every row is valid)."""
    var width = dtype.decimal_width()
    if width == 128:
        if len(bits) == 0:
            return Series("", Column[Int128](values^)).with_dtype(dtype)
        return Series(
            "", Column[Int128](values=values^, bits=bits^)
        ).with_dtype(dtype)
    var n = len(values)
    if width == 64:
        var narrow = List[Int64](unsafe_uninit_length=n)
        for i in range(n):
            narrow[i] = Int64(values[i])
        if len(bits) == 0:
            return Series("", Column[Int64](narrow^)).with_dtype(dtype)
        return Series("", Column[Int64](values=narrow^, bits=bits^)).with_dtype(
            dtype
        )
    var narrow = List[Int32](unsafe_uninit_length=n)
    for i in range(n):
        narrow[i] = Int32(values[i])
    if len(bits) == 0:
        return Series("", Column[Int32](narrow^)).with_dtype(dtype)
    return Series("", Column[Int32](values=narrow^, bits=bits^)).with_dtype(
        dtype
    )


def _decimal_quotient(left: Series, right: Series) raises -> Series:
    """Compute a decimal quotient after converting both sides to Float64;
    return null where the divisor is zero or either side is null."""
    var x = _decimal_to_float(left)
    var y = _decimal_to_float(right)
    ref a = x._data[Column[Float64]]
    ref b = y._data[Column[Float64]]
    var n = _length(len(a), len(b))
    var values = List[Float64](length=n, fill=0)
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        var ai = 0 if len(a) == 1 else i
        var bi = 0 if len(b) == 1 else i
        if a._valid(ai) and b._valid(bi) and b._get(bi) != 0:
            values[i] = a._get(ai) / b._get(bi)
            valid[i] = True
    return Series("", Column[Float64](values^, valid))


def _decimal_floor_mod[
    op: Int
](left: Series, right: Series, mask: List[Bool]) raises -> Series:
    """Floored quotient (`//`, as Float64) or remainder (`%`) of two decimal
    columns of 128-bit storage, null where the divisor is zero or either
    side is null, as for integers. A REMAINDER has the dividend's sign, and
    raises for a zero divisor.

    Both operands are first brought to their common (larger) scale, where
    they are exact integers x and y. Then x // y is the floored quotient of
    the decimal values, and x % y (which takes the divisor's sign, as the
    integer remainder does) is their remainder at that scale. A remainder
    is smaller in magnitude than its divisor, so it always fits the result
    precision. When the result type is decimal, its precision bounds every
    operand at the common scale by 10^38, so the rescaling cannot overflow.
    Only a Float64 remainder (past 38 digits) or a floored quotient can
    meet an operand that leaves 128 bits at the common scale; that row is
    computed from the Float64 values instead, the closest the result type
    holds."""
    ref a = left._data[Column[Int128]]
    ref b = right._data[Column[Int128]]
    var n = _length(len(a), len(b))
    var result_dtype = _decimal_result(op, left.dtype(), right.dtype())
    var decimal_result = result_dtype.is_decimal()
    var scale = max(left.dtype().scale(), right.dtype().scale())
    var left_factor = pow10(scale - left.dtype().scale())
    var right_factor = pow10(scale - right.dtype().scale())
    var left_unit = Float64(pow10(left.dtype().scale()))
    var right_unit = Float64(pow10(right.dtype().scale()))
    var unit = Float64(pow10(scale))
    var limit = precision_limit(
        result_dtype.precision() if decimal_result else 38
    )
    var valid = List[Bool](length=n, fill=False)
    var exact = List[Int128](length=n if decimal_result else 0, fill=0)
    var floats = List[Float64](length=0 if decimal_result else n, fill=0)
    for i in range(n):
        var ai = 0 if len(a) == 1 else i
        var bi = 0 if len(b) == 1 else i
        if not (a._valid(ai) and b._valid(bi)):
            continue
        if len(mask) == n and not mask[i]:
            continue
        var raw_x = a._get(ai)
        var raw_y = b._get(bi)
        if raw_y == 0:
            comptime if op == REMAINDER:
                raise Error("division by zero")
            continue
        valid[i] = True
        var x = wide_mul(raw_x, left_factor)
        var y = wide_mul(raw_y, right_factor)
        if x[1] or y[1]:
            # Only reachable for a Float64 result (see above).
            var fx = Float64(raw_x) / left_unit
            var fy = Float64(raw_y) / right_unit
            comptime if op == FLOORDIV:
                floats[i] = floor(fx / fy)
            elif op == REMAINDER:
                floats[i] = float_remainder(fx, fy)
            else:
                floats[i] = _float_scalar[MOD, DType.float64](fx, fy)
            continue
        comptime if op == FLOORDIV:
            floats[i] = Float64(x[0] // y[0])
        else:
            var remainder = x[0] % y[0]
            comptime if op == REMAINDER:
                # `%` takes the divisor's sign; this one the dividend's.
                if remainder != 0 and (x[0] < 0) != (y[0] < 0):
                    remainder -= y[0]
            if decimal_result:
                exact[i] = check_limit(remainder, limit, result_dtype)
            else:
                floats[i] = Float64(remainder) / unit
    if decimal_result:
        return _decimal_output(exact^, valid^, result_dtype)
    return Series("", Column[Float64](floats^, valid))


def _decimal_mul(a: Int128, b: Int128) raises -> Int128:
    # Factors that fit 64 bits cannot overflow 128: skip the division (#385).
    comptime limit = Int128(Int64.max)
    if a <= limit and a >= -limit and b <= limit and b >= -limit:
        return a * b
    if a != 0 and (b > Int128.max / abs(a) or b < Int128.min / abs(a)):
        raise Error("decimal multiplication overflow")
    return a * b


@always_inline
def _round_div[divisor: Int](numerator: Int128) -> Int128:
    """`divide_half_even` by a power of ten known when compiling, so a
    quotient that fits 64 bits is a multiply and shift, not a division."""
    var negative = numerator < 0
    var magnitude = -numerator if negative else numerator
    if magnitude > Int128(Int64.max):
        return divide_half_even(numerator, Int128(divisor))
    comptime d = Int64(divisor)
    var m = Int64(magnitude)
    var q = m // d
    var r = m - q * d
    var rest = d - r
    if r > rest or (r == rest and q % 2 == 1):
        q += 1
    return Int128(-q) if negative else Int128(q)


def _largest_magnitude[D: DType](column: Column[Scalar[D]]) -> Int128:
    """The largest absolute value in a column without nulls."""
    var values = column._ptr()
    var most = Int128(0)
    for i in range(len(column)):
        var v = values[unsafe_offset=i].cast[DType.int128]()
        most = max(most, -v if v < 0 else v)
    return most


def _decimal_mul_narrow[
    divisor: Int, A: DType, B: DType
](a: Column[Scalar[A]], b: Column[Scalar[B]], n: Int) -> Optional[List[Int128]]:
    """Compute a decimal product rounded half-even by `divisor` (a power
    of ten or 1) in 64-bit arithmetic when the operands' largest
    magnitudes guarantee the product fits Int64. Division by a constant
    then reduces to a multiply and shift. Return None when it could
    overflow."""
    var x_most = _largest_magnitude(a)
    var y_most = _largest_magnitude(b)
    if x_most > Int128(Int64.max) or y_most > Int128(Int64.max):
        return None
    if x_most * y_most >= Int128(Int64.max):
        return None
    var values = List[Int128](unsafe_uninit_length=n)
    var out = values.unsafe_ptr()
    var xs = a._ptr()
    var ys = b._ptr()
    var left_one = len(a) == 1
    var right_one = len(b) == 1
    comptime d = Int64(divisor)
    for i in range(n):
        var product = Int64(xs[unsafe_offset=0 if left_one else i]) * Int64(
            ys[unsafe_offset=0 if right_one else i]
        )
        comptime if divisor > 1:
            var negative = product < 0
            var m = -product if negative else product
            var q = m // d
            var r = m - q * d
            var rest = d - r
            if r > rest or (r == rest and q % 2 == 1):
                q += 1
            product = -q if negative else q
        out[unsafe_offset=i] = Int128(product)
    return values^


def _decimal_dense[
    op: Int, divisor: Int, A: DType, B: DType
](
    a: Column[Scalar[A]],
    b: Column[Scalar[B]],
    n: Int,
    left_factor: Int128,
    right_factor: Int128,
    rescale: Int128,
    limit: Int128,
    dtype: DataType,
    valid: List[UInt8],
) raises -> List[Int128]:
    """Read packed validity 64 rows at a time. An absent bitmap means every row
    is valid, so no mask bytes need to be loaded for all-valid input."""
    comptime if op == MUL and divisor > 0:
        var narrow = _decimal_mul_narrow[divisor](a, b, n)
        if narrow:
            var values = narrow.take()
            var at = values.unsafe_ptr()
            for base in range(0, n, 64):
                var end = min(base + 64, n)
                var state = _block_state(valid, base, end)
                if state == _BLOCK_ALL:
                    for i in range(base, end):
                        _ = check_limit(at[unsafe_offset=i], limit, dtype)
                elif state == _BLOCK_NONE:
                    for i in range(base, end):
                        at[unsafe_offset=i] = 0
                else:
                    for i in range(base, end):
                        if _bit(Span(valid), i):
                            _ = check_limit(at[unsafe_offset=i], limit, dtype)
                        else:
                            at[unsafe_offset=i] = 0
            return values^
    var values = List[Int128](unsafe_uninit_length=n)
    var out = values.unsafe_ptr()
    var left_one = len(a) == 1
    var right_one = len(b) == 1
    for base in range(0, n, 64):
        var end = min(base + 64, n)
        var state = _block_state(valid, base, end)
        if state == _BLOCK_ALL:
            for i in range(base, end):
                out[unsafe_offset=i] = _decimal_value[op, divisor](
                    a,
                    b,
                    0 if left_one else i,
                    0 if right_one else i,
                    left_factor,
                    right_factor,
                    rescale,
                    limit,
                    dtype,
                )
        elif state == _BLOCK_NONE:
            for i in range(base, end):
                out[unsafe_offset=i] = 0
        else:
            for i in range(base, end):
                if _bit(Span(valid), i):
                    out[unsafe_offset=i] = _decimal_value[op, divisor](
                        a,
                        b,
                        0 if left_one else i,
                        0 if right_one else i,
                        left_factor,
                        right_factor,
                        rescale,
                        limit,
                        dtype,
                    )
                else:
                    out[unsafe_offset=i] = 0
    return values^


@always_inline
def _decimal_value[
    op: Int, divisor: Int, A: DType, B: DType
](
    a: Column[Scalar[A]],
    b: Column[Scalar[B]],
    ai: Int,
    bi: Int,
    left_factor: Int128,
    right_factor: Int128,
    rescale: Int128,
    limit: Int128,
    dtype: DataType,
) raises -> Int128:
    """One row of `_decimal_dense`: decimal64 inputs are read at their
    width and widened per value."""
    var x = Int128(a._ptr()[unsafe_offset=ai])
    var y = Int128(b._ptr()[unsafe_offset=bi])
    var value: Int128
    comptime if op == MUL:
        value = _decimal_mul(x, y)
        comptime if divisor > 1:
            value = _round_div[divisor](value)
        elif divisor == 0:
            value = divide_half_even(value, rescale)
    else:
        if left_factor != 1:
            x = _decimal_mul(x, left_factor)
        if right_factor != 1:
            y = _decimal_mul(y, right_factor)
        value = x + y if op == ADD else x - y
    return check_limit(value, limit, dtype)


comptime _BLOCK_ALL = 0
comptime _BLOCK_NONE = 1
comptime _BLOCK_MIXED = 2


@always_inline
def _block_state(valid: List[UInt8], start: Int, end: Int) -> Int:
    """Whether rows [start, end) of a bitmap aligned to row 0 are all
    valid, all null or mixed; an empty bitmap is all valid. `start` is a
    multiple of 64, so the block is whole bytes but for a final partial
    one."""
    if len(valid) == 0:
        return _BLOCK_ALL
    var first = start >> 3
    var full = (end - start) >> 3
    var any = UInt8(0)
    var every = UInt8(255)
    var bytes = valid.unsafe_ptr()
    for k in range(full):
        var byte = bytes[unsafe_offset=first + k]
        any |= byte
        every &= byte
    var rest = (end - start) & 7
    if rest > 0:
        var keep = (UInt8(1) << UInt8(rest)) - 1
        var byte = bytes[unsafe_offset=first + full] & keep
        any |= byte
        if byte != keep:
            every = 0
    if every == 255:
        return _BLOCK_ALL
    if any == 0:
        return _BLOCK_NONE
    return _BLOCK_MIXED


def _dense_decimal[
    op: Int, A: DType, B: DType
](
    a: Column[Scalar[A]],
    b: Column[Scalar[B]],
    left_dtype: DataType,
    right_dtype: DataType,
    result_dtype: DataType,
) raises -> Series:
    """Decimal ADD, SUB or MUL of columns at their storage widths (Int64 or
    Int128), null where either side is; the result is stored at its
    type's width."""
    var n = _length(len(a), len(b))
    var valid = _binary_validity(a, b, n)
    var common = max(left_dtype.scale(), right_dtype.scale())
    var lf = pow10(common - left_dtype.scale())
    var rf = pow10(common - right_dtype.scale())
    var lim = precision_limit(result_dtype.precision())
    var shift = left_dtype.scale() + right_dtype.scale() - result_dtype.scale()
    var scale = pow10(max(shift, 0))
    var dense: List[Int128]
    comptime if op == MUL:
        if shift <= 0:
            dense = _decimal_dense[op, 1, A, B](
                a, b, n, lf, rf, scale, lim, result_dtype, valid
            )
        elif shift == 1:
            dense = _decimal_dense[op, 10, A, B](
                a, b, n, lf, rf, scale, lim, result_dtype, valid
            )
        elif shift == 2:
            dense = _decimal_dense[op, 100, A, B](
                a, b, n, lf, rf, scale, lim, result_dtype, valid
            )
        elif shift == 3:
            dense = _decimal_dense[op, 1000, A, B](
                a, b, n, lf, rf, scale, lim, result_dtype, valid
            )
        elif shift == 4:
            dense = _decimal_dense[op, 10000, A, B](
                a, b, n, lf, rf, scale, lim, result_dtype, valid
            )
        else:
            dense = _decimal_dense[op, 0, A, B](
                a, b, n, lf, rf, scale, lim, result_dtype, valid
            )
    else:
        dense = _decimal_dense[op, 1, A, B](
            a, b, n, lf, rf, scale, lim, result_dtype, valid
        )
    return _decimal_output_bits(dense^, valid^, result_dtype)


def _decimal_side64(series: Series) -> Optional[Column[Int64]]:
    """A decimal operand without nulls read at 64 bits: decimal64 as it
    is, or a one-row decimal128 (a literal) whose value fits. None
    otherwise."""
    if series._data.isa[Column[Int64]]():
        return series._data[Column[Int64]].copy()
    if len(series) != 1 or not series._data.isa[Column[Int128]]():
        return None
    var value = series._data[Column[Int128]]._get(0)
    if value > Int128(Int64.max) or value < -Int128(Int64.max):
        return None
    return Column[Int64]([Int64(value)])


def _decimal_dense64[
    op: Int
](
    a: Column[Int64],
    b: Column[Int64],
    left: DataType,
    right: DataType,
    dtype: DataType,
) raises -> Optional[Series]:
    """Decimal ADD, SUB, or MUL with a result of at most 18 digits, from
    64-bit operands without nulls, in 64-bit arithmetic.
    Results are checked against their bound precision; raw physical
    operands may exceed their declared digits after with_dtype. The check
    folds into one flag, and on overflow the 128-bit path reruns to name
    the row. None when aligned operands could overflow 64-bit arithmetic."""
    var n = _length(len(a), len(b))
    var xs = a._ptr()
    var ys = b._ptr()
    var left_one = len(a) == 1
    var right_one = len(b) == 1
    var values = List[Int64](unsafe_uninit_length=n)
    var out = values.unsafe_ptr()
    var limit = Int64(precision_limit(dtype.precision()))
    var overflow = False
    comptime if op == MUL:
        # Logical decimal metadata can be attached to physical values that
        # exceed its digit count. Check the actual widened product before
        # narrowing, just as the nullable Int128 path does.
        var wide_limit = Int128(limit)
        for i in range(n):
            var product = Int128(
                xs[unsafe_offset=0 if left_one else i]
            ) * Int128(ys[unsafe_offset=0 if right_one else i])
            overflow |= product >= wide_limit or product <= -wide_limit
            out[unsafe_offset=i] = Int64(product)
    else:
        var scale = dtype.scale()
        # Digits of the operands once aligned to the result's scale.
        var aligned = (
            max(
                left.precision() - left.scale(),
                right.precision() - right.scale(),
            )
            + scale
        )
        if aligned > 18:
            return None
        var lf = Int64(pow10(scale - left.scale()))
        var rf = Int64(pow10(scale - right.scale()))
        # with_dtype may retag any physical value, beyond its declared
        # digits. Prove the actual aligned magnitudes before 64-bit math;
        # otherwise use the checked Int128 path (including its error order).
        var left_most = _largest_magnitude(a) * Int128(lf)
        var right_most = _largest_magnitude(b) * Int128(rf)
        if left_most > Int128(Int64.max) - right_most:
            return None
        for i in range(n):
            var x = xs[unsafe_offset=0 if left_one else i] * lf
            var y = ys[unsafe_offset=0 if right_one else i] * rf
            var value = x + y if op == ADD else x - y
            overflow |= value >= limit or value <= -limit
            out[unsafe_offset=i] = value
    if overflow:
        return None
    if dtype.decimal_width() == 64:
        return Series("", Column[Int64](values^)).with_dtype(dtype)
    var narrow = List[Int32](unsafe_uninit_length=n)
    for i in range(n):
        narrow[i] = Int32(values[i])
    return Series("", Column[Int32](narrow^)).with_dtype(dtype)


def _decimal_side(
    series: Series, common: Int
) raises -> Optional[Column[Int64]]:
    """One side of a decimal comparison as Int64 at scale `common`, without
    widening: a decimal64 column already at that scale, or a one-row value
    rescaled exactly. None when that is not possible."""
    var scale = series.dtype().scale()
    if series._data.isa[Column[Int64]]():
        if scale != common:
            return None
        return series._data[Column[Int64]].copy()
    if len(series) != 1 or not series._data.isa[Column[Int128]]():
        return None
    ref column = series._data[Column[Int128]]
    if not column._valid(0):
        return Column[Int64]([Int64(0)], [False])
    var value = column._get(0) * pow10(common - scale)
    if value > Int128(Int64.max) or value < Int128(Int64.min):
        return None
    return Column[Int64]([Int64(value)])


def _decimal_binary[
    op: Int
](left: Series, right: Series, mask: List[Bool]) raises -> Series:
    comptime if is_comparison(op):
        # A comparison cannot fail on an inactive row, and its results
        # there go unread: compare every row on the unmasked paths,
        # which are vectorized, rather than the masked per-row path,
        # which filter parts under an AND's mask would otherwise take.
        if len(mask) > 0:
            return _decimal_binary[op](left, right, List[Bool]())
    comptime if op == DIV:
        return _decimal_quotient(left, right)
    comptime if op == FLOORDIV or op == MOD:
        return _decimal_floor_mod[op](
            left._decimal128(), right._decimal128(), mask
        )
    # decimal32 sides, which sums and products of short decimals produce,
    # are read at 64 bits.
    if left._data.isa[Column[Int32]]() or right._data.isa[Column[Int32]]():
        return _decimal_binary[op](left._decimal64(), right._decimal64(), mask)
    var result_dtype = _decimal_result(op, left.dtype(), right.dtype())
    comptime if op == ADD or op == SUB or op == MUL:
        if (
            len(mask) == 0
            and result_dtype.decimal_width() <= 64
            and left.null_count() == 0
            and right.null_count() == 0
        ):
            var x = _decimal_side64(left)
            var y = _decimal_side64(right)
            if Bool(x) and Bool(y):
                var fast = _decimal_dense64[op](
                    x.value(),
                    y.value(),
                    left.dtype(),
                    right.dtype(),
                    result_dtype,
                )
                if fast:
                    return fast.take()
    var narrow = (
        left._data.isa[Column[Int64]]() or right._data.isa[Column[Int64]]()
    )
    comptime if op == ADD or op == SUB or op == MUL:
        # Nulls on either side are read through the combined validity
        # (`_decimal_dense`), not the per-row path below.
        if len(mask) == 0:
            var ld = left.dtype()
            var rd = right.dtype()
            if left._data.isa[Column[Int64]]():
                if right._data.isa[Column[Int64]]():
                    return _dense_decimal[op, DType.int64, DType.int64](
                        left._data[Column[Int64]],
                        right._data[Column[Int64]],
                        ld,
                        rd,
                        result_dtype,
                    )
                return _dense_decimal[op, DType.int64, DType.int128](
                    left._data[Column[Int64]],
                    right._data[Column[Int128]],
                    ld,
                    rd,
                    result_dtype,
                )
            if right._data.isa[Column[Int64]]():
                return _dense_decimal[op, DType.int128, DType.int64](
                    left._data[Column[Int128]],
                    right._data[Column[Int64]],
                    ld,
                    rd,
                    result_dtype,
                )
            return _dense_decimal[op, DType.int128, DType.int128](
                left._data[Column[Int128]],
                right._data[Column[Int128]],
                ld,
                rd,
                result_dtype,
            )
    if narrow:
        comptime if is_comparison(op):
            # decimal64 values compare at their width when both sides are
            # at one scale (a literal rescaled exactly to the column's).
            if len(mask) == 0:
                var common = max(left.dtype().scale(), right.dtype().scale())
                var x = _decimal_side(left, common)
                var y = _decimal_side(right, common)
                if Bool(x) and Bool(y):
                    return _compare_bits[op, DType.int64](x.value(), y.value())
        return _decimal_binary[op](
            left._decimal128(), right._decimal128(), mask
        )
    comptime if is_comparison(op):
        # decimal128 sides at one scale compare as stored, straight into
        # bitmaps, as decimal64 and other numbers do.
        if left.dtype().scale() == right.dtype().scale():
            return _compare_bits[op, DType.int128](
                left._data[Column[Int128]], right._data[Column[Int128]]
            )
    ref a = left._data[Column[Int128]]
    ref b = right._data[Column[Int128]]
    var n = _length(len(a), len(b))
    var valid = List[Bool](length=n, fill=False)
    comptime predicate = is_comparison(op)
    var values = List[Int128](length=0 if predicate else n, fill=0)
    var predicates = List[Bool](length=n if predicate else 0, fill=False)
    var common_scale = max(left.dtype().scale(), right.dtype().scale())
    # Per-column constants, read once instead of per row (#385).
    var left_factor = pow10(common_scale - left.dtype().scale())
    var right_factor = pow10(common_scale - right.dtype().scale())
    var limit = precision_limit(result_dtype.precision())
    var source_scale = left.dtype().scale() + right.dtype().scale()
    var rescale = pow10(max(source_scale - result_dtype.scale(), 0))
    for i in range(n):
        var ai = 0 if len(a) == 1 else i
        var bi = 0 if len(b) == 1 else i
        valid[i] = a._valid(ai) and b._valid(bi)
        if len(mask) == n and not mask[i]:
            valid[i] = False
        if not valid[i]:
            continue
        var x = a._get(ai)
        # Exact products use the original scales, without alignment.
        comptime if op != MUL:
            if left_factor != 1:
                x = _decimal_mul(x, left_factor)
        var y = b._get(bi)
        comptime if op != MUL:
            if right_factor != 1:
                y = _decimal_mul(y, right_factor)
        comptime if is_comparison(op):
            if op == GT:
                predicates[i] = x > y
            elif op == LT:
                predicates[i] = x < y
            elif op == GE:
                predicates[i] = x >= y
            elif op == LE:
                predicates[i] = x <= y
            elif op == EQ:
                predicates[i] = x == y
            else:
                predicates[i] = x != y
        elif op == ADD or op == SUB:
            values[i] = check_limit(
                x + y if op == ADD else x - y, limit, result_dtype
            )
        elif op == MUL:
            var raw = _decimal_mul(a._get(ai), b._get(bi))
            if rescale != 1:
                raw = divide_half_even(raw, rescale)
            values[i] = check_limit(raw, limit, result_dtype)
    comptime if predicate:
        return Series("", BoolColumn(predicates, valid))
    else:
        return _decimal_output(values^, valid^, result_dtype)


def _arithmetic[
    op: Int, width: Int
](left: Series, right: Series, mask: List[Bool]) raises -> Series:
    if left.dtype().is_decimal():
        return _decimal_binary[op](left, right, mask)
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if left._data.isa[Column[Scalar[D]]]():
            comptime if is_comparison(op):
                # A mask comes only from guarded when/then branches; those
                # keep the per-row path, which clears masked rows.
                if len(mask) == 0:
                    return _compare_bits[op, D](
                        left._data[Column[Scalar[D]]],
                        right._data[Column[Scalar[D]]],
                    )
            comptime if D.is_floating_point():
                return _numeric_float[op, width, D](
                    left._data[Column[Scalar[D]]],
                    right._data[Column[Scalar[D]]],
                )
            else:
                return _numeric_int[op, D](
                    left._data[Column[Scalar[D]]],
                    right._data[Column[Scalar[D]]],
                    mask,
                )
    comptime if is_comparison(op):
        if left._data.isa[BoolColumn]():
            return _compare_bools[op](
                left._data[BoolColumn], right._data[BoolColumn]
            )
        if left._data.isa[StringColumn]():
            return _compare_strings[op](
                left._data[StringColumn], right._data[StringColumn]
            )
    raise Error("Unsupported binary kernel")


def _unary_float[
    op: Int, width: Int, D: DType
](
    input: Column[Scalar[D]], decimals: Int
) raises -> Series where D.is_floating_point():
    """Float unary kernel with contiguous SIMD loads (see _numeric_float)."""
    var n = len(input)
    var valid = List[UInt8]() if len(input._bits[]) == 0 else _window_bytes(
        input._bits[], input._offset, n, n, 255
    )
    var values = List[Scalar[D]](unsafe_uninit_length=n)
    var main = n - n % width
    for start in range(0, main, width):
        _unary_block[op, width, D](input, start, decimals, valid, values)
    for start in range(main, n):
        _unary_block[op, 1, D](input, start, decimals, valid, values)
    return Series("", Column[Scalar[D]](values=values^, bits=valid^))


@always_inline
def _exp_edge[
    D: DType
](value: Scalar[D]) -> Scalar[D] where D.is_floating_point():
    # The toolchain approximation clamps NaNs to infinity and overflows
    # prematurely near the upper boundary. System libm also retains gradual
    # underflow. Ordinary finite lanes keep the existing vector kernel.
    comptime if D == DType.float32:
        return external_call["expf", Float32](value.cast[DType.float32]()).cast[
            D
        ]()
    else:
        return external_call["exp", Float64](value.cast[DType.float64]()).cast[
            D
        ]()


def _unary_block[
    op: Int, width: Int, D: DType
](
    input: Column[Scalar[D]],
    start: Int,
    decimals: Int,
    valid: List[UInt8],
    mut values: List[Scalar[D]],
    output_start: Int = 0,
) where D.is_floating_point():
    var x = input._ptr().unsafe_load[width=width](start)
    var mask = _packed_mask[width](Span(valid), output_start + start)
    var result: SIMD[D, width]
    comptime if op == NEG:
        result = -x
    elif op == ABS:
        result = abs(x)
    elif op == SQRT:
        result = sqrt(x)
    elif op == EXP:
        result = exp(x)
        comptime for lane in range(width):
            var value = x[lane]
            if mask[lane] and (
                isnan(value)
                or abs(value) > Scalar[D](80 if D == DType.float32 else 700)
            ):
                result[lane] = _exp_edge[D](value)
    elif op == LOG:
        result = SIMD[D, width](0)
        comptime for lane in range(width):
            if mask[lane]:
                result[lane] = log(x[lane])
    elif op == FLOOR:
        result = floor(x)
    elif op == CEIL:
        result = ceil(x)
    else:
        result = SIMD[D, width](0)
        comptime for lane in range(width):
            result[lane] = _round_half_away(
                x[lane].cast[DType.float64](), decimals
            ).cast[D]()
    values.unsafe_ptr().unsafe_offset(output_start + start).unsafe_store(
        mask.select(result, SIMD[D, width](0))
    )


def _unary_int[
    op: Int, D: DType
](input: Column[Scalar[D]], mask: List[Bool]) raises -> Series:
    var n = len(input)
    var valid = List[UInt8]() if len(input._bits[]) == 0 else _window_bytes(
        input._bits[], input._offset, n, n, 255
    )
    _apply_mask(valid, n, mask)
    comptime floating = op == SQRT or op == EXP or op == LOG
    var values = List[Scalar[D]](length=0 if floating else n, fill=0)
    var floats = List[Float64](length=n if floating else 0, fill=0)
    _write_unary_int[op, D](input, 0, valid, values, floats)
    comptime if floating:
        return Series("", Column[Float64](values=floats^, bits=valid^))
    else:
        return Series("", Column[Scalar[D]](values=values^, bits=valid^))


@always_inline
def _write_unary_int[
    op: Int, D: DType
](
    input: Column[Scalar[D]],
    output_start: Int,
    valid: List[UInt8],
    mut values: List[Scalar[D]],
    mut floats: List[Float64],
) raises:
    for row in range(len(input)):
        var i = output_start + row
        if len(valid) > 0 and not _bit(Span(valid), i):
            continue
        var x = input._get(row)
        comptime if op == NEG or op == ABS:
            comptime if D.is_signed():
                if op == ABS and x >= 0:
                    values[i] = x
                else:
                    if x == Scalar[D].min:
                        raise Error(
                            ("Int64" if D == DType.int64 else String(D))
                            + " "
                            + ("abs" if op == ABS else "negation")
                            + " overflow"
                        )
                    values[i] = -x
            else:
                if op == NEG and x != 0:
                    raise Error(String(D) + " negation overflow")
                values[i] = x
        elif op == SQRT:
            floats[i] = sqrt(x.cast[DType.float64]())
        elif op == EXP:
            var value = x.cast[DType.float64]()
            floats[i] = _exp_edge[DType.float64](value) if abs(
                value
            ) > 700 else exp(value)
        elif op == LOG:
            floats[i] = log(x.cast[DType.float64]())
        else:
            values[i] = x


def _chunk_unary_int[
    op: Int, D: DType
](input: Series, mask: List[Bool]) raises -> Series:
    var n = len(input)
    var valid = List[UInt8]()
    var output_start = 0
    ref chunks = input._chunked.value()[]
    for chunk in range(len(chunks.arrays)):
        ref column = chunks.arrays[chunk][Column[Scalar[D]]]
        _append_validity(
            valid, output_start, column._bits[], column._offset, len(column)
        )
        output_start += len(column)
    _apply_mask(valid, n, mask)
    comptime floating = op == SQRT or op == EXP or op == LOG
    var values = List[Scalar[D]](length=0 if floating else n, fill=0)
    var floats = List[Float64](length=n if floating else 0, fill=0)
    output_start = 0
    for chunk in range(len(chunks.arrays)):
        ref column = chunks.arrays[chunk][Column[Scalar[D]]]
        _write_unary_int[op, D](column, output_start, valid, values, floats)
        output_start += len(column)
    comptime if floating:
        return Series("", Column[Float64](values=floats^, bits=valid^))
    else:
        return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _decimal_round[
    op: Int
](input: Series, decimals: Int, mask: List[Bool]) raises -> Series:
    """ROUND (half away from zero, to `decimals` places), FLOOR or CEIL of a
    decimal column, exactly."""
    var source = input._decimal128()
    if source.is_chunked():
        source = source.rechunk()
    var places = decimals if op == ROUND else 0
    var dtype = decimal_round_type(input.dtype(), places)
    ref column = source._data[Column[Int128]]
    var n = len(column)
    var values = List[Int128](length=n, fill=0)
    var bits = _copy_validity(column._bits[], column._offset, n)
    var raw = column._ptr()
    # The stored integer holds `scale` places; `dropped` of them go.
    var dropped = input.dtype().scale() - places
    # Every 38-digit value is under half of 10^39, so it rounds to zero.
    var divisor = pow10(max(dropped, 0)) if dropped <= 38 else Int128(0)
    var unit = pow10(-places) if places < 0 and dropped <= 38 else Int128(1)
    var limit = precision_limit(dtype.precision())
    var active = fit_mask(mask, n)
    for i in range(n):
        var value = raw[unsafe_offset=i]
        if dropped > 38 or not column.is_valid(i):
            continue
        var whole: Int128
        var rest: Int128
        var magnitude = -value if value < 0 else value
        # Both fit 64 bits: one hardware division, not a 128-bit call.
        if magnitude <= Int128(Int64.max) and divisor <= Int128(Int64.max):
            var m = Int64(magnitude)
            var d = Int64(divisor)
            whole = Int128(m // d)
            rest = Int128(m % d)
        else:
            whole = magnitude // divisor
            rest = magnitude % divisor
        comptime if op == ROUND:
            whole += Int128(rest >= divisor - rest)
        elif op == FLOOR:
            whole += Int128(value < 0 and rest > 0)
        else:
            whole += Int128(value > 0 and rest > 0)
        if value < 0:
            whole = -whole
        # Rows outside the mask are never read, so they cannot fail.
        if len(active) > 0 and not active[i]:
            continue
        values[i] = check_limit(whole * unit, limit, dtype)
    return _decimal_output_bits(values^, bits^, dtype)


def _math[
    op: Int, width: Int
](input: Series, integer: Int64, mask: List[Bool]) raises -> Series:
    comptime if op == NEG or op == ABS:
        if input._data.isa[Column[Int128]]():
            return _unary_int[op, DType.int128](
                input._data[Column[Int128]], mask
            )
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if input._data.isa[Column[Scalar[D]]]():
            comptime if D.is_floating_point():
                return _unary_float[op, width, D](
                    input._data[Column[Scalar[D]]], Int(integer)
                )
            else:
                return _unary_int[op, D](input._data[Column[Scalar[D]]], mask)
    raise Error("Unsupported unary kernel")


# Transcendental functions call the platform IEEE math functions lane by lane
# because vector approximations lose accuracy near domain boundaries. sign,
# truncate, degrees and radians use vector arithmetic. Float32 computes in
# Float32; integers and decimals compute in Float64.


@always_inline
def _libm[
    double: StaticString, single: StaticString, D: DType
](value: Scalar[D]) -> Scalar[D] where D.is_floating_point():
    comptime if D == DType.float32:
        return external_call[single, Float32](value.cast[DType.float32]()).cast[
            D
        ]()
    else:
        return external_call[double, Float64](value.cast[DType.float64]()).cast[
            D
        ]()


@always_inline
def _math_value[
    op: Int, D: DType
](x: Scalar[D], base: Scalar[D]) -> Scalar[D] where D.is_floating_point():
    """One lane of a transcendental `op`; `base` is LOG_BASE's base."""
    comptime if op == LOG_BASE:
        # Use base-specific log10/log2 routines so exact powers of the base
        # retain their exact integer logarithms rather than introducing error
        # through a quotient of natural logs.
        if base == 10:
            return _libm["log10", "log10f", D](x)
        if base == 2:
            return _libm["log2", "log2f", D](x)
        return log(x) / log(base)
    elif op == LOG1P:
        return _libm["log1p", "log1pf", D](x)
    elif op == CBRT:
        return _libm["cbrt", "cbrtf", D](x)
    elif op == SIN:
        return _libm["sin", "sinf", D](x)
    elif op == COS:
        return _libm["cos", "cosf", D](x)
    elif op == TAN:
        return _libm["tan", "tanf", D](x)
    elif op == COT:
        return Scalar[D](1) / _libm["tan", "tanf", D](x)
    elif op == ARCSIN:
        return _libm["asin", "asinf", D](x)
    elif op == ARCCOS:
        return _libm["acos", "acosf", D](x)
    elif op == ARCTAN:
        return _libm["atan", "atanf", D](x)
    elif op == SINH:
        return _libm["sinh", "sinhf", D](x)
    elif op == COSH:
        return _libm["cosh", "coshf", D](x)
    elif op == TANH:
        return _libm["tanh", "tanhf", D](x)
    elif op == ARCSINH:
        return _libm["asinh", "asinhf", D](x)
    elif op == ARCCOSH:
        return _libm["acosh", "acoshf", D](x)
    else:
        return _libm["atanh", "atanhf", D](x)


def _math_block[
    op: Int, width: Int, D: DType
](
    input: Column[Scalar[D]],
    start: Int,
    base: Scalar[D],
    valid: List[UInt8],
    mut values: List[Scalar[D]],
    output_start: Int = 0,
) where D.is_floating_point():
    var x = input._ptr().unsafe_load[width=width](start)
    var mask = _packed_mask[width](Span(valid), output_start + start)
    var zero = SIMD[D, width](0)
    var result: SIMD[D, width]
    comptime if op == SIGN:
        # NaN and signed zeros are their own sign.
        result = x.gt(zero).select(
            SIMD[D, width](1), x.lt(zero).select(SIMD[D, width](-1), x)
        )
    elif op == TRUNCATE:
        result = x.lt(zero).select(ceil(x), floor(x))
    elif op == DEGREES:
        # Convert degrees/radians with one multiplication by the corresponding
        # precomputed constant, fixing the operation and rounding sequence.
        result = x * SIMD[D, width](57.29577951308232)
    elif op == RADIANS:
        result = x * SIMD[D, width](0.017453292519943295)
    else:
        result = zero
        comptime for lane in range(width):
            if mask[lane]:
                result[lane] = _math_value[op, D](x[lane], base)
    values.unsafe_ptr().unsafe_offset(output_start + start).unsafe_store(
        mask.select(result, zero)
    )


def _math_float[
    op: Int, width: Int, D: DType
](
    input: Column[Scalar[D]], base: Float64
) raises -> Series where D.is_floating_point():
    var n = len(input)
    var valid = List[UInt8]() if len(input._bits[]) == 0 else _window_bytes(
        input._bits[], input._offset, n, n, 255
    )
    var values = List[Scalar[D]](unsafe_uninit_length=n)
    var main = n - n % width
    var b = base.cast[D]()
    for start in range(0, main, width):
        _math_block[op, width, D](input, start, b, valid, values)
    for start in range(main, n):
        _math_block[op, 1, D](input, start, b, valid, values)
    return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _chunk_float[
    math: Bool, op: Int, width: Int, D: DType
](
    input: Series, base: Float64, decimals: Int = 0
) raises -> Series where D.is_floating_point():
    """Read physical windows into one owned output, without merging input."""
    var values = List[Scalar[D]](unsafe_uninit_length=len(input))
    var valid = List[UInt8]()
    var output_start = 0
    ref chunks = input._chunked.value()[]
    for chunk in range(len(chunks.arrays)):
        ref column = chunks.arrays[chunk][Column[Scalar[D]]]
        var n = len(column)
        _append_validity(valid, output_start, column._bits[], column._offset, n)
        var main = n - n % width
        for start in range(0, main, width):
            comptime if math:
                _math_block[op, width, D](
                    column, start, base.cast[D](), valid, values, output_start
                )
            else:
                _unary_block[op, width, D](
                    column, start, decimals, valid, values, output_start
                )
        for start in range(main, n):
            comptime if math:
                _math_block[op, 1, D](
                    column, start, base.cast[D](), valid, values, output_start
                )
            else:
                _unary_block[op, 1, D](
                    column, start, decimals, valid, values, output_start
                )
        output_start += n
    return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _sign_ints[D: DType](input: Column[Scalar[D]]) raises -> Series:
    """-1, 0 or 1 in the input's integer type; nulls stay null."""
    var n = len(input)
    var valid = List[Bool](length=n, fill=False)
    var values = List[Scalar[D]](length=n, fill=0)
    var x = input._ptr()
    for i in range(n):
        valid[i] = input._valid(i)
        var value = x[unsafe_offset=i]
        comptime if D.is_signed():
            values[i] = Scalar[D](1) if value > 0 else (
                Scalar[D](-1) if value < 0 else Scalar[D](0)
            )
        else:
            values[i] = Scalar[D](1) if value > 0 else Scalar[D](0)
    return Series("", Column[Scalar[D]](values^, valid))


def _chunk_sign_ints[D: DType](input: Series) raises -> Series:
    var values = List[Scalar[D]](unsafe_uninit_length=len(input))
    var valid = List[UInt8]()
    var output_start = 0
    ref chunks = input._chunked.value()[]
    for chunk in range(len(chunks.arrays)):
        ref column = chunks.arrays[chunk][Column[Scalar[D]]]
        var n = len(column)
        for row in range(n):
            var value = column._get(row)
            comptime if D.is_signed():
                values[output_start + row] = Scalar[D](1) if value > 0 else (
                    Scalar[D](-1) if value < 0 else Scalar[D](0)
                )
            else:
                values[output_start + row] = Scalar[D](
                    1
                ) if value > 0 else Scalar[D](0)
        _append_validity(valid, output_start, column._bits[], column._offset, n)
        output_start += n
    return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _decimal_sign_or_truncate(op: Int, input: Series) raises -> Series:
    """A decimal's sign (-1, 0, or 1 at its scale) or its value truncated
    toward zero, in its own type."""
    var dtype = input.dtype()
    var wide = input._decimal128()
    ref column = wide._data[Column[Int128]]
    var unit = pow10(dtype.scale())
    if op == SIGN and unit >= precision_limit(dtype.precision()):
        raise Error("sign of " + dtype.name() + " cannot be represented")
    var n = len(column)
    var valid = List[Bool](length=n, fill=False)
    var values = List[Int128](length=n, fill=0)
    for i in range(n):
        valid[i] = column._valid(i)
        var value = column._get(i)
        if op == SIGN:
            values[i] = unit if value > 0 else (
                -unit if value < 0 else Int128(0)
            )
        else:
            var kept = abs(value) // unit * unit
            values[i] = kept if value >= 0 else -kept
    var result = Series("", Column[Int128](values^, valid)).with_dtype(
        wide.dtype()
    )
    if wide.dtype() != dtype:
        return result.cast(dtype)
    return result^


def _math_fn[
    op: Int, width: Int
](input: Series, base: Float64) raises -> Series:
    var dtype = input.dtype()
    if dtype == DataType.FLOAT16:
        # Computed in Float32 and rounded once, as `_half_binary`.
        return _math_fn[op, width](input.cast(DataType.FLOAT32), base).cast(
            DataType.FLOAT16
        )
    if input.is_chunked():
        if dtype == DataType.FLOAT32:
            return _chunk_float[True, op, width, DType.float32](input, base)
        if dtype == DataType.FLOAT64:
            return _chunk_float[True, op, width, DType.float64](input, base)
        if dtype.is_integer():
            comptime if op == SIGN:
                comptime for k in range(len(NUMERIC_DTYPES)):
                    comptime D = NUMERIC_DTYPES[k]
                    comptime if not D.is_floating_point():
                        if dtype == DataType.of(D):
                            return _chunk_sign_ints[D](input)
            elif op == TRUNCATE:
                return input.copy()
            else:
                # The existing integer-to-Float64 conversion already reads
                # chunks. Retain its owned conversion buffer, without first
                # making a second contiguous copy of the integer input.
                return _math_fn[op, width](input.cast(DataType.FLOAT64), base)
        return _math_fn[op, width](input.rechunk(), base)
    comptime if op == SIGN or op == TRUNCATE:
        if dtype.is_decimal():
            return _decimal_sign_or_truncate(op, input)
        if dtype.is_integer():
            if op == TRUNCATE:
                return input.copy()
            comptime for k in range(len(NUMERIC_DTYPES)):
                comptime D = NUMERIC_DTYPES[k]
                comptime if not D.is_floating_point():
                    if input._data.isa[Column[Scalar[D]]]():
                        return _sign_ints[D](input._data[Column[Scalar[D]]])
    if input._data.isa[Column[Float32]]():
        return _math_float[op, width, DType.float32](
            input._data[Column[Float32]], base
        )
    if input._data.isa[Column[Float64]]():
        return _math_float[op, width, DType.float64](
            input._data[Column[Float64]], base
        )
    # Integers and decimals compute in Float64.
    var floats = input.cast(DataType.FLOAT64)
    return _math_float[op, width, DType.float64](
        floats._data[Column[Float64]], base
    )


def math_unary[
    width: Int
](op: Int, input: Series, base: Float64) raises -> Series:
    """An elementwise math function (`is_math`) of a numeric series; `base`
    is LOG_BASE's base. Float64 results, or Float32 for Float32 input;
    sign and truncate keep the input's type."""
    if op == LOG_BASE:
        return _math_fn[LOG_BASE, width](input, base)
    if op == LOG1P:
        return _math_fn[LOG1P, width](input, base)
    if op == SIGN:
        return _math_fn[SIGN, width](input, base)
    if op == CBRT:
        return _math_fn[CBRT, width](input, base)
    if op == TRUNCATE:
        return _math_fn[TRUNCATE, width](input, base)
    if op == SIN:
        return _math_fn[SIN, width](input, base)
    if op == COS:
        return _math_fn[COS, width](input, base)
    if op == TAN:
        return _math_fn[TAN, width](input, base)
    if op == ARCSIN:
        return _math_fn[ARCSIN, width](input, base)
    if op == ARCCOS:
        return _math_fn[ARCCOS, width](input, base)
    if op == ARCTAN:
        return _math_fn[ARCTAN, width](input, base)
    if op == SINH:
        return _math_fn[SINH, width](input, base)
    if op == COSH:
        return _math_fn[COSH, width](input, base)
    if op == TANH:
        return _math_fn[TANH, width](input, base)
    if op == ARCSINH:
        return _math_fn[ARCSINH, width](input, base)
    if op == ARCCOSH:
        return _math_fn[ARCCOSH, width](input, base)
    if op == ARCTANH:
        return _math_fn[ARCTANH, width](input, base)
    if op == COT:
        return _math_fn[COT, width](input, base)
    if op == DEGREES:
        return _math_fn[DEGREES, width](input, base)
    if op == RADIANS:
        return _math_fn[RADIANS, width](input, base)
    raise Error("Unsupported math function")


def arctan2_series(y: Series, x: Series, dtype: DataType) raises -> Series:
    """`atan2(y, x)` per row in `dtype` (Float32 or Float64); either side may
    be one row, broadcast. Null when either side is null."""
    if dtype != DataType.FLOAT32 and dtype != DataType.FLOAT64:
        # Preserve the existing conversion and failure path for private
        # callers outside this function's documented floating result types.
        var ys = y.cast(dtype).rechunk()
        var xs = x.cast(dtype).rechunk()
        return _arctan2[DType.float64](
            ys._data[Column[Float64]], xs._data[Column[Float64]]
        )
    # Identity conversion needs no materialization. Other conversions stay
    # strict, in y-before-x order, before any length check.
    var ys = _arctan2_operand(y, dtype)
    var xs = _arctan2_operand(x, dtype)
    if ys.is_chunked() or xs.is_chunked():
        if dtype == DataType.FLOAT32:
            return _chunk_arctan2[DType.float32](ys, xs)
        return _chunk_arctan2[DType.float64](ys, xs)
    if dtype == DataType.FLOAT32:
        return _arctan2[DType.float32](
            ys._data[Column[Float32]], xs._data[Column[Float32]]
        )
    return _arctan2[DType.float64](
        ys._data[Column[Float64]], xs._data[Column[Float64]]
    )


def _arctan2_operand(input: Series, dtype: DataType) raises -> Series:
    var value = input.copy() if input.dtype() == dtype else input.cast(dtype)
    if (
        value.is_chunked()
        and value._chunked.value()[].cache[].state.load() == 2
    ):
        # Reuse a published immutable cache; do not initiate or wait for one.
        return value.rechunk()
    return value^


def _chunk_arctan2[
    D: DType
](y: Series, x: Series) raises -> Series where D.is_floating_point():
    var n = _length(len(y), len(x))
    var valid = List[Bool](length=n, fill=False)
    var values = List[Scalar[D]](length=n, fill=0)
    var a = _NumericInput[D](y)
    var b = _NumericInput[D](x)
    var y_step = 0 if a.scalar else 1
    var x_step = 0 if b.scalar else 1
    var output = 0
    while output < n:
        var count = min(a.available(n - output), b.available(n - output))
        for relative in range(count):
            var row = output + relative
            var yi = a.row + relative * y_step
            var xi = b.row + relative * x_step
            valid[row] = a.column._valid(yi) and b.column._valid(xi)
            if valid[row]:
                comptime if D == DType.float32:
                    values[row] = external_call["atan2f", Float32](
                        a.column._get(yi).cast[DType.float32](),
                        b.column._get(xi).cast[DType.float32](),
                    ).cast[D]()
                else:
                    values[row] = external_call["atan2", Float64](
                        a.column._get(yi).cast[DType.float64](),
                        b.column._get(xi).cast[DType.float64](),
                    ).cast[D]()
        a.advance(count)
        b.advance(count)
        output += count
    return Series("", Column[Scalar[D]](values^, valid))


def _arctan2[
    D: DType
](
    y: Column[Scalar[D]], x: Column[Scalar[D]]
) raises -> Series where D.is_floating_point():
    var n = _length(len(y), len(x))
    var y_step = 0 if len(y) == 1 else 1
    var x_step = 0 if len(x) == 1 else 1
    var valid = List[Bool](length=n, fill=False)
    var values = List[Scalar[D]](length=n, fill=0)
    for i in range(n):
        valid[i] = y._valid(i * y_step) and x._valid(i * x_step)
        if valid[i]:
            comptime if D == DType.float32:
                values[i] = external_call["atan2f", Float32](
                    y._get(i * y_step).cast[DType.float32](),
                    x._get(i * x_step).cast[DType.float32](),
                ).cast[D]()
            else:
                values[i] = external_call["atan2", Float64](
                    y._get(i * y_step).cast[DType.float64](),
                    x._get(i * x_step).cast[DType.float64](),
                ).cast[D]()
    return Series("", Column[Scalar[D]](values^, valid))


# --- packed-bit comparisons and Kleene logic (#327) -------------------------
#
# Comparisons and Boolean logic produce Arrow-style bitmaps directly: eight
# rows per step, one output byte of values and one of validity. Validity is
# the byte-wise AND of the operands' bitmaps, read at each window's bit
# offset, so no per-row validity branch runs and nothing is packed twice.


def _window_byte(bits: Span[UInt8, _], bit: Int, empty: UInt8) -> UInt8:
    """Eight bits of a bitmap starting at bit `bit`, LSB first; `empty`
    when the bitmap is empty (no nulls). Bits past the end read as zero."""
    return _bitmap_word[DType.uint8](bits, bit, 8, empty)


def _window_bytes(
    bits: Span[UInt8, _], offset: Int, length: Int, n: Int, empty: UInt8
) -> List[UInt8]:
    """The bitmap of an n-row result aligned to row 0: a window of `length`
    rows starting at bit `offset`, or one row broadcast when length is 1."""
    var count = (n + 7) // 8
    if len(bits) == 0:
        return List[UInt8](length=count, fill=empty)
    if length == 1 and n != 1:
        var one = _bit(bits, offset)
        return List[UInt8](length=count, fill=UInt8(255) if one else UInt8(0))
    var out = List[UInt8](length=count, fill=0)
    var first = offset >> 3
    var shift = UInt8(offset & 7)
    # Bytes readable without running off the source bitmap.
    var available = len(bits) - first
    var src = bits.unsafe_ptr().unsafe_offset(first)
    var dst = out.unsafe_ptr()
    if shift == 0:
        var copied = min(count, available)
        for k in range(copied):
            dst.unsafe_offset(k)[] = src.unsafe_offset(k)[]
        return out^
    var inner = max(min(count, available - 1), 0)
    for k in range(inner):
        dst.unsafe_offset(k)[] = (src.unsafe_offset(k)[] >> shift) | (
            src.unsafe_offset(k + 1)[] << (8 - shift)
        )
    for k in range(inner, count):
        dst.unsafe_offset(k)[] = _window_byte(bits, offset + 8 * k, empty)
    return out^


@always_inline
def _compare_lanes[
    op: Int, D: DType, width: Int
](x: SIMD[D, width], y: SIMD[D, width]) -> SIMD[DType.bool, width]:
    """`x OP y` lane by lane; floats in the total order where NaN equals
    NaN and is above every number (`float_ops.ordered`)."""
    return ordered[op, D, width](x, y)


def _compare_bits[
    op: Int, D: DType
](left: Column[Scalar[D]], right: Column[Scalar[D]]) raises -> Series:
    """A numeric comparison written straight into value and validity
    bitmaps. Null rows have a zero value bit, as before."""
    var n = _length(len(left), len(right))
    var count = (n + 7) // 8
    # Neither side has a validity bitmap: the result is all valid, kept as
    # an empty bitmap (as the logical kernels expect) rather than a full one
    # every later AND would read again. A filter's comparisons spent as long
    # filling and applying all-ones bytes as comparing.
    var all_valid = len(left._bits[]) == 0 and len(right._bits[]) == 0
    var valid = List[UInt8]() if all_valid else _window_bytes(
        left._bits[], left._offset, len(left), n, UInt8(255)
    )
    if not all_valid and len(right._bits[]) > 0:
        var other = _window_bytes(
            right._bits[], right._offset, len(right), n, UInt8(255)
        )
        for k in range(count):
            valid[k] &= other[k]
    var values = List[UInt8](length=count, fill=0)
    if n == 0:
        return Series("", BoolColumn(values=values^, bits=valid^, length=0))
    var left_one = len(left) == 1
    var right_one = len(right) == 1
    var x_splat = SIMD[D, 8](left._get(0))
    var y_splat = SIMD[D, 8](right._get(0))
    var xs = left._ptr()
    var ys = right._ptr()
    var full = n // 8
    var out = values.unsafe_ptr()
    if all_valid:
        for k in range(full):
            var x = x_splat if left_one else xs.unsafe_load[width=8](8 * k)
            var y = y_splat if right_one else ys.unsafe_load[width=8](8 * k)
            out[unsafe_offset=k] = pack_bits[DType.uint8](
                _compare_lanes[op, D, 8](x, y)
            )
    else:
        for k in range(full):
            var x = x_splat if left_one else xs.unsafe_load[width=8](8 * k)
            var y = y_splat if right_one else ys.unsafe_load[width=8](8 * k)
            out[unsafe_offset=k] = (
                pack_bits[DType.uint8](_compare_lanes[op, D, 8](x, y))
                & valid[k]
            )
    if full < count:
        var byte = UInt8(0)
        for i in range(8 * full, n):
            var x = left._get(0 if left_one else i)
            var y = right._get(0 if right_one else i)
            if _compare_lanes[op, D, 1](x, y)[0]:
                byte |= UInt8(1) << UInt8(i - 8 * full)
        values[full] = byte if all_valid else byte & valid[full]
    return Series("", BoolColumn(values=values^, bits=valid^, length=n))


def _logical_bits[
    op: Int
](left: BoolColumn, right: BoolColumn) raises -> Series:
    """Kleene AND, OR and XOR on bitmaps, a byte (eight rows) at a time.

    With values v and validity m: AND is valid where both are, or where
    either is a valid false; OR where both are, or where either is a valid
    true; XOR only where both are. Value bits are cleared where the result
    is null. Without nulls on either side this is plain bitwise logic.
    """
    var n = _length(len(left), len(right))
    var count = (n + 7) // 8
    var va = _window_bytes(left._data[], left._offset, len(left), n, 0)
    var vb = _window_bytes(right._data[], right._offset, len(right), n, 0)
    var a = va.unsafe_ptr()
    var b = vb.unsafe_ptr()
    if len(left._bits[]) == 0 and len(right._bits[]) == 0:
        for k in range(count):
            comptime if op == AND:
                a.unsafe_offset(k)[] &= b.unsafe_offset(k)[]
            elif op == OR:
                a.unsafe_offset(k)[] |= b.unsafe_offset(k)[]
            else:
                a.unsafe_offset(k)[] ^= b.unsafe_offset(k)[]
        return Series(
            "",
            BoolColumn(
                values=va^, bits=List[UInt8](length=count, fill=255), length=n
            ),
        )
    var ma = _window_bytes(left._bits[], left._offset, len(left), n, 255)
    var mb = _window_bytes(right._bits[], right._offset, len(right), n, 255)
    var p = ma.unsafe_ptr()
    var q = mb.unsafe_ptr()
    for k in range(count):
        var x = a.unsafe_offset(k)[] & p.unsafe_offset(k)[]
        var y = b.unsafe_offset(k)[] & q.unsafe_offset(k)[]
        var m: UInt8
        comptime if op == AND:
            m = (
                (p.unsafe_offset(k)[] & q.unsafe_offset(k)[])
                | (p.unsafe_offset(k)[] & ~x)
                | (q.unsafe_offset(k)[] & ~y)
            )
            a.unsafe_offset(k)[] = x & y & m
        elif op == OR:
            m = (p.unsafe_offset(k)[] & q.unsafe_offset(k)[]) | x | y
            a.unsafe_offset(k)[] = (x | y) & m
        else:
            m = p.unsafe_offset(k)[] & q.unsafe_offset(k)[]
            a.unsafe_offset(k)[] = (x ^ y) & m
        p.unsafe_offset(k)[] = m
    return Series("", BoolColumn(values=va^, bits=ma^, length=n))


def _not_bits(column: BoolColumn) -> Series:
    """Kleene NOT on bitmaps: nulls stay null, value bits cleared there."""
    var n = len(column)
    var count = (n + 7) // 8
    var values = _window_bytes(column._data[], column._offset, n, n, 0)
    var valid = _window_bytes(column._bits[], column._offset, n, n, 255)
    for k in range(count):
        values[k] = ~values[k] & valid[k]
    if count > 0 and n % 8 != 0:
        values[count - 1] &= UInt8((1 << (n % 8)) - 1)
    return Series("", BoolColumn(values=values^, bits=valid^, length=n))


def _logical[op: Int](left: BoolColumn, right: BoolColumn) raises -> Series:
    """Kleene logic: a dominant operand decides even when the other is null.
    The scalar reference that _logical_bits replaced; kept for tests."""
    var n = _length(len(left), len(right))
    var values = List[Bool](length=n, fill=False)
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        var a = 0 if len(left) == 1 else i
        var b = 0 if len(right) == 1 else i
        var p = left._valid(a)
        var q = right._valid(b)
        var x = p and left._get(a)
        var y = q and right._get(b)
        comptime if op == AND:
            if (p and not x) or (q and not y):
                valid[i] = True
            elif p and q:
                valid[i] = True
                values[i] = True
        elif op == OR:
            if x or y:
                valid[i] = True
                values[i] = True
            elif p and q:
                valid[i] = True
        else:
            valid[i] = p and q
            values[i] = x != y
    return Series("", BoolColumn(values, valid))


def _fill_null_numeric[
    D: DType
](left: Column[Scalar[D]], right: Column[Scalar[D]]) raises -> Column[
    Scalar[D]
]:
    """Fill nulls in a fixed-width column through pointers: left where it
    is valid, else right (either broadcast when it holds one value), a
    bitmap only when the result can hold a null."""
    var n = _length(len(left), len(right))
    var left_scalar = len(left) == 1
    var right_scalar = len(right) == 1
    var left_nulls = left.null_count() > 0
    var right_nulls = right.null_count() > 0
    if not left_nulls and not left_scalar:
        return left.copy()
    var values = List[Scalar[D]](unsafe_uninit_length=n)
    var out = values.unsafe_ptr()
    var a = left._ptr()
    var b = right._ptr()
    var bits = List[UInt8](length=(n + 7) // 8 if right_nulls else 0, fill=0)
    var packed = bits.unsafe_ptr()
    for i in range(n):
        var x = 0 if left_scalar else i
        var y = 0 if right_scalar else i
        var keep = not left_nulls or left._valid(x)
        out[unsafe_offset=i] = a[unsafe_offset=x] if keep else b[
            unsafe_offset=y
        ]
        if right_nulls and (keep or right._valid(y)):
            packed[unsafe_offset=i >> 3] |= UInt8(1) << UInt8(i & 7)
    return Column[Scalar[D]](values=values^, bits=bits^)


def _fill_nan[
    D: DType
](left: Column[Scalar[D]], right: Column[Scalar[D]]) raises -> Series:
    var n = _length(len(left), len(right))
    var values = List[Scalar[D]](length=n, fill=0)
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        var a = 0 if len(left) == 1 else i
        var b = 0 if len(right) == 1 else i
        if left._valid(a) and isnan(left._get(a)):
            values[i] = right._get(b)
            valid[i] = right._valid(b)
        else:
            values[i] = left._get(a)
            valid[i] = left._valid(a)
    return Series("", Column[Scalar[D]](values^, valid))


def validity(series: Series) -> List[Bool]:
    if series.is_chunked():
        var result = List[Bool](capacity=len(series))
        for part in series.chunks():
            result.extend(Span(validity(part)))
        return result^
    var n = len(series)
    # Fixed-width storage, decimals' Int32/Int64/Int128 among it, is
    # matched once, not per row; without nulls every flag is set at once.
    comptime for k in range(len(FixedElements.Ts)):
        comptime E: Copyable & Deinitable = FixedElements.Ts[k]
        if series._data.isa[Column[E]]():
            ref column = series._data[Column[E]]
            if column.null_count() == 0:
                return List[Bool](length=n, fill=True)
            var flags = List[Bool](length=n, fill=False)
            var out = flags.unsafe_ptr()
            for i in range(n):
                out[unsafe_offset=i] = column._valid(i)
            return flags^
    var valid = List[Bool](capacity=n)
    if series._data.isa[BoolColumn]():
        for i in range(n):
            valid.append(series._data[BoolColumn]._valid(i))
    elif series._data.isa[ListColumn]():
        return series._data[ListColumn].validity()
    elif series._data.isa[StructColumn]():
        return series._data[StructColumn].validity()
    else:
        for i in range(n):
            valid.append(series._data[StringColumn]._valid(i))
    return valid^


def _keep_nulls[
    T: Copyable & Deinitable
](mask: List[Bool], right: Column[T]) raises -> Column[T]:
    var n = _length(len(mask), len(right))
    var values = List[T](capacity=n)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        var a = 0 if len(mask) == 1 else i
        var b = 0 if len(right) == 1 else i
        values.append(right._get(b).copy())
        valid.append(mask[a] and right._valid(b))
    return Column[T](values^, valid)


def _missing_nan_pairs[
    D: DType
](
    left: Column[Scalar[D]],
    right: Column[Scalar[D]],
    n: Int,
    mut values: List[UInt8],
) where D.is_floating_point():
    for k in range(n // 8):
        values[k] |= pack_bits[DType.uint8](
            isnan(_lanes[D, 8](left, 8 * k)) & isnan(_lanes[D, 8](right, 8 * k))
        )
    for row in range(n - n % 8, n):
        if isnan(left._get(0 if len(left) == 1 else row)) and isnan(
            right._get(0 if len(right) == 1 else row)
        ):
            values[row // 8] |= UInt8(1) << UInt8(row % 8)


def _nested_equal(left: Series, right: Series, n: Int) raises -> List[UInt8]:
    """A bit per row: whether two list or two struct values are equal, each
    element or field compared as `eq_missing` compares values. A row null
    on either side has no meaning here."""
    if left._data.isa[StructColumn]():
        ref a = left._data[StructColumn]
        ref b = right._data[StructColumn]
        var same = List[UInt8](length=(n + 7) // 8, fill=255)
        for f in range(a.field_count()):
            var fields = binary[EQ_MISSING](a.field(f), b.field(f))
            ref column = fields._data[BoolColumn]
            var bytes = _window_bytes(
                column._data[], column._offset, len(column), n, 0
            )
            for k in range(len(same)):
                same[k] &= bytes[k]
        return same^
    ref a = left._data[ListColumn]
    ref b = right._data[ListColumn]
    var same = List[UInt8](length=(n + 7) // 8, fill=0)
    var left_rows = List[Int]()
    var right_rows = List[Int]()
    for row in range(n):
        var i = 0 if len(a) == 1 else row
        var j = 0 if len(b) == 1 else row
        var count = a._physical_count(i)
        if a._valid(i) and b._valid(j) and count == b._physical_count(j):
            same[row // 8] |= UInt8(1) << UInt8(row % 8)
            for k in range(count):
                left_rows.append(a._start(i) + k)
                right_rows.append(b._start(j) + k)
    if len(left_rows) == 0:
        return same^
    var elements = binary[EQ_MISSING](
        a.child().take(left_rows), b.child().take(right_rows)
    )
    ref column = elements._data[BoolColumn]
    var at = 0
    for row in range(n):
        if same[row // 8] & (UInt8(1) << UInt8(row % 8)) == 0:
            continue
        var count = a._physical_count(0 if len(a) == 1 else row)
        for k in range(at, at + count):
            if not column._get(k):
                same[row // 8] &= ~(UInt8(1) << UInt8(row % 8))
                break
        at += count
    return same^


def _missing_compare[equal: Bool](left: Series, right: Series) raises -> Series:
    var n = _length(len(left), len(right))
    if left.dtype().is_categorical() or right.dtype().is_categorical():
        var a = left.cast(
            DataType.STRING
        ) if left.dtype().is_categorical() else left.copy()
        var b = right.cast(
            DataType.STRING
        ) if right.dtype().is_categorical() else right.copy()
        return _missing_compare[equal](a, b)
    var values: List[UInt8]
    if left.dtype() != DataType.NULL and right.dtype() != DataType.NULL:
        if left._data.isa[ListColumn]() or left._data.isa[StructColumn]():
            values = _nested_equal(left, right, n)
        else:
            var compared = binary[EQ](left, right)
            ref column = compared._data[BoolColumn]
            values = _window_bytes(column._data[], column._offset, n, n, 0)
        if left._data.isa[Column[Float32]]():
            _missing_nan_pairs[DType.float32](
                left._data[Column[Float32]],
                right._data[Column[Float32]],
                n,
                values,
            )
        elif left._data.isa[Column[Float16]]():
            _missing_nan_pairs[DType.float16](
                left._data[Column[Float16]],
                right._data[Column[Float16]],
                n,
                values,
            )
        elif left._data.isa[Column[Float64]]():
            _missing_nan_pairs[DType.float64](
                left._data[Column[Float64]],
                right._data[Column[Float64]],
                n,
                values,
            )
    else:
        values = List[UInt8](length=(n + 7) // 8, fill=0)
    var a = _validity_bytes(left, n)
    var b = _validity_bytes(right, n)
    for k in range(len(values)):
        values[k] = (values[k] & a[k] & b[k]) | (~a[k] & ~b[k])
        comptime if not equal:
            values[k] = ~values[k]
    if n % 8 != 0:
        values[len(values) - 1] &= UInt8((1 << (n % 8)) - 1)
    return Series("", BoolColumn(values=values^, bits=List[UInt8](), length=n))


def _chunk_not(input: Series) -> Series:
    var n = len(input)
    var values = List[UInt8](length=(n + 7) // 8, fill=0)
    var valid = List[UInt8](length=(n + 7) // 8, fill=0)
    var source = _BoolInput(input)
    comptime W = simd_width_of[DType.uint8]()
    var row = 0
    while row < n:
        var count = source.available(n - row)
        if row % 8 == 0 and count >= 8 * W:
            var m = source.valid_bytes[W]()
            values.unsafe_ptr().unsafe_store(
                row // 8, ~source.values_bytes[W]() & m
            )
            valid.unsafe_ptr().unsafe_store(row // 8, m)
            count = 8 * W
        else:
            count = min(count, 8 - row % 8)
            var m = source.valid(count)
            _write_bitmap_byte(values, row, ~source.values(count) & m, count)
            _write_bitmap_byte(valid, row, m, count)
        source.advance(count)
        row += count
    return Series("", BoolColumn(values=values^, bits=valid^, length=n))


@always_inline
def _bool_bitmap_result[
    op: Int, W: Int
](
    av: SIMD[DType.uint8, W],
    bv: SIMD[DType.uint8, W],
    var x: SIMD[DType.uint8, W],
    var y: SIMD[DType.uint8, W],
) -> Tuple[SIMD[DType.uint8, W], SIMD[DType.uint8, W]]:
    var m = SIMD[DType.uint8, W](0)
    var value: SIMD[DType.uint8, W]
    comptime if op == EQ_MISSING or op == NE_MISSING:
        value = (~(x ^ y) & av & bv) | (~av & ~bv)
        comptime if op == NE_MISSING:
            value = ~value
    elif op == EQ:
        m = av & bv
        value = ~(x ^ y) & m
    elif op == FILL_NULL:
        m = av | bv
        value = ((x & av) | (y & ~av)) & m
    else:
        x &= av
        y &= bv
        comptime if op == AND:
            m = (av & bv) | (av & ~x) | (bv & ~y)
            value = x & y & m
        elif op == OR:
            m = (av & bv) | x | y
            value = (x | y) & m
        elif op == LT:
            m = av & bv
            value = (~x & y) & m
        elif op == LE:
            m = av & bv
            value = (~x | y) & m
        elif op == GT:
            m = av & bv
            value = (x & ~y) & m
        elif op == GE:
            m = av & bv
            value = (x | ~y) & m
        else:
            m = av & bv
            value = (x ^ y) & m
    return (value, m)


def _chunk_bool_binary[op: Int](left: Series, right: Series) raises -> Series:
    var n = _length(len(left), len(right))
    comptime missing = op == EQ_MISSING or op == NE_MISSING
    var values = List[UInt8](length=(n + 7) // 8, fill=0)
    var valid = List[UInt8](length=0 if missing else (n + 7) // 8, fill=0)
    var a = _BoolInput(left)
    var b = _BoolInput(right)
    comptime W = simd_width_of[DType.uint8]()
    var row = 0
    while row < n:
        var count = min(a.available(n - row), b.available(n - row))
        if row % 8 == 0 and count >= 8 * W:
            var packed = _bool_bitmap_result[op, W](
                a.valid_bytes[W](),
                b.valid_bytes[W](),
                a.values_bytes[W](),
                b.values_bytes[W](),
            )
            values.unsafe_ptr().unsafe_store(row // 8, packed[0])
            comptime if not missing:
                valid.unsafe_ptr().unsafe_store(row // 8, packed[1])
            count = 8 * W
        else:
            count = min(count, 8 - row % 8)
            var packed = _bool_bitmap_result[op, 1](
                a.valid(count), b.valid(count), a.values(count), b.values(count)
            )
            _write_bitmap_byte(values, row, packed[0], count)
            comptime if not missing:
                _write_bitmap_byte(valid, row, packed[1], count)
        a.advance(count)
        b.advance(count)
        row += count
    return Series("", BoolColumn(values=values^, bits=valid^, length=n))


def _chunk_keep_bools(left: Series, right: Series) raises -> Series:
    var n = _length(len(left), len(right))
    var values = List[UInt8](length=(n + 7) // 8, fill=0)
    var valid = List[UInt8](length=(n + 7) // 8, fill=0)
    var a = _ValidityInput(left)
    var b = _BoolInput(right)
    comptime W = simd_width_of[DType.uint8]()
    var row = 0
    while row < n:
        var count = min(a.available(n - row), b.available(n - row))
        if row % 8 == 0 and count >= 8 * W:
            var m = a.valid_bytes[W]() & b.valid_bytes[W]()
            values.unsafe_ptr().unsafe_store(row // 8, b.values_bytes[W]() & m)
            valid.unsafe_ptr().unsafe_store(row // 8, m)
            count = 8 * W
        else:
            count = min(count, 8 - row % 8)
            var m = a.valid(count) & b.valid(count)
            _write_bitmap_byte(values, row, b.values(count) & m, count)
            _write_bitmap_byte(valid, row, m, count)
        a.advance(count)
        b.advance(count)
        row += count
    return Series("", BoolColumn(values=values^, bits=valid^, length=n))


@always_inline
def _predicate_byte[W: Int](flags: SIMD[DType.bool, W]) -> UInt8:
    comptime if W == 8:
        return pack_bits[DType.uint8](flags)
    else:
        comptime assert W == 1
        return UInt8(flags[0])


@always_inline
def _chunk_float_predicate_block[
    op: Int, D: DType, W: Int
](
    input: _NumericInput[D],
    relative: Int,
    row: Int,
    mut values: List[UInt8],
    mut valid: List[UInt8],
):
    var x = input.values[W](relative)
    var m = input.valid[W](relative)
    var predicate: SIMD[DType.bool, W]
    comptime if op == IS_NAN:
        predicate = isnan(x)
    elif op == IS_NOT_NAN:
        predicate = ~isnan(x)
    elif op == IS_FINITE:
        predicate = ~isnan(x) & ~isinf(x)
    else:
        predicate = isinf(x)
    _write_bitmap_byte(values, row, _predicate_byte[W](predicate & m), W)
    _write_bitmap_byte(valid, row, _predicate_byte[W](m), W)


def _chunk_float_predicate[op: Int, D: DType](input: Series) -> Series:
    var n = len(input)
    var values = List[UInt8](length=(n + 7) // 8, fill=0)
    var valid = List[UInt8](length=(n + 7) // 8, fill=0)
    var source = _NumericInput[D](input)
    var row = 0
    while row < n:
        var count = source.available(n - row)
        var relative = 0
        while relative + 8 <= count:
            _chunk_float_predicate_block[op, D, 8](
                source, relative, row + relative, values, valid
            )
            relative += 8
        while relative < count:
            _chunk_float_predicate_block[op, D, 1](
                source, relative, row + relative, values, valid
            )
            relative += 1
        source.advance(count)
        row += count
    return Series("", BoolColumn(values=values^, bits=valid^, length=n))


@always_inline
def _chunk_fill_block[
    op: Int, D: DType, W: Int
](
    a: _NumericInput[D],
    b: _NumericInput[D],
    relative: Int,
    row: Int,
    mut values: List[Scalar[D]],
    mut predicates: List[UInt8],
    mut valid: List[UInt8],
):
    var av = a.valid[W](relative)
    var bv = b.valid[W](relative)
    var x = a.values[W](relative)
    var y = b.values[W](relative)
    comptime if op == EQ_MISSING or op == NE_MISSING:
        var equal = x.eq(y)
        comptime if D.is_floating_point():
            equal |= isnan(x) & isnan(y)
        var predicate = (equal & av & bv) | (~av & ~bv)
        comptime if op == NE_MISSING:
            predicate = ~predicate
        _write_bitmap_byte(predicates, row, _predicate_byte[W](predicate), W)
    else:
        var use_left: SIMD[DType.bool, W]
        comptime if op == FILL_NULL:
            use_left = av
        else:
            comptime assert op == FILL_NAN and D.is_floating_point()
            use_left = ~(av & isnan(x))
        # Existing fill kernels retain the selected physical payload even
        # when that row is null. Do not replace it with arithmetic's zero.
        values.unsafe_ptr().unsafe_store(row, use_left.select(x, y))
        var m = use_left.select(av, bv)
        _write_bitmap_byte(valid, row, _predicate_byte[W](m), W)


def _chunk_fill_numeric[
    op: Int, D: DType
](left: Series, right: Series) raises -> Series:
    var n = _length(len(left), len(right))
    comptime predicate = op == EQ_MISSING or op == NE_MISSING
    var values = List[Scalar[D]](unsafe_uninit_length=0 if predicate else n)
    var predicates = List[UInt8](
        length=(n + 7) // 8 if predicate else 0, fill=0
    )
    var valid = List[UInt8](length=0 if predicate else (n + 7) // 8, fill=0)
    var a = _NumericInput[D](left)
    var b = _NumericInput[D](right)
    var row = 0
    while row < n:
        var count = min(a.available(n - row), b.available(n - row))
        var relative = 0
        while relative + 8 <= count:
            _chunk_fill_block[op, D, 8](
                a, b, relative, row + relative, values, predicates, valid
            )
            relative += 8
        while relative < count:
            _chunk_fill_block[op, D, 1](
                a, b, relative, row + relative, values, predicates, valid
            )
            relative += 1
        a.advance(count)
        b.advance(count)
        row += count
    comptime if predicate:
        return Series("", BoolColumn(values=predicates^, bits=valid^, length=n))
    else:
        return Series("", Column[Scalar[D]](values=values^, bits=valid^))


@always_inline
def _chunk_keep_numeric_block[
    D: DType, W: Int
](
    left: _ValidityInput,
    right: _NumericInput[D],
    relative: Int,
    row: Int,
    mut values: List[Scalar[D]],
    mut valid: List[UInt8],
):
    values.unsafe_ptr().unsafe_store(row, right.values[W](relative))
    var m = left.valid(W, relative) & _predicate_byte[W](
        right.valid[W](relative)
    )
    _write_bitmap_byte(valid, row, m, W)


def _chunk_keep_numeric[D: DType](left: Series, right: Series) raises -> Series:
    var n = _length(len(left), len(right))
    var values = List[Scalar[D]](unsafe_uninit_length=n)
    var valid = List[UInt8](length=(n + 7) // 8, fill=0)
    var a = _ValidityInput(left)
    var b = _NumericInput[D](right)
    var row = 0
    while row < n:
        var count = min(a.available(n - row), b.available(n - row))
        var relative = 0
        while relative + 8 <= count:
            _chunk_keep_numeric_block[D, 8](
                a, b, relative, row + relative, values, valid
            )
            relative += 8
        while relative < count:
            _chunk_keep_numeric_block[D, 1](
                a, b, relative, row + relative, values, valid
            )
            relative += 1
        a.advance(count)
        b.advance(count)
        row += count
    return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _numeric_operand_bits[D: DType](input: Series, n: Int) -> List[UInt8]:
    if input.is_chunked() and len(input) == 1:
        var scalar = _NumericInput[D](input)
        if len(scalar.column._bits[]) == 0:
            return List[UInt8]()
        return List[UInt8](
            length=(n + 7) // 8,
            fill=UInt8(255) if scalar.column._valid(0) else UInt8(0),
        )
    if not input.is_chunked():
        ref column = input._data[Column[Scalar[D]]]
        if len(column._bits[]) == 0:
            return List[UInt8]()
        return _window_bytes(
            column._bits[], column._offset, len(column), n, 255
        )
    var bits = List[UInt8]()
    var length = 0
    ref chunks = input._chunked.value()[]
    for chunk in range(len(chunks.arrays)):
        ref column = chunks.arrays[chunk][Column[Scalar[D]]]
        _append_validity(
            bits, length, column._bits[], column._offset, len(column)
        )
        length += len(column)
    return bits^


def _joined_numeric_bits[
    D: DType
](left: Series, right: Series, n: Int) -> List[UInt8]:
    var a = _numeric_operand_bits[D](left, n)
    var b = _numeric_operand_bits[D](right, n)
    if len(a) == 0:
        return b^
    if len(b) == 0:
        return a^
    for k in range(len(a)):
        a[k] &= b[k]
    return a^


@always_inline
def _chunk_binary_block[
    op: Int, D: DType, W: Int
](
    left: _NumericInput[D],
    right: _NumericInput[D],
    relative: Int,
    output: Int,
    n: Int,
    mut valid: List[UInt8],
    mut values: List[Scalar[D]],
    mut floats: List[Float64],
    mut predicates: List[UInt8],
) raises:
    comptime if is_comparison(op):
        var result = _compare_lanes[op, D, W](
            left.values[W](relative), right.values[W](relative)
        ) & _packed_mask[W](Span(valid), output)
        comptime if W == 8:
            predicates[output // 8] = pack_bits[DType.uint8](result)
        else:
            comptime assert W == 1
            predicates[output // 8] |= UInt8(result[0]) << UInt8(output % 8)
    elif D.is_floating_point():
        var x = left.values[W](relative)
        var y = right.values[W](relative)
        var result: SIMD[D, W]
        comptime if op == ADD or op == SUB or op == MUL or op == DIV:
            result = arithmetic[D, W](op, x, y)
        else:
            result = SIMD[D, W](0)
            comptime for lane in range(W):
                result[lane] = _float_scalar[op, D](x[lane], y[lane])
        values.unsafe_ptr().unsafe_store(
            output,
            _packed_mask[W](Span(valid), output).select(result, SIMD[D, W](0)),
        )
    elif W > 1:
        # Preserve the existing checked widening kernel for narrow signed
        # arithmetic, including scalar rechecks of observed overflow lanes.
        comptime L = DType.int32 if size_of[Scalar[D]]() <= 2 else DType.int64
        var x = left.values[W](relative).cast[L]()
        var y = right.values[W](relative).cast[L]()
        if len(valid) != 0:
            var active = _packed_mask[W](Span(valid), output)
            x = active.select(x, SIMD[L, W](0))
            y = active.select(y, SIMD[L, W](0))
        var result = _lane_op[op, L, W](x, y)
        if (
            result.lt(SIMD[L, W](Scalar[L](Scalar[D].min)))
            | result.gt(SIMD[L, W](Scalar[L](Scalar[D].max)))
        ).reduce_or():
            for lane in range(W):
                if len(valid) == 0 or _bit(Span(valid), output + lane):
                    _ = _int_binary[op, D](
                        left.values[1](relative + lane)[0],
                        right.values[1](relative + lane)[0],
                    )
        values.unsafe_ptr().unsafe_store(output, result.cast[D]())
    else:
        if len(valid) != 0 and not _bit(Span(valid), output):
            comptime if op == DIV:
                floats[output] = 0
            else:
                values[output] = 0
            return
        var x = left.values[1](relative)[0]
        var y = right.values[1](relative)[0]
        comptime if op == ADD or op == SUB or op == MUL or op == POW:
            values[output] = _int_binary[op, D](x, y)
        elif op == DIV:
            floats[output] = x.cast[DType.float64]() / y.cast[DType.float64]()
        elif op == FLOORDIV or op == MOD:
            if y == 0:
                values[output] = 0
                _clear_validity(valid, n, output)
            else:
                values[output] = _int_binary[op, D](x, y)
        elif op == CLIP_LOW:
            values[output] = max(x, y)
        else:
            values[output] = min(x, y)


def _chunk_binary_walk[
    op: Int, D: DType, W: Int
](
    left: Series,
    right: Series,
    n: Int,
    mut valid: List[UInt8],
    mut values: List[Scalar[D]],
    mut floats: List[Float64],
    mut predicates: List[UInt8],
) raises:
    var a = _NumericInput[D](left)
    var b = _NumericInput[D](right)
    var output = 0
    while output < n:
        var count = min(a.available(n - output), b.available(n - output))
        var relative = 0
        comptime if is_comparison(op):
            while relative < count and (output + relative) % 8 != 0:
                _chunk_binary_block[op, D, 1](
                    a,
                    b,
                    relative,
                    output + relative,
                    n,
                    valid,
                    values,
                    floats,
                    predicates,
                )
                relative += 1
        while relative + W <= count:
            _chunk_binary_block[op, D, W](
                a,
                b,
                relative,
                output + relative,
                n,
                valid,
                values,
                floats,
                predicates,
            )
            relative += W
        while relative < count:
            _chunk_binary_block[op, D, 1](
                a,
                b,
                relative,
                output + relative,
                n,
                valid,
                values,
                floats,
                predicates,
            )
            relative += 1
        a.advance(count)
        b.advance(count)
        output += count


def _chunk_numeric_binary[
    op: Int, width: Int, D: DType
](left: Series, right: Series, mask: List[Bool]) raises -> Series:
    var n = _length(len(left), len(right))
    var dense_narrow = False
    comptime narrow = (op == ADD or op == SUB or op == MUL) and (
        D == DType.int8 or D == DType.int16 or D == DType.int32
    )
    comptime if narrow:
        dense_narrow = (
            len(mask) == 0
            and n > 0
            and left.null_count() == 0
            and right.null_count() == 0
        )
    var valid = List[UInt8]()
    if not dense_narrow:
        valid = _joined_numeric_bits[D](left, right, n)
        comptime if not D.is_floating_point():
            _apply_mask(valid, n, mask)
    comptime predicate = is_comparison(op)
    comptime floating = not D.is_floating_point() and op == DIV
    var count = 0 if predicate or floating else n
    var values = List[Scalar[D]](unsafe_uninit_length=count)
    var floats = List[Float64](unsafe_uninit_length=n if floating else 0)
    var predicates = List[UInt8](
        length=(n + 7) // 8 if predicate else 0, fill=0
    )
    if n > 0:
        comptime if predicate:
            _chunk_binary_walk[op, D, 8](
                left, right, n, valid, values, floats, predicates
            )
        elif D.is_floating_point():
            _chunk_binary_walk[op, D, width](
                left, right, n, valid, values, floats, predicates
            )
        elif narrow:
            if dense_narrow:
                _chunk_binary_walk[op, D, 16](
                    left, right, n, valid, values, floats, predicates
                )
            else:
                comptime L = DType.int32 if size_of[
                    Scalar[D]
                ]() <= 2 else DType.int64
                _chunk_binary_walk[op, D, simd_width_of[L]()](
                    left, right, n, valid, values, floats, predicates
                )
        else:
            _chunk_binary_walk[op, D, 1](
                left, right, n, valid, values, floats, predicates
            )
    comptime if predicate:
        return Series("", BoolColumn(values=predicates^, bits=valid^, length=n))
    elif floating:
        return Series("", Column[Float64](values=floats^, bits=valid^))
    else:
        return Series("", Column[Scalar[D]](values=values^, bits=valid^))


def _comparison_storage[boolean: Bool](input: Series) -> Bool:
    """Check physical windows before taking comparison-only shortcuts.

    Private constructors can combine unlike storage under one dtype tag.
    Published caches have already merged those windows; inspect the actual
    cached storage without scanning chunks or materializing a new cache.
    """
    if input.is_chunked():
        ref chunks = input._chunked.value()[]
        if chunks.cache[].state.load() == 2:
            comptime if boolean:
                return chunks.cache[].merged.value().isa[BoolColumn]()
            else:
                return chunks.cache[].merged.value().isa[StringColumn]()
        for array in chunks.arrays:
            comptime if boolean:
                if not array.isa[BoolColumn]():
                    return False
            else:
                if not array.isa[StringColumn]():
                    return False
        return True
    comptime if boolean:
        return input._data.isa[BoolColumn]()
    else:
        return input._data.isa[StringColumn]()


@no_inline
def _chunk_bool_comparison[
    op: Int
](left: Series, right: Series) raises -> Series:
    """Keep chunk-only owned setup outside the contiguous dispatch frame."""
    var a = left.copy()
    var b = right.copy()
    if left.is_chunked() and left._chunked.value()[].cache[].state.load() == 2:
        a = left.rechunk()
    if (
        right.is_chunked()
        and right._chunked.value()[].cache[].state.load() == 2
    ):
        b = right.rechunk()
    return _chunk_bool_binary[op](a, b)


def _half_binary[
    op: Int, width: Int
](left: Series, right: Series, mask: List[Bool]) raises -> Series:
    """Arithmetic on two Float16 operands. Float16 is a storage format:
    x86 has no half-precision arithmetic, and an operation that rounded to
    11 significant bits at each step would lose most of an intermediate's
    digits. Each operation therefore computes in Float32 and rounds its
    result to Float16. Float32 carries 24 significant bits, at least twice
    Float16's 11 plus 2, so for + - * / (and sqrt) rounding to Float32 and
    then to Float16 gives the same value as rounding the exact answer once:
    the result is the correctly rounded Float16 answer. Values beyond 65504
    become infinity on the way back, as IEEE rounding does."""
    return binary[op, width](
        left.cast(DataType.FLOAT32), right.cast(DataType.FLOAT32), mask
    ).cast(DataType.FLOAT16)


def binary[
    op: Int, width: Int = 4
](
    left: Series, right: Series, mask: List[Bool] = List[Bool]()
) raises -> Series:
    comptime if SHARED_ENGINE and width == 8:
        comptime for i in range(len(_ARITHMETIC_OPS)):
            comptime if op == _ARITHMETIC_OPS[i]:
                var address = external_call["dataframe_native_arithmetic", Int](
                    Int(op)
                )
                return Pointer(to=address).unsafe_bitcast[_BinaryKernel]()[](
                    left, right, mask
                )
    comptime if SHARED_ENGINE and width == 8:
        comptime for i in range(len(_COMPARISONS_OPS)):
            comptime if op == _COMPARISONS_OPS[i]:
                var address = external_call[
                    "dataframe_native_comparisons", Int
                ](Int(op))
                return Pointer(to=address).unsafe_bitcast[_BinaryKernel]()[](
                    left, right, mask
                )
    return _impl_binary[op, width](left, right, mask)


def _impl_binary[
    op: Int, width: Int = 4
](
    left: Series, right: Series, mask: List[Bool] = List[Bool]()
) raises -> Series:
    comptime if op == ADD or op == SUB or op == MUL or op == DIV or op == FLOORDIV or op == MOD or op == POW:
        if (
            left.dtype() == DataType.FLOAT16
            and right.dtype() == DataType.FLOAT16
        ):
            return _half_binary[op, width](left, right, mask)
    comptime if op == FILL_NULL:
        if left.dtype().is_nested():
            return _fill_null_nested(left, right)
    if left.is_chunked() or right.is_chunked():
        comptime if op == NE or op == LT or op == LE or op == GT or op == GE:
            if (
                left.dtype() == DataType.BOOL
                and right.dtype() == DataType.BOOL
                and _comparison_storage[True](left)
                and _comparison_storage[True](right)
            ):
                return _chunk_bool_comparison[op](left, right)
        # These non-raising operations retain the contiguous kernels'
        # observation-mask behavior: their outputs do not apply that mask.
        comptime if is_logical(
            op
        ) or op == EQ or op == FILL_NULL or op == EQ_MISSING or op == NE_MISSING:
            if left.dtype() == DataType.BOOL and right.dtype() == DataType.BOOL:
                comptime if op == EQ:
                    # Private Storage constructors can carry a Bool tag over
                    # other storage. Keep their existing physical dispatch.
                    if _has_physical_storage[BoolColumn](
                        left
                    ) and _has_physical_storage[BoolColumn](right):
                        # A published cache is already contiguous. Reuse each
                        # ready operand without creating or waiting for one.
                        var a = left.copy()
                        var b = right.copy()
                        if (
                            left.is_chunked()
                            and left._chunked.value()[].cache[].state.load()
                            == 2
                        ):
                            a = left.rechunk()
                        if (
                            right.is_chunked()
                            and right._chunked.value()[].cache[].state.load()
                            == 2
                        ):
                            b = right.rechunk()
                        return _chunk_bool_binary[EQ](a, b)
                else:
                    return _chunk_bool_binary[op](left, right)
        comptime if op == KEEP_NULLS:
            if right.dtype() == DataType.BOOL:
                return _chunk_keep_bools(left, right)
            comptime for k in range(len(NUMERIC_DTYPES)):
                comptime D = NUMERIC_DTYPES[k]
                if right.dtype() == DataType.of(D):
                    return _chunk_keep_numeric[D](left, right)
        comptime if op == FILL_NULL or op == FILL_NAN or op == EQ_MISSING or op == NE_MISSING:
            if left.dtype() == right.dtype():
                comptime for k in range(len(NUMERIC_DTYPES)):
                    comptime D = NUMERIC_DTYPES[k]
                    comptime if op != FILL_NAN or D.is_floating_point():
                        if left.dtype() == DataType.of(D):
                            return _chunk_fill_numeric[op, D](left, right)
        comptime if is_comparison(
            op
        ) or op == ADD or op == SUB or op == MUL or op == DIV or op == FLOORDIV or op == MOD or op == POW or op == CLIP_LOW or op == CLIP_HIGH:
            if left.dtype() == right.dtype():
                comptime for k in range(len(NUMERIC_DTYPES)):
                    comptime D = NUMERIC_DTYPES[k]
                    if left.dtype() == DataType.of(D):
                        return _chunk_numeric_binary[op, width, D](
                            left, right, mask
                        )
        comptime if is_comparison(op):
            if (
                left.dtype() == DataType.STRING
                and right.dtype() == DataType.STRING
                and _comparison_storage[False](left)
                and _comparison_storage[False](right)
            ):
                return compare_chunked_strings[op](left, right)
        return binary[op, width](left.rechunk(), right.rechunk(), mask)
    comptime if op == EQ_MISSING or op == NE_MISSING:
        return _missing_compare[op == EQ_MISSING](left, right)
    comptime if op == EQ or op == NE:
        if left.dtype().is_nested():
            # Equal by value, and null where either row is.
            var compared = _missing_compare[op == EQ](left, right)
            return Series(
                "",
                _keep_nulls_bits(
                    right, _keep_nulls_bits(left, compared._data[BoolColumn])
                ),
            )
    comptime if op == FILL_NULL:
        if left.dtype().is_decimal() and right.dtype().is_decimal():
            # Left where valid, else right, at the operands' common type
            # and storage width.
            var pair = _decimal_pair(left, right)
            ref a = pair[0]
            ref b = pair[1]
            if a._data.isa[Column[Int128]]():
                return Series(
                    "",
                    _fill_null_numeric(
                        a._data[Column[Int128]], b._data[Column[Int128]]
                    ),
                ).with_dtype(a.dtype())
            if a._data.isa[Column[Int64]]():
                return Series(
                    "",
                    _fill_null_numeric(
                        a._data[Column[Int64]], b._data[Column[Int64]]
                    ),
                ).with_dtype(a.dtype())
            return Series(
                "",
                _fill_null_numeric(
                    a._data[Column[Int32]], b._data[Column[Int32]]
                ),
            ).with_dtype(a.dtype())
    # decimal64 operands go to the decimal kernels at their width, which
    # widen what they do not cover; decimal32 operands are widened to 64
    # bits here, where the typed compares and dense arithmetic apply.
    if (left.dtype().is_decimal() and left.dtype().decimal_width() == 32) or (
        right.dtype().is_decimal() and right.dtype().decimal_width() == 32
    ):
        return binary[op, width](left._decimal64(), right._decimal64(), mask)
    comptime if is_logical(op):
        return _logical_bits[op](
            left._data[BoolColumn], right._data[BoolColumn]
        )
    elif op == FILL_NAN:
        if left._data.isa[Column[Float32]]():
            return _fill_nan(
                left._data[Column[Float32]], right._data[Column[Float32]]
            )
        if left._data.isa[Column[Float16]]():
            return _fill_nan(
                left._data[Column[Float16]], right._data[Column[Float16]]
            )
        return _fill_nan(
            left._data[Column[Float64]], right._data[Column[Float64]]
        )
    elif op == FILL_NULL:
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            if left._data.isa[Column[Scalar[D]]]():
                return Series(
                    "",
                    _fill_null_numeric(
                        left._data[Column[Scalar[D]]],
                        right._data[Column[Scalar[D]]],
                    ),
                )
        if left._data.isa[BoolColumn]():
            return Series(
                "",
                _fill_null_bools(
                    left._data[BoolColumn], right._data[BoolColumn]
                ),
            )
        ref a = left._data[StringColumn]
        ref b = right._data[StringColumn]
        var n = _length(len(a), len(b))
        var out = StringBuilder(n)
        for i in range(n):
            var x = 0 if len(a) == 1 else i
            if a._valid(x):
                out._append_row(a, x)
            else:
                out._append_row(b, 0 if len(b) == 1 else i)
        return Series("", out^.finish())
    elif op == KEEP_NULLS:
        if right._data.isa[BoolColumn]() and (
            len(left) == 1 or len(right) == 1 or len(left) == len(right)
        ):
            return Series("", _keep_nulls_bits(left, right._data[BoolColumn]))
        var mask = validity(left)
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            if right._data.isa[Column[Scalar[D]]]():
                return Series(
                    "", _keep_nulls(mask, right._data[Column[Scalar[D]]])
                )
        if right._data.isa[BoolColumn]():
            return Series("", _keep_nulls_bools(mask, right._data[BoolColumn]))
        ref column = right._data[StringColumn]
        var n = _length(len(mask), len(column))
        var out = StringBuilder(n)
        for i in range(n):
            var b = 0 if len(column) == 1 else i
            if mask[0 if len(mask) == 1 else i]:
                out._append_row(column, b)
            else:
                out.append_null()
        return Series("", out^.finish())
    else:
        return _arithmetic[op, width](left, right, mask)


def _float_predicate[
    op: Int, D: DType
](input: Column[Scalar[D]]) raises -> Series:
    var n = len(input)
    var values = List[Bool](length=n, fill=False)
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        valid[i] = input._valid(i)
        if valid[i]:
            var x = input._get(i)
            comptime if op == IS_NAN:
                values[i] = isnan(x)
            elif op == IS_NOT_NAN:
                values[i] = not isnan(x)
            elif op == IS_FINITE:
                values[i] = not isnan(x) and not isinf(x)
            else:
                values[i] = isinf(x)
    return Series("", BoolColumn(values, valid))


def unary[
    op: Int, width: Int = 4
](
    input: Series, integer: Int64, mask: List[Bool] = List[Bool]()
) raises -> Series:
    comptime if SHARED_ENGINE and width == 8:
        comptime for i in range(len(_UNARY_OPS)):
            comptime if op == _UNARY_OPS[i]:
                var address = external_call["dataframe_native_unary", Int](
                    Int(op)
                )
                return Pointer(to=address).unsafe_bitcast[_UnaryKernel]()[](
                    input, integer, mask
                )
    return _impl_unary[op, width](input, integer, mask)


def _impl_unary[
    op: Int, width: Int = 4
](
    input: Series, integer: Int64, mask: List[Bool] = List[Bool]()
) raises -> Series:
    comptime if op == IS_NULL or op == IS_NOT_NULL:
        return _null_test[op == IS_NOT_NULL](input)
    comptime if op != NOT and not (op >= IS_NAN and op <= IS_INFINITE):
        if input.dtype() == DataType.FLOAT16:
            # Computed in Float32 and rounded once, as `_half_binary`.
            return unary[op, width](
                input.cast(DataType.FLOAT32), integer, mask
            ).cast(DataType.FLOAT16)
    if input.is_chunked():
        comptime if op == NOT:
            if input.dtype() == DataType.BOOL:
                return _chunk_not(input)
        elif op >= IS_NAN and op <= IS_INFINITE:
            if input.dtype() == DataType.FLOAT32:
                return _chunk_float_predicate[op, DType.float32](input)
            if input.dtype() == DataType.FLOAT64:
                return _chunk_float_predicate[op, DType.float64](input)
        comptime if op != NOT and not (op >= IS_NAN and op <= IS_INFINITE):
            if input.dtype() == DataType.FLOAT32:
                return _chunk_float[False, op, width, DType.float32](
                    input, 0, Int(integer)
                )
            if input.dtype() == DataType.FLOAT64:
                return _chunk_float[False, op, width, DType.float64](
                    input, 0, Int(integer)
                )
        comptime if op != NOT and not (op >= IS_NAN and op <= IS_INFINITE):
            if input.dtype().is_integer():
                comptime for k in range(len(NUMERIC_DTYPES)):
                    comptime D = NUMERIC_DTYPES[k]
                    comptime if not D.is_floating_point():
                        if input.dtype() == DataType.of(D):
                            return _chunk_unary_int[op, D](input, mask)
        return unary[op, width](input.rechunk(), integer, mask)
    comptime if op == NEG or op == ABS:
        if input.dtype().is_decimal():
            return _math[op, width](input, integer, mask).with_dtype(
                input.dtype()
            )
    elif op == ROUND or op == FLOOR or op == CEIL:
        if input.dtype().is_decimal():
            return _decimal_round[op](input, Int(integer), mask)
    else:
        if input.dtype().is_decimal() and input.dtype().decimal_width() != 128:
            return unary[op, width](input._decimal128(), integer, mask)
    comptime if op == NOT:
        return _not_bits(input._data[BoolColumn])
    elif op >= IS_NAN and op <= IS_INFINITE:
        if input._data.isa[Column[Float32]]():
            return _float_predicate[op](input._data[Column[Float32]])
        if input._data.isa[Column[Float16]]():
            return _float_predicate[op](input._data[Column[Float16]])
        return _float_predicate[op](input._data[Column[Float64]])
    else:
        return _math[op, width](input, integer, mask)


def _choose[
    T: Copyable & Deinitable
](selected: List[Bool], then: Column[T], other: Column[T]) raises -> Column[T]:
    var n = len(selected)
    var values = List[T](capacity=n)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        if selected[i]:
            var a = 0 if len(then) == 1 else i
            values.append(then._get(a).copy())
            valid.append(then._valid(a))
        else:
            var b = 0 if len(other) == 1 else i
            values.append(other._get(b).copy())
            valid.append(other._valid(b))
    return Column[T](values^, valid)


def _choose_numeric[
    D: DType
](
    selected: List[Bool], then: Column[Scalar[D]], other: Column[Scalar[D]]
) raises -> Column[Scalar[D]]:
    """`_choose` for a numeric type: a SIMD select over the selection bytes,
    either branch broadcast when it holds one value, and a validity bitmap only
    when a branch has nulls. A SIMD select picks 16 values per instruction with
    no branch, where a per-element choice branches on every row."""
    comptime width = 16
    var n = len(selected)
    var values = List[Scalar[D]](unsafe_uninit_length=n)
    var out = values.unsafe_ptr()
    var flags = selected.unsafe_ptr().unsafe_bitcast[UInt8]()
    var then_values = then._ptr()
    var other_values = other._ptr()
    var then_scalar = len(then) == 1
    var other_scalar = len(other) == 1
    var then_fill = SIMD[D, width](then_values[unsafe_offset=0]) if len(
        then
    ) > 0 else SIMD[D, width](0)
    var other_fill = SIMD[D, width](other_values[unsafe_offset=0]) if len(
        other
    ) > 0 else SIMD[D, width](0)
    var i = 0
    while i + width <= n:
        var take = (
            flags.unsafe_offset(i)
            .unsafe_load[width=width]()
            .ne(SIMD[DType.uint8, width](0))
        )
        var a = then_fill if then_scalar else then_values.unsafe_offset(
            i
        ).unsafe_load[width=width]()
        var b = other_fill if other_scalar else other_values.unsafe_offset(
            i
        ).unsafe_load[width=width]()
        out.unsafe_offset(i).unsafe_store[width=width](take.select(a, b))
        i += width
    while i < n:
        if flags[unsafe_offset=i] != 0:
            out[unsafe_offset=i] = then_values[
                unsafe_offset=0 if then_scalar else i
            ]
        else:
            out[unsafe_offset=i] = other_values[
                unsafe_offset=0 if other_scalar else i
            ]
        i += 1
    var then_nulls = then.null_count() > 0
    var other_nulls = other.null_count() > 0
    if not then_nulls and not other_nulls:
        return Column[Scalar[D]](values^)
    var bits = List[UInt8](length=(n + 7) // 8, fill=0)
    var packed = bits.unsafe_ptr()
    for row in range(n):
        var valid: Bool
        if flags[unsafe_offset=row] != 0:
            valid = not then_nulls or then._valid(0 if then_scalar else row)
        else:
            valid = not other_nulls or other._valid(0 if other_scalar else row)
        if valid:
            packed[unsafe_offset=row >> 3] |= UInt8(1) << UInt8(row & 7)
    return Column[Scalar[D]](values=values^, bits=bits^)


def _decimal_pair(left: Series, right: Series) raises -> Tuple[Series, Series]:
    """Two decimal inputs cast to their common type (`common_decimal`), so
    one typed loop can take a value from either."""
    if left.dtype() == right.dtype():
        return (left.copy(), right.copy())
    var target = common_decimal(left.dtype(), right.dtype())
    return (left.cast(target), right.cast(target))


@always_inline
def _write_chunk_choice[
    D: DType, W: Int
](
    selected: List[Bool],
    then: _NumericInput[D],
    other: _NumericInput[D],
    relative: Int,
    output: Int,
    mut values: List[Scalar[D]],
    mut bits: List[UInt8],
):
    var take = _mask[W](selected, output)
    values.unsafe_ptr().unsafe_store(
        output, take.select(then.values[W](relative), other.values[W](relative))
    )
    if len(bits) != 0:
        var valid = take.select(
            then.valid[W](relative), other.valid[W](relative)
        )
        # Segments can start at any bit. Each output row is written once;
        # preserve the neighboring rows when a segment splits a byte.
        comptime for lane in range(W):
            var row = output + lane
            bits[row // 8] |= UInt8(valid[lane]) << UInt8(row % 8)


def _choose_chunked_numeric[
    D: DType
](selected: List[Bool], then: Series, other: Series) raises -> Series:
    var n = len(selected)
    if n == 0:
        return Series("", Column[Scalar[D]](List[Scalar[D]]()))
    if (len(then) != 1 and len(then) < n) or (
        len(other) != 1 and len(other) < n
    ):
        raise Error("Incompatible expression lengths")
    var a = _NumericInput[D](then)
    var b = _NumericInput[D](other)
    var values = List[Scalar[D]](unsafe_uninit_length=n)
    var nullable = then.null_count() > 0 or other.null_count() > 0
    var bits = List[UInt8](length=(n + 7) // 8 if nullable else 0, fill=0)
    var output = 0
    while output < n:
        var count = min(a.available(n - output), b.available(n - output))
        var relative = 0
        while relative + 16 <= count:
            _write_chunk_choice[D, 16](
                selected, a, b, relative, output + relative, values, bits
            )
            relative += 16
        while relative < count:
            _write_chunk_choice[D, 1](
                selected, a, b, relative, output + relative, values, bits
            )
            relative += 1
        a.advance(count)
        b.advance(count)
        output += count
    return Series("", Column[Scalar[D]](values=values^, bits=bits^))


@no_inline
def _choice_bool_host(column: BoolColumn) -> Bool:
    if not column._data.on_host() or not column._bits.on_host():
        return False
    var offset = column._offset
    var count = len(column)
    if offset < 0 or count < 0:
        return False
    # Compute ceil((offset + count) / 8) without overflowing the sum.
    var required = offset // 8 + count // 8 + (offset % 8 + count % 8 + 7) // 8
    return required <= len(column._data[]) and (
        len(column._bits[]) == 0 or required <= len(column._bits[])
    )


@no_inline
def _choice_string_host(column: StringColumn, cold_chunk: Bool) -> Bool:
    # Cold merges prepare all codes before observation. A flat or published
    # column's codes are not read by the existing row-choice kernel.
    if cold_chunk and column._codes:
        return False
    var offset = column._offset
    var count = len(column)
    if offset < 0 or count < 0:
        return False
    if column._is_view_storage():
        var storage = column._view_storage_unchecked()
        if column._bits.ptr() != storage._bits.ptr():
            return False
        if not storage._views.on_host() or not storage._bits.on_host():
            return False
        for buffer in storage._buffers[]:
            if not buffer.on_host():
                return False
        var rows = len(storage)
        var descriptors = len(storage._views[])
        if offset > rows or count > rows - offset:
            return False
        if offset > descriptors or count > descriptors - offset:
            return False
        var end = offset + count
        if len(storage._bits[]) != 0 and (
            end // 8 + Int(end % 8 != 0) > len(storage._bits[])
        ):
            return False
        for row in range(offset, end):
            var view = storage._view_unchecked(row)
            if not view.is_inline():
                var index = Int(view.buffer_index)
                if index >= len(storage._buffers[]):
                    return False
                var available = len(storage._buffers[][index])
                var length = Int(view.length)
                if length > available or Int(view.offset) > available - length:
                    return False
    else:
        if (
            not column._bytes.on_host()
            or not column._offsets.on_host()
            or not column._bits.on_host()
        ):
            return False
        var entries = len(column._offsets[])
        if entries == 0 or offset > entries - 1:
            return False
        if count > entries - 1 - offset:
            return False
        var end = offset + count
        if len(column._bits[]) != 0 and (
            end // 8 + Int(end % 8 != 0) > len(column._bits[])
        ):
            return False
        var available = Int64(len(column._bytes[]))
        var previous = column._offsets[][offset]
        if previous < 0 or previous > available:
            return False
        for row in range(offset + 1, end + 1):
            var next = column._offsets[][row]
            if next < previous or next > available:
                return False
            previous = next
    return True


@no_inline
def _choice_storage_host(
    input: Storage, boolean: Bool, cold_chunk: Bool
) -> Bool:
    if boolean:
        return input.isa[BoolColumn]() and _choice_bool_host(input[BoolColumn])
    return input.isa[StringColumn]() and _choice_string_host(
        input[StringColumn], cold_chunk
    )


def _choice_storage_length(input: Storage, boolean: Bool) -> Int:
    # Called only after the physical/host guard admitted this exact array.
    return len(input[BoolColumn]) if boolean else len(input[StringColumn])


@no_inline
def _choice_chunk_input(input: Series, dtype: DataType, size: Int) -> Bool:
    """Unsupported shapes/storage keep the selected-row legacy adapter."""
    if input.dtype() != dtype:
        return False
    if dtype != DataType.BOOL and dtype != DataType.STRING:
        return False
    if len(input) != 1 and len(input) < size:
        return False
    var boolean = dtype == DataType.BOOL
    if input.is_chunked():
        ref chunks = input._chunked.value()[]
        if chunks.cache[].state.load() == 2:
            ref merged = chunks.cache[].merged.value()
            return _choice_storage_host(merged, boolean, False) and (
                _choice_storage_length(merged, boolean) == len(input)
            )
        if len(chunks.arrays) == 0:
            return False
        var total = 0
        for array in chunks.arrays:
            if not _choice_storage_host(array, boolean, True):
                return False
            var count = _choice_storage_length(array, boolean)
            if count > len(input) - total:
                return False
            total += count
        return total == len(input)
    return _choice_storage_host(input._data, boolean, False)


def _choice_ready(input: Series) raises -> Series:
    if (
        input.is_chunked()
        and input._chunked.value()[].cache[].state.load() == 2
    ):
        return input.rechunk()
    return input.copy()


struct _StringChoiceInput(Movable):
    """Own a forward window; StringBuilder retains its existing row copier."""

    var owner: Series
    var column: StringColumn
    var chunk: Int
    var row: Int
    var scalar: Bool

    def __init__(out self, input: Series):
        self.owner = input.copy()
        self.chunk = 0
        self.row = 0
        self.scalar = len(input) == 1
        self.column = (
            input._chunked.value()[]
            .arrays[0][StringColumn]
            .copy() if input.is_chunked() else input._data[StringColumn]
            .copy()
        )
        self._skip_empty()

    def _skip_empty(mut self):
        if not self.owner.is_chunked():
            return
        ref chunks = self.owner._chunked.value()[]
        while self.row == len(self.column) and self.chunk + 1 < len(
            chunks.arrays
        ):
            self.chunk += 1
            self.column = chunks.arrays[self.chunk][StringColumn].copy()
            self.row = 0

    def available(self, remaining: Int) -> Int:
        return remaining if self.scalar else min(
            remaining, len(self.column) - self.row
        )

    def advance(mut self, count: Int):
        if not self.scalar:
            assert count >= 0 and count <= len(self.column) - self.row
            self.row += count
            self._skip_empty()


@no_inline
def _choose_chunked_bools(
    selected: List[Bool], then: Series, other: Series
) raises -> Series:
    var n = len(selected)
    var values = List[UInt8](length=(n + 7) // 8, fill=0)
    var valid = List[UInt8](length=(n + 7) // 8, fill=0)
    if n == 0:
        return Series("", BoolColumn(values=values^, bits=valid^, length=0))
    var a = _BoolInput(then)
    var b = _BoolInput(other)
    var row = 0
    while row < n:
        var count = min(a.available(n - row), b.available(n - row))
        count = min(count, 8 - row % 8)
        var take = UInt8(0)
        for lane in range(count):
            take |= UInt8(selected[row + lane]) << UInt8(lane)
        # Preserve selected hidden values; validity must not clear them.
        var data = (take & a.values(count)) | (~take & b.values(count))
        var bits = (take & a.valid(count)) | (~take & b.valid(count))
        _write_bitmap_byte(values, row, data, count)
        _write_bitmap_byte(valid, row, bits, count)
        a.advance(count)
        b.advance(count)
        row += count
    return Series("", BoolColumn(values=values^, bits=valid^, length=n))


@no_inline
def _choose_chunked_strings(
    selected: List[Bool], then: Series, other: Series
) raises -> Series:
    var n = len(selected)
    var output = StringBuilder(n)
    if n == 0:
        return Series("", output^.finish())
    var a = _StringChoiceInput(then)
    var b = _StringChoiceInput(other)
    var row = 0
    while row < n:
        var count = min(a.available(n - row), b.available(n - row))
        for relative in range(count):
            if selected[row + relative]:
                output._append_row(
                    a.column, 0 if a.scalar else a.row + relative
                )
            else:
                output._append_row(
                    b.column, 0 if b.scalar else b.row + relative
                )
        a.advance(count)
        b.advance(count)
        row += count
    return Series("", output^.finish())


@no_inline
def _choose_chunked_bits_or_text(
    selected: List[Bool], then: Series, other: Series
) raises -> Series:
    var a = _choice_ready(then)
    var b = _choice_ready(other)
    if then.dtype() == DataType.BOOL:
        return _choose_chunked_bools(selected, a, b)
    return _choose_chunked_strings(selected, a, b)


def _choose_nested(
    selected: List[Bool], then: Series, other: Series
) raises -> Series:
    """`choose` for list, array and struct rows. A nested row is a range of
    child rows (or one row of every field), so picking rows means gathering
    them: each output row names the input row it copies, and one gather
    moves the children with their parents. A one-row branch stands for
    every row. A branch that is a single null needs no rows of its own:
    its rows are the gather's missing rows."""
    var n = len(selected)
    var picks = selected.unsafe_ptr()
    var indices = List[Int](unsafe_uninit_length=n)
    var out = indices.unsafe_ptr()
    var then_scalar = len(then) == 1
    var other_scalar = len(other) == 1
    if other_scalar and other.null_count() == 1:
        for i in range(n):
            out[unsafe_offset=i] = (0 if then_scalar else i) if picks[
                unsafe_offset=i
            ] else -1
        return then.take_or_null(indices).rename("")
    if then_scalar and then.null_count() == 1:
        for i in range(n):
            out[unsafe_offset=i] = -1 if picks[unsafe_offset=i] else (
                0 if other_scalar else i
            )
        return other.take_or_null(indices).rename("")
    # Both branches in one column, `other`'s rows after `then`'s.
    var base = len(then)
    for i in range(n):
        out[unsafe_offset=i] = (0 if then_scalar else i) if picks[
            unsafe_offset=i
        ] else base + (0 if other_scalar else i)
    return then.append(other).take(indices).rename("")


def _fill_null_nested(left: Series, right: Series) raises -> Series:
    """Left's list, array or struct rows, and right's where left is null:
    a choice between the two by left's validity."""
    if left.null_count() == 0 and (len(left) >= len(right)):
        return left.rename("")
    var n = _length(len(left), len(right))
    var selected = validity(left)
    if len(selected) == 1 and n != 1:
        var every = selected[0]
        selected = List[Bool](length=n, fill=every)
    return _choose_nested(selected, left, right)


def choose(selected: List[Bool], then: Series, other: Series) raises -> Series:
    """Row-wise pick between branch results, broadcasting scalar branches."""
    if then.dtype().is_nested() or other.dtype().is_nested():
        return _choose_nested(selected, then, other)
    if then.is_chunked() or other.is_chunked():
        if then.dtype() == other.dtype():
            comptime for k in range(len(NUMERIC_DTYPES)):
                comptime D = NUMERIC_DTYPES[k]
                if then.dtype() == DataType.of(D):
                    return _choose_chunked_numeric[D](selected, then, other)
        if _choice_chunk_input(then, then.dtype(), len(selected)) and (
            _choice_chunk_input(other, then.dtype(), len(selected))
        ):
            return _choose_chunked_bits_or_text(selected, then, other)
        return choose(selected, then.rechunk(), other.rechunk())
    if then.dtype().is_decimal() and other.dtype().is_decimal():
        # Decimals are stored as Int32, Int64 or Int128 by declared width.
        # Pick at the branches' common type and keep its tag.
        var pair = _decimal_pair(then, other)
        ref a = pair[0]
        ref b = pair[1]
        if a._data.isa[Column[Int128]]():
            return Series(
                "",
                _choose_numeric[DType.int128](
                    selected, a._data[Column[Int128]], b._data[Column[Int128]]
                ),
            ).with_dtype(a.dtype())
        if a._data.isa[Column[Int64]]():
            return Series(
                "",
                _choose_numeric[DType.int64](
                    selected, a._data[Column[Int64]], b._data[Column[Int64]]
                ),
            ).with_dtype(a.dtype())
        return Series(
            "",
            _choose_numeric[DType.int32](
                selected, a._data[Column[Int32]], b._data[Column[Int32]]
            ),
        ).with_dtype(a.dtype())
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if then._data.isa[Column[Scalar[D]]]():
            return Series(
                "",
                _choose_numeric[D](
                    selected,
                    then._data[Column[Scalar[D]]],
                    other._data[Column[Scalar[D]]],
                ),
            )
    if then._data.isa[BoolColumn]():
        return Series(
            "",
            _choose_bools(
                selected, then._data[BoolColumn], other._data[BoolColumn]
            ),
        )
    ref a = then._data[StringColumn]
    ref b = other._data[StringColumn]
    var out = StringBuilder(len(selected))
    for i in range(len(selected)):
        if selected[i]:
            out._append_row(a, 0 if len(a) == 1 else i)
        else:
            out._append_row(b, 0 if len(b) == 1 else i)
    return Series("", out^.finish())


def _listed_integers(text: String) raises -> List[Int128]:
    """The comma-separated decimal integers of an `is_in` list, all within
    Int128; none for empty text."""
    if text.byte_length() == 0:
        return List[Int128]()
    var parts = text.split(",")
    var wanted = List[Int128](capacity=len(parts))
    for part in parts:
        wanted.append(parse_integer[DType.int128](part))
    return wanted^


@no_inline
def _chunk_integer_is_in[
    D: DType
](input: Series, text: String) raises -> Series:
    var wanted = _listed_integers(text)
    var targets = List[Scalar[D]](capacity=len(wanted))
    for value in wanted:
        targets.append(value.cast[D]())
    var count = len(targets)
    var table = targets.unsafe_ptr()
    var packed = List[UInt8](length=(len(input) + 7) // 8, fill=0)
    var has_nulls = False
    for storage in input._chunked.value()[].arrays:
        if storage[Column[Scalar[D]]].null_count() > 0:
            has_nulls = True
            break
    var bits = List[UInt8](capacity=(len(input) + 7) // 8 if has_nulls else 0)
    var base = 0
    for storage in input._chunked.value()[].arrays:
        ref column = storage[Column[Scalar[D]]]
        var n = len(column)
        var xs = column._ptr()
        var row = 0
        while row + 8 <= n:
            var values = xs.unsafe_load[width=8](row)
            var hits = SIMD[DType.bool, 8](fill=False)
            for t in range(count):
                hits |= values.eq(SIMD[D, 8](table.unsafe_offset(t)[]))
            _write_bitmap_byte(
                packed, base + row, pack_bits[DType.uint8](hits), 8
            )
            row += 8
        if row < n:
            var byte = UInt8(0)
            for i in range(row, n):
                for t in range(count):
                    if xs.unsafe_offset(i)[] == table.unsafe_offset(t)[]:
                        byte |= UInt8(1) << UInt8(i - row)
                        break
            _write_bitmap_byte(packed, base + row, byte, n - row)
        # Membership historically compares invalid payloads too; attach the
        # validity separately, without clearing matching null value bits.
        if has_nulls:
            _append_validity(bits, base, column._bits[], column._offset, n)
        base += n
    return Series(
        input.name(), BoolColumn(values=packed^, bits=bits^, length=len(input))
    )


def integer_is_in(input: Series, text: String) raises -> Series:
    """Whether each row of an integer column equals one of the values
    `text` lists (decimal, comma separated); null rows stay null. One pass
    over the rows, the values compared in registers."""
    if input.is_chunked():
        comptime for d in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[d]
            comptime if D.is_integral():
                if input.dtype() == DataType.of(D) and _has_physical_storage[
                    Column[Scalar[D]]
                ](input):
                    if input._chunked.value()[].cache[].state.load() == 2:
                        return integer_is_in(input.rechunk(), text)
                    return _chunk_integer_is_in[D](input, text)
    # Logical/private physical-storage routes retain their existing adapter,
    # parsing order and admission. Only plain integer chunks use the new path.
    var column_input = input.rechunk() if input.is_chunked() else input.copy()
    var wanted = _listed_integers(text)
    comptime for d in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[d]
        comptime if D.is_integral():
            if column_input._data.isa[Column[Scalar[D]]]():
                ref column = column_input._data[Column[Scalar[D]]]
                var n = len(column)
                var targets = List[Scalar[D]](capacity=len(wanted))
                for w in wanted:
                    targets.append(w.cast[D]())
                var count = len(targets)
                var table = targets.unsafe_ptr()
                var packed = List[UInt8](length=(n + 7) // 8, fill=0)
                var out = packed.unsafe_ptr()
                var xs = column._ptr()
                var full = n // 8
                for k in range(full):
                    var x = xs.unsafe_load[width=8](8 * k)
                    var hits = SIMD[DType.bool, 8](fill=False)
                    for t in range(count):
                        hits = hits | x.eq(SIMD[D, 8](table.unsafe_offset(t)[]))
                    out[unsafe_offset=k] = pack_bits[DType.uint8](hits)
                if full * 8 < n:
                    var byte: UInt8 = 0
                    for i in range(full * 8, n):
                        var x = xs.unsafe_offset(i)[]
                        for t in range(count):
                            if x == table.unsafe_offset(t)[]:
                                byte |= UInt8(1) << UInt8(i - full * 8)
                                break
                    out[unsafe_offset=full] = byte
                var bits = List[UInt8]()
                if column.null_count() > 0:
                    bits = _copy_validity(column._bits[], column._offset, n)
                return Series(
                    input.name(),
                    BoolColumn(values=packed^, bits=bits^, length=n),
                )
    raise Error("is_in over integers requires an integer column")


def _window_byte(bits: _BufferData[UInt8], bit: Int, empty: UInt8) -> UInt8:
    return _window_byte(bits.span(), bit, empty)


def _window_bytes(
    bits: _BufferData[UInt8], offset: Int, length: Int, n: Int, empty: UInt8
) -> List[UInt8]:
    return _window_bytes(bits.span(), offset, length, n, empty)


comptime _BinaryKernel = def(Series, Series, List[Bool]) raises thin -> Series
comptime _ARITHMETIC_OPS = (
    ADD,
    DIV,
    FLOORDIV,
    MOD,
    MUL,
    POW,
    SUB,
)
comptime _COMPARISONS_OPS = (
    AND,
    CLIP_HIGH,
    CLIP_LOW,
    EQ,
    EQ_MISSING,
    FILL_NAN,
    FILL_NULL,
    GE,
    GT,
    KEEP_NULLS,
    LE,
    LT,
    NE,
    NE_MISSING,
    OR,
    XOR,
)


comptime _UnaryKernel = def(Series, Int64, List[Bool]) raises thin -> Series
comptime _UNARY_OPS = (
    ABS,
    CEIL,
    EXP,
    FLOOR,
    IS_FINITE,
    IS_INFINITE,
    IS_NAN,
    IS_NOT_NAN,
    IS_NOT_NULL,
    IS_NULL,
    LOG,
    NEG,
    NOT,
    ROUND,
    SQRT,
)
