"""Integer bit operations: AND, OR, XOR and NOT of the bits, shifts, and
bit counts.

Values are read in two's-complement form at their own width, so `~x` of a
UInt8 stays within 8 bits and a signed value's sign bit is one of its bits.
A null input gives a null output.
"""
from std.bit import count_leading_zeros, count_trailing_zeros, pop_count
from std.sys import size_of
from dataframe.dtype import NUMERIC_DTYPES
from dataframe.expr import (
    BIT_AND,
    BIT_OR,
    BIT_XOR,
    BIT_NOT,
    SHIFT_LEFT,
    SHIFT_RIGHT,
    BIT_COUNT_ONES,
    BIT_COUNT_ZEROS,
    BIT_LEADING_ZEROS,
    BIT_TRAILING_ZEROS,
    BIT_LEADING_ONES,
    BIT_TRAILING_ONES,
)
from dataframe.series import Series
from dataframe.storage.column import Column

# A shift by more places than any type has bits: every shift at or above a
# type's width gives the same answer, so larger counts are held as this.
comptime _SHIFT_CAP = 128


def _contiguous(input: Series) raises -> Series:
    return input.rechunk() if input.is_chunked() else input.copy()


def _rows(left: Int, right: Int) raises -> Int:
    """Output rows for two operands, one of which may be a single value."""
    if left != right and left != 1 and right != 1:
        raise Error("Incompatible expression lengths")
    if left == 0 or right == 0:
        return 0
    return max(left, right)


def _active(mask: List[Bool], i: Int) -> Bool:
    """Whether row i's result can be observed (an empty mask: every row)."""
    if len(mask) == 0:
        return True
    if len(mask) == 1:
        return mask[0]
    return i >= len(mask) or mask[i]


def _shift_counts(input: Series) raises -> Tuple[List[Int], List[Bool]]:
    """Each row's shift count, with counts above `_SHIFT_CAP` held as it,
    and whether the row is valid."""
    var series = _contiguous(input)
    var counts = List[Int](capacity=len(series))
    var valid = List[Bool](capacity=len(series))
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        comptime if D.is_integral():
            if series._data.isa[Column[Scalar[D]]]():
                ref column = series._data[Column[Scalar[D]]]
                for i in range(len(column)):
                    valid.append(column._valid(i))
                    var value = column._get(i)
                    comptime if D.is_signed():
                        var wide = value.cast[DType.int128]()
                        counts.append(Int(min(wide, Int128(_SHIFT_CAP))))
                    else:
                        counts.append(
                            _SHIFT_CAP if value
                            > Scalar[D](_SHIFT_CAP) else Int(value)
                        )
                return (counts^, valid^)
    raise Error(
        "shift count must be an integer, found " + series.dtype().name()
    )


@always_inline
def _shifted[op: Int, D: DType](value: Scalar[D], places: Int) -> Scalar[D]:
    """`value` shifted `places` (0 or more) places at its own width."""
    comptime W = size_of[Scalar[D]]() * 8
    comptime if op == SHIFT_LEFT:
        if places >= W:
            return Scalar[D](0)
        # Shifted as unsigned bits, so moving a bit into or past the sign
        # bit is defined; the narrowing cast keeps the low W bits.
        return (value.cast[DType.uint64]() << UInt64(places)).cast[D]()
    else:
        if places >= W:
            comptime if D.is_signed():
                return Scalar[D](-1) if value < 0 else Scalar[D](0)
            else:
                return Scalar[D](0)
        # Signed values shift arithmetically (copying the sign bit).
        return value >> Scalar[D](places)


def _binary_typed[
    op: Int, D: DType
](left: Series, right: Series, mask: List[Bool]) raises -> Series:
    ref a = left._data[Column[Scalar[D]]]
    var n: Int
    var values: List[Scalar[D]]
    var valid: List[Bool]
    comptime if op == SHIFT_LEFT or op == SHIFT_RIGHT:
        var counts = _shift_counts(right)
        n = _rows(len(a), len(counts[0]))
        values = List[Scalar[D]](capacity=n)
        valid = List[Bool](capacity=n)
        var a_step = 0 if len(a) == 1 else 1
        var b_step = 0 if len(counts[0]) == 1 else 1
        for i in range(n):
            var ok = a._valid(i * a_step) and counts[1][i * b_step]
            var places = counts[0][i * b_step]
            if ok and places < 0:
                if _active(mask, i):
                    raise Error(
                        "cannot shift by a negative number of places: "
                        + String(places)
                    )
                ok = False
            valid.append(ok)
            values.append(
                _shifted[op, D](a._get(i * a_step), places) if ok else Scalar[
                    D
                ](0)
            )
    else:
        ref b = right._data[Column[Scalar[D]]]
        n = _rows(len(a), len(b))
        values = List[Scalar[D]](capacity=n)
        valid = List[Bool](capacity=n)
        var a_step = 0 if len(a) == 1 else 1
        var b_step = 0 if len(b) == 1 else 1
        for i in range(n):
            var x = a._get(i * a_step)
            var y = b._get(i * b_step)
            valid.append(a._valid(i * a_step) and b._valid(i * b_step))
            comptime if op == BIT_AND:
                values.append(x & y)
            elif op == BIT_OR:
                values.append(x | y)
            else:
                values.append(x ^ y)
    return Series("", Column[Scalar[D]](values^, valid))


def _binary_op[
    op: Int
](left: Series, right: Series, mask: List[Bool]) raises -> Series:
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        comptime if D.is_integral() and size_of[Scalar[D]]() <= 8:
            if left._data.isa[Column[Scalar[D]]]():
                comptime if op == SHIFT_LEFT or op == SHIFT_RIGHT:
                    return _binary_typed[op, D](left, right, mask)
                else:
                    if not right._data.isa[Column[Scalar[D]]]():
                        raise Error(
                            "bitwise operands must share one integer type"
                        )
                    return _binary_typed[op, D](left, right, mask)
    raise Error(
        "bit operations require integers of at most 64 bits, found "
        + left.dtype().name()
    )


def bitwise_binary(
    op: Int, left: Series, right: Series, mask: List[Bool]
) raises -> Series:
    """`left` AND, OR or XOR `right` (one integer type), or `left` shifted
    by `right` places. A single-row operand is read for every row; rows
    `mask` leaves out never raise."""
    var a = _contiguous(left)
    var b = _contiguous(right)
    if op == BIT_AND:
        return _binary_op[BIT_AND](a, b, mask)
    if op == BIT_OR:
        return _binary_op[BIT_OR](a, b, mask)
    if op == BIT_XOR:
        return _binary_op[BIT_XOR](a, b, mask)
    if op == SHIFT_LEFT:
        return _binary_op[SHIFT_LEFT](a, b, mask)
    if op == SHIFT_RIGHT:
        return _binary_op[SHIFT_RIGHT](a, b, mask)
    raise Error("Unsupported bit operation")


@always_inline
def bit_count[op: Int, D: DType](value: Scalar[D]) -> UInt32:
    """One of the bit counts of `value` at its own width."""
    comptime W = size_of[Scalar[D]]() * 8
    var bits = value.cast[DType.uint64]()
    comptime if W < 64:
        # A signed value widens with copies of its sign bit; keep its own.
        bits &= (UInt64(1) << UInt64(W)) - 1
    comptime if op == BIT_COUNT_ONES:
        return UInt32(Int(pop_count(bits)))
    elif op == BIT_COUNT_ZEROS:
        return UInt32(W - Int(pop_count(bits)))
    elif op == BIT_LEADING_ZEROS:
        return UInt32(Int(count_leading_zeros(bits)) - (64 - W))
    elif op == BIT_TRAILING_ZEROS:
        return UInt32(min(Int(count_trailing_zeros(bits)), W))
    elif op == BIT_LEADING_ONES:
        var flipped = ~bits
        comptime if W < 64:
            flipped &= (UInt64(1) << UInt64(W)) - 1
        return UInt32(Int(count_leading_zeros(flipped)) - (64 - W))
    else:
        # Trailing ones: the clear bits above W in ~bits stop the count.
        return UInt32(min(Int(count_trailing_zeros(~bits)), W))


def _unary_typed[op: Int, D: DType](input: Series) raises -> Series:
    ref column = input._data[Column[Scalar[D]]]
    var n = len(column)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        valid.append(column._valid(i))
    comptime if op == BIT_NOT:
        var values = List[Scalar[D]](capacity=n)
        for i in range(n):
            values.append(~column._get(i))
        return Series("", Column[Scalar[D]](values^, valid))
    else:
        var counts = List[UInt32](capacity=n)
        for i in range(n):
            counts.append(bit_count[op, D](column._get(i)))
        return Series("", Column[UInt32](counts^, valid))


def _unary_op[op: Int](input: Series) raises -> Series:
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        comptime if D.is_integral() and size_of[Scalar[D]]() <= 8:
            if input._data.isa[Column[Scalar[D]]]():
                return _unary_typed[op, D](input)
    raise Error(
        "bit operations require integers of at most 64 bits, found "
        + input.dtype().name()
    )


def bitwise_unary(op: Int, input: Series, mask: List[Bool]) raises -> Series:
    """The complement (BIT_NOT) or a bit count of each integer; the counts
    are UInt32. Nothing here raises, so `mask` is not read."""
    var series = _contiguous(input)
    if op == BIT_NOT:
        return _unary_op[BIT_NOT](series)
    if op == BIT_COUNT_ONES:
        return _unary_op[BIT_COUNT_ONES](series)
    if op == BIT_COUNT_ZEROS:
        return _unary_op[BIT_COUNT_ZEROS](series)
    if op == BIT_LEADING_ZEROS:
        return _unary_op[BIT_LEADING_ZEROS](series)
    if op == BIT_TRAILING_ZEROS:
        return _unary_op[BIT_TRAILING_ZEROS](series)
    if op == BIT_LEADING_ONES:
        return _unary_op[BIT_LEADING_ONES](series)
    return _unary_op[BIT_TRAILING_ONES](series)
