"""Division that rounds toward zero, as SQL's `//` and `%` do.

The expression operators `//` and `%` round down, so -7 // 2 is -4 and
-7 % 2 is 1, and give null for a zero divisor. QUOTIENT and REMAINDER give
-3 and -1, and dividing an integer or a decimal by zero is an error. A float
remainder by zero is NaN.
"""
from dataframe.dtype import NUMERIC_DTYPES
from dataframe.expr import QUOTIENT, REMAINDER
from dataframe.kernels.binary import (
    _decimal_floor_mod,
    _length,
    fit_mask,
    float_remainder,
)
from dataframe.series import Series
from dataframe.storage.column import Column


@always_inline
def _divide[op: Int, D: DType](x: Scalar[D], y: Scalar[D]) raises -> Scalar[D]:
    comptime if D.is_floating_point():
        return float_remainder(
            x.cast[DType.float64](), y.cast[DType.float64]()
        ).cast[D]()
    else:
        if y == 0:
            raise Error("division by zero")
        comptime if D.is_signed():
            # The smallest value over -1 is out of range, and traps.
            if y == -1:
                comptime if op == REMAINDER:
                    return 0
                if x == Scalar[D].min:
                    raise Error(String(D) + " division overflow")
                return -x
        var quotient = x // y
        var remainder = x - quotient * y
        # Rounding down and toward zero differ when the signs do.
        var below = remainder != 0 and (x < 0) != (y < 0)
        comptime if op == QUOTIENT:
            return quotient + Scalar[D](below)
        else:
            return remainder - y if below else remainder


def _typed[
    op: Int, D: DType
](left: Series, right: Series, mask: List[Bool]) raises -> Series:
    ref a = left._data[Column[Scalar[D]]]
    ref b = right._data[Column[Scalar[D]]]
    var n = _length(len(a), len(b))
    var a_step = 0 if len(a) == 1 else 1
    var b_step = 0 if len(b) == 1 else 1
    var values = List[Scalar[D]](length=n, fill=0)
    var active = fit_mask(mask, n)
    if len(active) == 0 and a.null_count() == 0 and b.null_count() == 0:
        for i in range(n):
            values[i] = _divide[op, D](a._get(i * a_step), b._get(i * b_step))
        return Series("", Column[Scalar[D]](values^))
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        if (
            a._valid(i * a_step)
            and b._valid(i * b_step)
            and (len(active) == 0 or active[i])
        ):
            valid[i] = True
            values[i] = _divide[op, D](a._get(i * a_step), b._get(i * b_step))
    return Series("", Column[Scalar[D]](values^, valid))


def truncated_division(
    op: Int, left: Series, right: Series, mask: List[Bool]
) raises -> Series:
    """The QUOTIENT or REMAINDER of two columns of one type, or of two
    decimals. A single-row operand is read for every row, and rows `mask`
    leaves out never raise."""
    var a = left.rechunk() if left.is_chunked() else left.copy()
    var b = right.rechunk() if right.is_chunked() else right.copy()
    if a.dtype().is_decimal():
        return _decimal_floor_mod[REMAINDER](
            a._decimal128(),
            b._decimal128(),
            fit_mask(mask, _length(len(a), len(b))),
        )
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if a._data.isa[Column[Scalar[D]]]():
            if op == REMAINDER:
                return _typed[REMAINDER, D](a, b, mask)
            comptime if not D.is_floating_point():
                return _typed[QUOTIENT, D](a, b, mask)
    raise Error("Unsupported division operands")
