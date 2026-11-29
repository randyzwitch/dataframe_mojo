"""Pure floating-point operations shared by CPU and accelerator kernels."""
from dataframe.expr import ADD, SUB, MUL, GT, LT, GE, LE, EQ, NE


@always_inline
def arithmetic[
    D: DType, width: Int
](op: Int, x: SIMD[D, width], y: SIMD[D, width]) -> SIMD[D, width]:
    if op == ADD:
        return x + y
    if op == SUB:
        return x - y
    if op == MUL:
        return x * y
    return x / y


@always_inline
def ordered[
    op: Int, D: DType, width: Int
](x: SIMD[D, width], y: SIMD[D, width]) -> SIMD[DType.bool, width]:
    """`x OP y` under one total order: for floats, NaN equals NaN and is
    greater than every other value (infinity included), so comparisons
    agree with sorting, grouping and joins, which treat every NaN as one
    value placed after the numbers. Integers compare as they are."""
    comptime if D.is_floating_point():
        # NaN is the only value unequal to itself; the plain lane compares
        # are false whenever either side is NaN, so each adds the NaN case.
        var x_nan = ~x.eq(x)
        var y_nan = ~y.eq(y)
        comptime if op == GT:
            return x.gt(y) | (x_nan & ~y_nan)
        elif op == LT:
            return x.lt(y) | (y_nan & ~x_nan)
        elif op == GE:
            return x.ge(y) | x_nan
        elif op == LE:
            return x.le(y) | y_nan
        elif op == EQ:
            return x.eq(y) | (x_nan & y_nan)
        else:
            return ~(x.eq(y) | (x_nan & y_nan))
    else:
        comptime if op == GT:
            return x.gt(y)
        elif op == LT:
            return x.lt(y)
        elif op == GE:
            return x.ge(y)
        elif op == LE:
            return x.le(y)
        elif op == EQ:
            return x.eq(y)
        else:
            return ~x.eq(y)


@always_inline
def ordered_scalar[op: Int, D: DType](x: Scalar[D], y: Scalar[D]) -> Bool:
    """`ordered` for one pair of values."""
    return ordered[op, D, 1](SIMD[D, 1](x), SIMD[D, 1](y))[0]


@always_inline
def compare[
    D: DType, width: Int
](op: Int, x: SIMD[D, width], y: SIMD[D, width]) -> SIMD[DType.bool, width]:
    """`ordered` with the comparison chosen at run time."""
    if op == GT:
        return ordered[GT, D, width](x, y)
    if op == LT:
        return ordered[LT, D, width](x, y)
    if op == GE:
        return ordered[GE, D, width](x, y)
    if op == LE:
        return ordered[LE, D, width](x, y)
    if op == EQ:
        return ordered[EQ, D, width](x, y)
    return ordered[NE, D, width](x, y)
