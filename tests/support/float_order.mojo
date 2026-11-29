"""Reference comparisons in the float total order the engine uses: NaN
equals NaN and is greater than every other value (infinity included), and
-0.0 equals 0.0. Integers compare as they are."""


def is_nan[D: DType](x: Scalar[D]) -> Bool:
    comptime if D.is_floating_point():
        return x != x
    return False


def total_eq[D: DType](x: Scalar[D], y: Scalar[D]) -> Bool:
    return (is_nan(x) and is_nan(y)) or x == y


def total_gt[D: DType](x: Scalar[D], y: Scalar[D]) -> Bool:
    if is_nan(x):
        return not is_nan(y)
    if is_nan(y):
        return False
    return x > y


def total_lt[D: DType](x: Scalar[D], y: Scalar[D]) -> Bool:
    return total_gt(y, x)


def total_ge[D: DType](x: Scalar[D], y: Scalar[D]) -> Bool:
    return not total_lt(x, y)


def total_le[D: DType](x: Scalar[D], y: Scalar[D]) -> Bool:
    return not total_gt(x, y)
