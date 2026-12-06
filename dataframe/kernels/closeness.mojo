"""Whether two numbers are equal within a tolerance."""
from std.math import isinf, isnan
from dataframe.dtype import DataType
from dataframe.series import Series
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column


def _floats(input: Series) raises -> Series:
    var series = input.rechunk() if input.is_chunked() else input.copy()
    if series.dtype() != DataType.FLOAT64:
        series = series.cast(DataType.FLOAT64)
    return series^


def is_close(
    left: Series,
    right: Series,
    abs_tol: Float64,
    rel_tol: Float64,
    nans_equal: Bool,
) raises -> Series:
    """`|a - b| <= max(rel_tol * max(|a|, |b|), abs_tol)` row by row, read
    as Float64. Equal infinities are close and other infinities are not;
    NaN is close only to NaN, and only with `nans_equal`. A null on either
    side gives null. A single-row side is read for every row."""
    var a_series = _floats(left)
    var b_series = _floats(right)
    ref a = a_series._data[Column[Float64]]
    ref b = b_series._data[Column[Float64]]
    if len(a) != len(b) and len(a) != 1 and len(b) != 1:
        raise Error("Incompatible expression lengths")
    var n = 0 if len(a) == 0 or len(b) == 0 else max(len(a), len(b))
    var a_step = 0 if len(a) == 1 else 1
    var b_step = 0 if len(b) == 1 else 1
    var values = List[Bool](capacity=n)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        var x = a._get(i * a_step)
        var y = b._get(i * b_step)
        valid.append(a._valid(i * a_step) and b._valid(i * b_step))
        var close: Bool
        if isnan(x) or isnan(y):
            close = nans_equal and isnan(x) and isnan(y)
        elif x == y:
            # Equal values, equal infinities included.
            close = True
        elif isinf(x) or isinf(y):
            close = False
        else:
            var bound = max(rel_tol * max(abs(x), abs(y)), abs_tol)
            close = abs(x - y) <= bound
        values.append(close)
    return Series("", BoolColumn(values, valid))
