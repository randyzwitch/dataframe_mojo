"""std, var, skew and kurtosis do not lose their answer to the size of the values."""
# contract-group: reduce.global
from std.math import isinf, isnan, sqrt, abs
from std.testing import assert_equal, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
)
from tests.support.coverage_generators import chunk_layout

comptime HOUR = 3600000


def _pattern() -> List[Float64]:
    return [1, 2, 4, 9, 3]


def _central(values: List[Float64], power: Int) -> Float64:
    """The sum of (value - mean)^power."""
    var total = Float64(0)
    for value in values:
        total += value
    var mean = total / Float64(len(values))
    var result = Float64(0)
    for value in values:
        var term = Float64(1)
        for _ in range(power):
            term *= value - mean
        result += term
    return result


def _std(values: List[Float64], ddof: Int) -> Float64:
    return sqrt(_central(values, 2) / Float64(len(values) - ddof))


def _skew(values: List[Float64]) -> Float64:
    var n = Float64(len(values))
    var m2 = _central(values, 2) / n
    return _central(values, 3) / n / (m2 * sqrt(m2))


def _kurtosis(values: List[Float64]) -> Float64:
    var n = Float64(len(values))
    var m2 = _central(values, 2) / n
    return _central(values, 4) / n / (m2 * m2) - 3


def _relative(actual: Float64, expected: Float64, label: String) raises:
    if isnan(expected):
        assert_true(isnan(actual), label)
    elif isinf(expected) or expected == 0:
        assert_equal(actual, expected, label)
    else:
        assert_true(
            abs(actual / expected - 1) <= 1e-9,
            label + ": " + String(actual) + " is not " + String(expected),
        )


def _scales() -> List[Float64]:
    # Squares of the outer sizes leave Float64's range, fourth powers of the
    # ones next to them do, and 1e-90 and 1e80 lose only a fourth power.
    return [1e-300, 1e-200, 1e-90, 1, 1e80, 1e200, 1e300]


def _frame(repeats: Int, low: Float64, high: Float64) raises -> DataFrame:
    """The pattern `repeats` times at scale `low` (group 0), then as often
    at scale `high` (group 1); `t` counts hours."""
    var pattern = _pattern()
    var x = List[Float64]()
    var g = List[Int64]()
    var t = List[Int64]()
    for half in range(2):
        for _ in range(repeats):
            for value in pattern:
                x.append(value * (low if half == 0 else high))
                g.append(Int64(half))
                t.append(Int64(len(t) * HOUR))
    return DataFrame(
        [
            Series("x", Column[Float64](x^)),
            Series("g", Column[Int64](g^)),
            Series("t", Column[Int64](t^)).with_dtype(DataType.datetime("ms")),
        ]
    )


def _repeated(values: List[Float64], repeats: Int) -> List[Float64]:
    var result = List[Float64]()
    for _ in range(repeats):
        for value in values:
            result.append(value)
    return result^


def _outputs() -> List[Expr]:
    return [
        col("x").std().alias("std"),
        col("x").std(0).alias("std0"),
        col("x").var().alias("var"),
        col("x").skew().alias("skew"),
        col("x").kurtosis().alias("kurtosis"),
    ]


def _check_row(
    actual: DataFrame,
    row: Int,
    values: List[Float64],
    scale: Float64,
    label: String,
) raises:
    """`values` are the row's inputs before scaling. A variance is the
    square of the standard deviation, in or out of range."""
    var std = _std(values, 1) * scale
    _relative(actual.item(row, "std").float64(), std, "std " + label)
    _relative(
        actual.item(row, "std0").float64(),
        _std(values, 0) * scale,
        "std0 " + label,
    )
    _relative(actual.item(row, "var").float64(), std * std, "var " + label)
    _relative(
        actual.item(row, "skew").float64(), _skew(values), "skew " + label
    )
    _relative(
        actual.item(row, "kurtosis").float64(),
        _kurtosis(values),
        "kurtosis " + label,
    )


def test_whole_column_moments_follow_the_scale_of_the_values() raises:
    for repeats in [1, 60]:
        var values = _repeated(_pattern(), 2 * repeats)
        for scale in _scales():
            var raw = _frame(repeats, scale, scale)
            var label = String(scale) + " rows " + String(raw.height())
            for frame in [raw.copy(), chunk_layout(raw)]:
                _check_row(
                    frame.select_exprs(_outputs()), 0, values, scale, label
                )
                _check_row(
                    frame.lazy().select_exprs(_outputs()).collect(),
                    0,
                    values,
                    scale,
                    "lazy " + label,
                )
                _check_row(
                    frame.lazy().select_exprs(_outputs()).collect(batch_size=7),
                    0,
                    values,
                    scale,
                    "lazy batches " + label,
                )


def test_grouped_moments_follow_the_scale_of_each_group() raises:
    """Each group has its own scale: a tiny group beside a huge one keeps
    its answer."""
    var scales = _scales()
    for repeats in [1, 400]:
        var values = _repeated(_pattern(), repeats)
        for low in scales:
            for high in [low, scales[len(scales) - 2], 1.0]:
                var frame = _frame(repeats, low, high)
                var label = (
                    String(low)
                    + " beside "
                    + String(high)
                    + " rows "
                    + String(frame.height())
                )
                var eager = frame.group_by("g", maintain_order=True).agg(
                    _outputs()
                )
                var lazy = (
                    frame.lazy()
                    .group_by("g", maintain_order=True)
                    .agg(_outputs())
                    .collect()
                )
                var windowed = frame.select_exprs(
                    [
                        col("x").std().over("g").alias("std"),
                        col("x").std(0).over("g").alias("std0"),
                        col("x").var().over("g").alias("var"),
                    ]
                )
                _check_row(eager, 0, values, low, label)
                _check_row(eager, 1, values, high, label)
                _check_row(lazy, 0, values, low, "lazy " + label)
                _check_row(lazy, 1, values, high, "lazy " + label)
                var last = frame.height() - 1
                for at in [(0, low), (last, high)]:
                    var std = _std(values, 1) * at[1]
                    _relative(
                        windowed.item(at[0], "std").float64(),
                        std,
                        "over std " + label,
                    )
                    _relative(
                        windowed.item(at[0], "std0").float64(),
                        _std(values, 0) * at[1],
                        "over std0 " + label,
                    )
                    _relative(
                        windowed.item(at[0], "var").float64(),
                        std * std,
                        "over var " + label,
                    )


def test_moments_of_values_whose_size_changes_along_the_column() raises:
    """The pattern at 1e-200 and then at 1e200: beside the large values the
    small ones are zeros."""
    var values: List[Float64] = [0, 0, 0, 0, 0, 1, 2, 4, 9, 3]
    for order in [False, True]:
        var frame = _frame(1, 1e-200, 1e200)
        if order:
            frame = frame.reverse()
        var label = "reversed" if order else "forward"
        _check_row(frame.select_exprs(_outputs()), 0, values, 1e200, label)
        _check_row(
            frame.lazy().select_exprs(_outputs()).collect(batch_size=3),
            0,
            values,
            1e200,
            "lazy " + label,
        )
        var one_group = frame.with_columns(col("g") * 0)
        _check_row(
            one_group.group_by("g").agg(_outputs()),
            0,
            values,
            1e200,
            "grouped " + label,
        )


def _rolling_outputs(weights: List[Float64]) -> List[Expr]:
    return [
        col("x").rolling_std(5).alias("std"),
        col("x").rolling_std(5, ddof=0).alias("std0"),
        col("x").rolling_var(5).alias("var"),
        col("x").rolling_skew(5).alias("skew"),
        col("x").rolling_kurtosis(5).alias("kurtosis"),
        col("x").rolling_std(5, weights=weights.copy()).alias("weighted_std"),
        col("x").rolling_var(5, weights=weights.copy()).alias("weighted_var"),
    ]


def test_rolling_moments_follow_the_scale_of_the_values() raises:
    """Every full window of five holds the pattern once, in some rotation.
    Equal weights give the population variance."""
    var values = _pattern()
    var weights = List[Float64](length=5, fill=1)
    for scale in _scales():
        var frame = _frame(2, scale, scale)
        var label = "rolling " + String(scale)
        var eager = frame.select_exprs(_rolling_outputs(weights))
        var lazy = (
            frame.lazy().select_exprs(_rolling_outputs(weights)).collect()
        )
        for row in range(4, frame.height()):
            _check_row(eager, row, values, scale, label)
            _check_row(lazy, row, values, scale, "lazy " + label)
            var spread = _std(values, 0) * scale
            _relative(
                eager.item(row, "weighted_std").float64(),
                spread,
                "weighted std " + label,
            )
            _relative(
                lazy.item(row, "weighted_var").float64(),
                spread * spread,
                "weighted var " + label,
            )


def test_time_window_moments_follow_the_scale_of_the_values() raises:
    """Windows of five hours over hourly rows hold the pattern once."""
    var values = _pattern()
    var outputs: List[Expr] = [
        col("x").std().alias("std"),
        col("x").std(0).alias("std0"),
        col("x").var().alias("var"),
    ]
    for scale in _scales():
        var frame = _frame(2, scale, scale)
        var label = "time windows " + String(scale)
        var std = _std(values, 1) * scale
        var eager = frame.group_by_dynamic("t", "5h").agg(outputs)
        var lazy = (
            frame.lazy().group_by_dynamic("t", "5h").agg(outputs).collect()
        )
        var rolling = frame.rolling("t", "5h").agg(outputs)
        var by = frame.select_exprs(
            [
                col("x").rolling_std_by("t", "5h").alias("std"),
                col("x").rolling_var_by("t", "5h").alias("var"),
            ]
        )
        assert_equal(eager.height(), 4)
        for row in range(4):
            for result in [eager.copy(), lazy.copy()]:
                _relative(result.item(row, "std").float64(), std, label)
                _relative(
                    result.item(row, "std0").float64(),
                    _std(values, 0) * scale,
                    label,
                )
                _relative(result.item(row, "var").float64(), std * std, label)
        for row in range(4, frame.height()):
            _relative(rolling.item(row, "std").float64(), std, label)
            _relative(rolling.item(row, "var").float64(), std * std, label)
            _relative(by.item(row, "std").float64(), std, "by " + label)
            _relative(by.item(row, "var").float64(), std * std, "by " + label)


def test_list_moments_follow_the_scale_of_each_list() raises:
    var values = _pattern()
    var outputs: List[Expr] = [
        col("x").list().std().alias("std"),
        col("x").list().std(0).alias("std0"),
        col("x").list().var().alias("var"),
    ]
    var scales = _scales()
    for low in scales:
        var high = scales[len(scales) - 2]
        var lists = (
            _frame(1, low, high)
            .group_by("g", maintain_order=True)
            .agg([col("x")])
        )
        var label = "lists " + String(low)
        for result in [
            lists.select_exprs(outputs),
            lists.lazy().select_exprs(outputs).collect(),
        ]:
            for row in range(2):
                var scale = low if row == 0 else high
                var std = _std(values, 1) * scale
                _relative(result.item(row, "std").float64(), std, label)
                _relative(
                    result.item(row, "std0").float64(),
                    _std(values, 0) * scale,
                    label,
                )
                _relative(result.item(row, "var").float64(), std * std, label)


def test_zeros_constants_and_non_finite_values_keep_their_answers() raises:
    """The scaled routes leave these as they were: zero spread for equal
    values (also zeros and tiny ones), NaN beside NaN or infinity."""
    var nan = Float64(0) / Float64(0)
    var inf = Float64(1) / Float64(0)
    var cases: List[List[Float64]] = [
        [0, 0, 0, 0],
        [1e-250, 1e-250, 1e-250, 1e-250],
        [1e250, 1e250, 1e250, 1e250],
        [1, nan, 3, 4],
        [1, inf, 3, 4],
        [1e-250, nan, 3e-250, 4e-250],
    ]
    for k in range(len(cases)):
        var frame = DataFrame(
            [
                Series("x", Column[Float64](cases[k].copy())),
                Series("g", Column[Int64]([0, 0, 0, 0])),
            ]
        )
        var expected = Float64(0) if k < 3 else nan
        var outputs: List[Expr] = [
            col("x").std().alias("std"),
            col("x").var().alias("var"),
        ]
        var lists = (
            frame.group_by("g")
            .agg([col("x")])
            .select_exprs(
                [
                    col("x").list().std().alias("std"),
                    col("x").list().var().alias("var"),
                ]
            )
        )
        for result in [
            frame.select_exprs(outputs),
            frame.lazy().select_exprs(outputs).collect(),
            frame.group_by("g").agg(outputs),
            frame.lazy().group_by("g").agg(outputs).collect(),
            lists.copy(),
        ]:
            _relative(result.item(0, "std").float64(), expected, "case std")
            _relative(result.item(0, "var").float64(), expected, "case var")
