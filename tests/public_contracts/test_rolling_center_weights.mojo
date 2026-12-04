"""Centered and weighted fixed-size rolling windows, rolling skewness and
kurtosis, and rolling correlation and covariance."""
# contract-group: expr.rolling_quantiles
from std.math import abs, isnan, sqrt
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    StringColumn,
    col,
    rolling_corr,
    rolling_cov,
)
from tests.support.coverage_generators import chunk_layout


def _same(actual: Float64, expected: Float64) -> Bool:
    if isnan(expected):
        return isnan(actual)
    if expected == actual:
        return True
    return abs(actual - expected) <= 1e-9 * (1 + abs(expected))


def _assert_values(
    column: Series, expected: List[Float64], valid: List[Bool], label: String
) raises:
    var floats = column.cast(DataType.FLOAT64)
    assert_equal(len(floats), len(expected))
    for row in range(len(expected)):
        var item = floats.get(row)
        assert_equal(
            item.is_null(), not valid[row], label + " row " + String(row)
        )
        if valid[row]:
            assert_true(
                _same(item.float64(), expected[row]),
                label
                + " row "
                + String(row)
                + ": "
                + String(item.float64())
                + " != "
                + String(expected[row]),
            )


def _model(
    values: List[Float64],
    valid: List[Bool],
    groups: List[Int],
    window: Int,
    needed: Int,
    kind: String,
    ddof: Int,
) -> Tuple[List[Float64], List[Bool]]:
    """Each row's centered window of its group (rows of a group are
    consecutive here): `window` rows around it, the extra row of an even
    window before it, cut short at the group's edges."""
    var n = len(values)
    var out = List[Float64](length=n, fill=0)
    var ok = List[Bool](length=n, fill=False)
    var after = (window + 1) // 2
    var before = window - after
    for row in range(n):
        var lo = row
        while lo > 0 and groups[lo - 1] == groups[row]:
            lo -= 1
        var hi = row
        while hi < n and groups[hi] == groups[row]:
            hi += 1
        var b = max(lo, row - before)
        var e = min(hi, row + after)
        var picked = List[Float64]()
        for k in range(b, e):
            if valid[k]:
                picked.append(values[k])
        var c = len(picked)
        if c < needed or c == 0:
            continue
        var total = Float64(0)
        var low = picked[0]
        var high = picked[0]
        for x in picked:
            total += x
            low = min(low, x)
            high = max(high, x)
        if kind == "sum":
            out[row] = total
        elif kind == "mean":
            out[row] = total / Float64(c)
        elif kind == "min":
            out[row] = low
        elif kind == "max":
            out[row] = high
        elif kind == "median":
            sort(picked)
            out[row] = (
                picked[c // 2] if c % 2
                == 1 else (picked[c // 2 - 1] + picked[c // 2]) / 2
            )
        else:
            if c <= ddof:
                continue
            var mean = total / Float64(c)
            var squares = Float64(0)
            for x in picked:
                squares += (x - mean) * (x - mean)
            var variance = squares / Float64(c - ddof)
            out[row] = sqrt(variance) if kind == "std" else variance
        ok[row] = True
    return (out^, ok^)


def test_centered_windows_match_the_model_for_every_rolling_function() raises:
    var n = 61
    var values = List[Float64]()
    var valid = List[Bool]()
    var keys = List[Int64]()
    var groups = List[Int]()
    var none = List[Int]()
    for row in range(n):
        values.append(Float64((row * 37) % 23) - 9)
        valid.append(row % 9 != 4)
        keys.append(Int64(row // 20))
        groups.append(row // 20)
        none.append(0)
    var source = DataFrame(
        [
            Series("x", Column[Float64](values.copy(), valid)),
            Series("i", Column[Float64](values.copy(), valid)).cast(
                DataType.INT64
            ),
            Series("g", Column[Int64](keys^)),
        ]
    )
    var kinds: List[String] = [
        "sum",
        "mean",
        "min",
        "max",
        "std",
        "var",
        "median",
    ]
    for window in [1, 2, 3, 4, 7, 30]:
        for wanted in [1, 2]:
            var needed = min(wanted, window)
            var exprs = List[Expr]()
            for kind in kinds:
                for name in ["x", "i"]:
                    var c = col(name)
                    var e: Expr
                    if kind == "sum":
                        e = c.rolling_sum(window, needed, center=True)
                    elif kind == "mean":
                        e = c.rolling_mean(window, needed, center=True)
                    elif kind == "min":
                        e = c.rolling_min(window, needed, center=True)
                    elif kind == "max":
                        e = c.rolling_max(window, needed, center=True)
                    elif kind == "std":
                        e = c.rolling_std(window, needed, center=True)
                    elif kind == "var":
                        e = c.rolling_var(window, needed, center=True)
                    else:
                        e = c.rolling_median(window, needed, center=True)
                    exprs.append(e.copy().alias(kind + name))
                    exprs.append(e.over("g").alias(kind + name + "g"))
            var eager = chunk_layout(source).select_exprs(exprs)
            var lazy = source.lazy().select_exprs(exprs).collect()
            for result in [eager.copy(), lazy^]:
                for kind in kinds:
                    var ddof = 1 if kind == "std" or kind == "var" else 0
                    var plain = _model(
                        values, valid, none, window, needed, kind, ddof
                    )
                    var grouped = _model(
                        values, valid, groups, window, needed, kind, ddof
                    )
                    for name in ["x", "i"]:
                        var label = kind + String(name) + " w" + String(window)
                        _assert_values(
                            result.column(kind + name),
                            plain[0],
                            plain[1],
                            label,
                        )
                        _assert_values(
                            result.column(kind + name + "g"),
                            grouped[0],
                            grouped[1],
                            label + " grouped",
                        )


def test_weighted_windows_match_polars_on_complete_input() raises:
    # Values 1..6 with weights 0.5, 1, 2: the weights line up with the
    # end of a trailing window cut short at the start, and with the
    # center of a centered one.
    var frame = DataFrame([Series("x", Column[Float64]([1, 2, 3, 4, 5, 6]))])
    var w: List[Float64] = [0.5, 1.0, 2.0]
    var all = List[Bool](length=6, fill=True)
    var exprs: List[Expr] = [
        col("x").rolling_sum(3, 1, weights=w).alias("sum"),
        col("x").rolling_sum(3, 1, center=True, weights=w).alias("csum"),
        col("x").rolling_mean(3, 1, weights=w).alias("mean"),
        col("x").rolling_min(3, 1, weights=w).alias("min"),
        col("x").rolling_min(3, 1, center=True, weights=w).alias("cmin"),
        col("x").rolling_max(3, 1, weights=w).alias("max"),
        col("x").rolling_max(3, 1, center=True, weights=w).alias("cmax"),
        col("x").rolling_var(3, 1, weights=w).alias("var"),
        col("x").rolling_std(3, 1, weights=w).alias("std"),
        col("x").rolling_median(3, 1, weights=w).alias("median"),
        col("x").rolling_median(3, 1, center=True, weights=w).alias("cmedian"),
        col("x").rolling_quantile(0.3, "linear", 3, 1, weights=w).alias("q"),
        col("x").rolling_sum(3, weights=w).alias("full"),
    ]
    var eager = frame.select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    for result in [eager.copy(), lazy^]:
        _assert_values(
            result.column("sum"), [2, 5, 8.5, 12, 15.5, 19], all, "sum"
        )
        _assert_values(
            result.column("csum"), [5, 8.5, 12, 15.5, 19, 8.5], all, "csum"
        )
        _assert_values(
            result.column("mean"),
            [
                1.0,
                1.6666666666666667,
                2.4285714285714284,
                3.4285714285714284,
                4.428571428571429,
                5.428571428571429,
            ],
            all,
            "mean",
        )
        _assert_values(result.column("min"), [2, 1, 0.5, 1, 1.5, 2], all, "min")
        _assert_values(
            result.column("cmin"), [1, 0.5, 1, 1.5, 2, 2.5], all, "cmin"
        )
        _assert_values(result.column("max"), [2, 4, 6, 8, 10, 12], all, "max")
        _assert_values(result.column("cmax"), [4, 6, 8, 10, 12, 6], all, "cmax")
        _assert_values(
            result.column("var"),
            [
                0.0,
                0.2222222222222222,
                0.5306122448979592,
                0.5306122448979592,
                0.5306122448979592,
                0.5306122448979592,
            ],
            all,
            "var",
        )
        _assert_values(
            result.column("std"),
            [
                0.0,
                0.4714045207910317,
                0.7284313590846836,
                0.7284313590846836,
                0.7284313590846836,
                0.7284313590846836,
            ],
            all,
            "std",
        )
        _assert_values(
            result.column("median"),
            [1, 1.5, 2.25, 3.25, 4.25, 5.25],
            all,
            "median",
        )
        _assert_values(
            result.column("cmedian"),
            [1.5, 2.25, 3.25, 4.25, 5.25, 5.5],
            all,
            "cmedian",
        )
        _assert_values(
            result.column("q"), [1.0, 1.3, 1.9, 2.9, 3.9, 4.9], all, "q"
        )
        var full = all.copy()
        full[0] = False
        full[1] = False
        _assert_values(
            result.column("full"), [0, 0, 8.5, 12, 15.5, 19], full, "full"
        )


def test_weighted_quantile_methods_and_centered_even_windows() raises:
    var frame = DataFrame([Series("x", Column[Float64]([1, 2, 3, 4, 5, 6]))])
    var w3: List[Float64] = [0.5, 1.0, 2.0]
    var w4: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var all = List[Bool](length=6, fill=True)
    var methods: List[String] = [
        "nearest",
        "higher",
        "linear",
        "equiprobable",
    ]
    var trailing: List[List[Float64]] = [
        [1, 1, 2, 3, 4, 5],
        [1, 2, 2, 3, 4, 5],
        [1.0, 1.3, 1.9, 2.9, 3.9, 4.9],
        [1, 2, 2, 3, 4, 5],
    ]
    var centered: List[List[Float64]] = [
        [2, 2, 3, 4, 5, 5],
        [2, 3, 4, 5, 6, 6],
        [1.6, 2.3, 3.1, 4.1, 5.1, 5.333333333333333],
        [2, 3, 4, 5, 6, 6],
    ]
    for k in range(len(methods)):
        var result = frame.select_exprs(
            [
                col("x")
                .rolling_quantile(0.3, methods[k], 3, 1, weights=w3)
                .alias("t"),
                col("x")
                .rolling_quantile(
                    0.6, methods[k], 4, 1, center=True, weights=w4
                )
                .alias("c"),
            ]
        )
        _assert_values(result.column("t"), trailing[k], all, methods[k])
        _assert_values(result.column("c"), centered[k], all, methods[k] + " c")
    # One value: lower and midpoint are that value.
    var single = frame.select_exprs(
        [
            col("x")
            .rolling_quantile(0.3, "lower", 3, 1, weights=w3)
            .alias("l"),
            col("x")
            .rolling_quantile(0.3, "midpoint", 3, 1, weights=w3)
            .alias("m"),
        ]
    )
    _assert_values(single.column("l"), [1, 1, 1, 2, 3, 4], all, "lower")
    _assert_values(single.column("m"), [1, 1.5, 1.5, 2.5, 3.5, 4.5], all, "mid")


def test_weighted_windows_skip_nulls_and_keep_types() raises:
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [1, 2, 3, 4, 5], [True, False, True, True, True]
                ),
            ),
            Series("i", Column[Int32]([1, 2, 3, 4, 5])),
        ]
    )
    var w: List[Float64] = [1.0, 2.0, 3.0]
    var result = frame.select_exprs(
        [
            col("x").rolling_sum(3, 1, weights=w).alias("sum"),
            col("x").rolling_mean(3, 2, weights=w).alias("mean"),
            col("i").rolling_sum(3, weights=w).alias("isum"),
            col("x")
            .cast(DataType.FLOAT32)
            .rolling_max(3, weights=w)
            .alias("f32"),
            col("i").rolling_mean(3, weights=w).alias("imean"),
        ]
    )
    assert_true(result.column("isum").dtype() == DataType.FLOAT64)
    assert_true(result.column("f32").dtype() == DataType.FLOAT32)
    assert_true(result.column("imean").dtype() == DataType.FLOAT64)
    # Row 2's window [1, null, 3] with weights [1, 2, 3]: 1 + 9; row 1's
    # [1, null] takes the last two weights: 2.
    _assert_values(
        result.column("sum"),
        [3, 2, 10, 18, 26],
        [True, True, True, True, True],
        "sum",
    )
    _assert_values(
        result.column("mean"),
        [0, 0, 10.0 / 4.0, 18.0 / 5.0, 26.0 / 6.0],
        [False, False, True, True, True],
        "mean",
    )
    _assert_values(
        result.column("isum"),
        [0, 0, 14, 20, 26],
        [False, False, True, True, True],
        "isum",
    )


def test_weighted_windows_reject_bad_weights() raises:
    var frame = DataFrame([Series("x", Column[Float64]([1, 2, 3]))])
    var two: List[Float64] = [1.0, 2.0]
    var zero: List[Float64] = [1.0, -1.0, 0.0]
    with assert_raises(contains="weights must hold window_size values"):
        _ = frame.select_exprs([col("x").rolling_sum(3, weights=two)])
    with assert_raises(contains="weights must not sum to zero"):
        _ = frame.select_exprs([col("x").rolling_mean(3, weights=zero)])
    with assert_raises(contains="weights must not sum to zero"):
        _ = (
            frame.lazy()
            .select_exprs([col("x").rolling_median(3, weights=zero)])
            .collect()
        )
    # A sum may have weights summing to zero.
    var diff = frame.select_exprs([col("x").rolling_sum(3, weights=zero)])
    assert_equal(diff.column("x").cast(DataType.FLOAT64).get(2).float64(), -1.0)


def test_weighted_variance_of_an_infinite_value_is_nan() raises:
    var frame = DataFrame(
        [Series("x", Column[Float64]([FloatLiteral.infinity, 1, 2]))]
    )
    var w: List[Float64] = [2.0, 1.0]
    var result = frame.select_exprs(
        [
            col("x").rolling_var(2, 1, weights=w).alias("var"),
            col("x").rolling_std(2, 1, weights=w).alias("std"),
        ]
    )
    for name in ["var", "std"]:
        var column = result.column(name)
        assert_true(isnan(column.get(0).float64()))
        assert_true(isnan(column.get(1).float64()))
        assert_true(column.get(2).float64() > 0)


def test_weighted_median_of_one_infinite_value_is_that_value() raises:
    var frame = DataFrame(
        [Series("x", Column[Float64]([-FloatLiteral.infinity, 1]))]
    )
    var w: List[Float64] = [2.0]
    var result = frame.select_exprs([col("x").rolling_median(1, weights=w)])
    assert_equal(
        result.column("x").get(0).float64(), -Float64(FloatLiteral.infinity)
    )
    assert_equal(result.column("x").get(1).float64(), 1.0)


def test_weighted_quantile_keeps_equal_values_in_row_order() raises:
    # The window [-0.5, 0, 0] holds the same (value, weight) pairs under
    # both weight lists; only the order of the two zeros' weights differs.
    # Equal values keep their row order, so h = 2.75 is crossed by the
    # first zero's weight with [1, 3, 0.5] (midpoint of -0.5 and 0) and
    # only by the second zero's with [1, 0.5, 3] (#1540).
    var frame = DataFrame([Series("x", Column[Float64]([-0.5, 0, 0]))])
    var heavy_first: List[Float64] = [1.0, 3.0, 0.5]
    var light_first: List[Float64] = [1.0, 0.5, 3.0]
    var exprs: List[Expr] = [
        col("x")
        .rolling_quantile(0.5, "midpoint", 3, 3, weights=heavy_first)
        .alias("heavy"),
        col("x")
        .rolling_quantile(0.5, "midpoint", 3, 3, weights=light_first)
        .alias("light"),
        col("x")
        .rolling_quantile(0.5, "linear", 3, 3, weights=heavy_first)
        .alias("linear"),
    ]
    var valid: List[Bool] = [False, False, True]
    var eager = frame.select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    for result in [eager^, lazy^]:
        _assert_values(result.column("heavy"), [0, 0, -0.25], valid, "heavy")
        _assert_values(result.column("light"), [0, 0, 0.0], valid, "light")
        _assert_values(
            result.column("linear"),
            [0, 0, -0.5 + 1.75 / 3 * 0.5],
            valid,
            "linear",
        )


def _expected(text: String) raises -> Tuple[List[Float64], List[Bool]]:
    """Answers written as space-separated text: "N" null, "nan" NaN,
    otherwise a number."""
    var values = List[Float64]()
    var valid = List[Bool]()
    for part in text.split(" "):
        var item = String(part)
        valid.append(item != "N")
        if item == "N":
            values.append(0)
        elif item == "nan":
            values.append(Float64(FloatLiteral.nan))
        else:
            values.append(atof(item))
    return (values^, valid^)


def _moment_frame() raises -> DataFrame:
    var nan = Float64(FloatLiteral.nan)
    var x: List[Float64] = [1, 2, 0, 4, 9, nan, 3, 3, 3, 3]
    x += [7, 1, -2, 5.5, 0, 0, 8, 0.25, 6, 2]
    var valid = List[Bool]()
    var groups = List[Int64]()
    for row in range(20):
        valid.append(row != 2 and row != 14 and row != 15)
        groups.append(Int64(0 if row < 7 else (1 if row < 14 else 2)))
    return DataFrame(
        [
            Series("x", Column[Float64](x^, valid)),
            Series("g", Column[Int64](groups^)),
        ]
    )


def test_rolling_skew_and_kurtosis_match_polars() raises:
    # Answers from Polars 2.1 on the same column: nulls at rows 2, 14 and
    # 15, a NaN at row 5, and a run of equal values (rows 6-9).
    var frame = _moment_frame()
    var exprs: List[Expr] = [
        col("x").rolling_skew(3).alias("skew3"),
        col("x").rolling_skew(4, bias=False, min_samples=3).alias("skew4"),
        col("x").rolling_skew(5, min_samples=2, center=True).alias("skew5"),
        col("x").rolling_kurtosis(4).alias("kurt4"),
        col("x")
        .rolling_kurtosis(5, fisher=False, bias=False, min_samples=4)
        .alias("kurt5"),
        col("x").rolling_kurtosis(6, min_samples=1, center=True).alias("kurt6"),
        col("x").rolling_skew(3, min_samples=2).over("g").alias("skew_g"),
        col("x")
        .rolling_kurtosis(4, min_samples=2, center=True, bias=False)
        .over("g")
        .alias("kurt_g"),
    ]
    var answers = List[String]()
    answers.append(
        "N N N N N nan nan nan nan nan 0.7071067811865477 "
        + "0.3818017741606062 0.3818017741606063 0.2390631469295448 N N N N "
        + "-0.515671469856881 0.43719913621154627"
    )
    answers.append(
        "N N N 0.9352195295828243 1.1520696383139373 nan nan nan nan nan "
        + "1.9999999999999998 1.1293381149712478 0.3578561105052925 "
        + "-0.32323140755718455 0.5855827262813877 N N N "
        + "-1.2631319760603545 0.06097510353438768"
    )
    answers.append(
        "0.0 0.38180177416060623 0.7684172579878227 nan nan nan nan nan "
        + "1.5 0.867527617235709 0.07749157365286286 -0.23199462890624997 "
        + "-0.18661774016368216 0.2390631469295448 -0.5280049792181878 "
        + "-0.4028793303028583 -0.515671469856881 0.03520399243944403 "
        + "0.03520399243944403 0.43719913621154627"
    )
    answers.append(
        "N N N N N N nan nan nan nan -0.666666666666667 "
        + "-0.9030470914127426 -1.1656920077972714 -1.6043956043956045 N N "
        + "N N N -1.6630527598463543"
    )
    answers.append(
        "N N N N 4.5 nan nan nan nan nan 8.000000000000002 "
        + "5.916666666666666 3.859053497942386 2.0021514892578116 "
        + "-0.03296703296703285 N N N N -0.4728956988476569"
    )
    answers.append(
        "-2.0 -1.4999999999999996 -1.0 nan nan nan nan nan nan "
        + "0.3781212841854944 -0.38287752675386466 -0.8940448518015591 "
        + "-1.249462127685547 -1.6043956043956045 -1.5569271778547695 "
        + "-1.6767147810773617 -0.8723784846387752 -1.6630527598463543 "
        + "-1.6630527598463543 -1.6630527598463543"
    )
    answers.append(
        "N 0.0 0.0 0.0 0.0 nan nan N nan nan 0.7071067811865475 "
        + "0.3818017741606063 0.3818017741606063 0.2390631469295448 N N N "
        + "0.0 -0.515671469856881 0.43719913621154627"
    )
    answers.append(
        "N N N N N nan N N N 4.000000000000002 2.227146814404435 "
        + "0.25730994152046716 -3.032967032967033 N N N N N "
        + "-3.472895698847657 N"
    )
    var names: List[String] = [
        "skew3",
        "skew4",
        "skew5",
        "kurt4",
        "kurt5",
        "kurt6",
        "skew_g",
        "kurt_g",
    ]
    var eager = frame.select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    # Each column in chunks of its own.
    var chunked = chunk_layout(frame).select_exprs(exprs)
    for k in range(len(names)):
        var expected = _expected(answers[k])
        for result in [eager.copy(), lazy.copy(), chunked.copy()]:
            var column = result.column(names[k])
            assert_true(column.dtype() == DataType.FLOAT64)
            _assert_values(column, expected[0], expected[1], names[k])


def test_rolling_moments_types_chunks_and_errors() raises:
    var frame = DataFrame(
        [
            Series("i", Column[Int32]([1, 2, 3, 5, 8, 13])),
            Series("t", StringColumn(["a", "b", "c", "d", "e", "f"])),
        ]
    )
    var result = frame.select_exprs(
        [
            col("i").rolling_skew(3).alias("int"),
            col("i").cast(DataType.FLOAT32).rolling_kurtosis(4).alias("f32"),
            col("i").cast(DataType.FLOAT16).rolling_skew(3).alias("f16"),
        ]
    )
    assert_true(result.column("int").dtype() == DataType.FLOAT64)
    assert_true(result.column("f32").dtype() == DataType.FLOAT32)
    assert_true(result.column("f16").dtype() == DataType.FLOAT16)
    # Answers from Polars 2.1.
    var skew = _expected(
        "N N 0.0 0.38180177416060623 0.2390631469295448 0.29479962014482886"
    )
    _assert_values(result.column("int"), skew[0], skew[1], "int")
    var kurt = _expected(
        "N N N -1.1542857142857144 -1.238095238095238 -1.2048749247996273"
    )
    var f32 = result.column("f32").cast(DataType.FLOAT64)
    for row in range(3, 6):
        assert_true(abs(f32.get(row).float64() - kurt[0][row]) < 1e-6)
    # A chunked column gives the same answers.
    var chunked = chunk_layout(
        DataFrame([frame.column("i").cast(DataType.FLOAT64)])
    )
    var again = chunked.select_exprs([col("i").rolling_skew(3)])
    _assert_values(again.column("i"), skew[0], skew[1], "chunked")
    with assert_raises(contains="numeric"):
        _ = frame.select_exprs([col("t").rolling_skew(3)])
    with assert_raises(contains="window_size must be at least 1"):
        _ = frame.lazy().select_exprs([col("i").rolling_kurtosis(0)]).collect()


def test_rolling_skew_of_an_infinite_value_is_nan() raises:
    var inf = Float64(FloatLiteral.infinity)
    var frame = DataFrame([Series("x", Column[Float64]([1, inf, 2, 3, 4, 5]))])
    var result = frame.select_exprs(
        [
            col("x").rolling_skew(2, min_samples=1).alias("skew"),
            col("x").rolling_kurtosis(3).alias("kurt"),
        ]
    )
    # Polars: skew [nan, nan, nan, 0.0, 0.0, 0.0]; kurtosis [None, None,
    # nan, nan, -1.5, -1.5].
    var skew = _expected("nan nan nan 0.0 0.0 0.0")
    _assert_values(result.column("skew"), skew[0], skew[1], "skew")
    var kurt = _expected("N N nan nan -1.5 -1.5")
    _assert_values(result.column("kurt"), kurt[0], kurt[1], "kurt")


def _pair_frame() raises -> DataFrame:
    var nan = Float64(FloatLiteral.nan)
    var a: List[Float64] = [1, 2, 0, 4, 9, nan, 3, 3, 3, 3, 7, 1]
    var b: List[Float64] = [2, 1, 5, 0, 3, 2, 1, 4, 4, 6, 1, 0]
    var a_valid = List[Bool]()
    var b_valid = List[Bool]()
    var groups = List[Int64]()
    for row in range(12):
        a_valid.append(row != 2)
        b_valid.append(row != 3)
        groups.append(Int64(row // 6))
    return DataFrame(
        [
            Series("a", Column[Float64](a^, a_valid)),
            Series("b", Column[Float64](b^, b_valid)),
            Series("g", Column[Int64](groups^)),
        ]
    )


def test_rolling_corr_and_cov_match_polars() raises:
    # Answers from Polars 2.1: a null in a at row 2 and in b at row 3, a
    # NaN at row 5, and a constant run of a (rows 6-9).
    var frame = _pair_frame()
    var exprs: List[Expr] = [
        rolling_corr("a", "b", window_size=3).alias("corr3"),
        rolling_corr("a", "b", window_size=4, min_samples=2).alias("corr4"),
        rolling_cov(col("a"), col("b"), window_size=3).alias("cov3"),
        rolling_cov("a", "b", window_size=3, ddof=0, min_samples=1).alias(
            "cov3d0"
        ),
        rolling_cov("a", "b", window_size=3, min_samples=1).alias("cov3d1"),
        rolling_cov("a", "b", window_size=4, min_samples=2, ddof=3).alias(
            "cov4d3"
        ),
        rolling_corr("a", "b", window_size=3, min_samples=2)
        .over("g")
        .alias("corr_g"),
    ]
    var answers: List[String] = [
        "N N N N N N nan nan nan nan -0.9176629354822464"
        + " -0.033942211665106414",
        "N -1.0 -1.0 -1.0 1.0 nan nan nan nan nan -0.8892972917998875"
        + " -0.07214791053658227",
        "N N N N N N nan nan 0.0 0.0 -5.33333333333333"
        + " -0.33333333333333215",
        "0.0 -0.25 -0.25 0.0 0.0 nan nan nan 0.0 0.0 -3.5555555555555536"
        + " -0.22222222222222143",
        "nan -0.5 -0.5 nan nan nan nan nan 0.0 0.0 -5.33333333333333"
        + " -0.33333333333333215",
        "N 0.5 0.5 0.5 -7.0 nan nan nan nan 0.0 -11.0 -1.5",
        "N -1.0 -1.0 N N nan N nan nan nan -0.9176629354822466"
        + " -0.033942211665106414",
    ]
    var names: List[String] = [
        "corr3",
        "corr4",
        "cov3",
        "cov3d0",
        "cov3d1",
        "cov4d3",
        "corr_g",
    ]
    var eager = frame.select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    for k in range(len(names)):
        var expected = _expected(answers[k])
        for result in [eager.copy(), lazy.copy()]:
            var column = result.column(names[k])
            assert_true(column.dtype() == DataType.FLOAT64)
            _assert_values(column, expected[0], expected[1], names[k])


def test_rolling_corr_types_and_errors() raises:
    var frame = DataFrame(
        [
            Series("a", Column[Float32]([1, 2, 3, 5])),
            Series("i", Column[Int8]([1, 3, 2, 2])),
            Series("j", Column[Int32]([1, 3, 2, 2])),
            Series("s", Column[Int64]([1, 2, 3, 4])).cast(DataType.STRING),
        ]
    )
    var result = frame.select_exprs(
        [
            rolling_cov("a", "i", window_size=2).alias("f32"),
            rolling_cov("a", "j", window_size=2).alias("f64"),
            rolling_corr("a", "a", window_size=3).alias("self"),
        ]
    )
    # Polars: Float32 when Float32 holds both inputs, else Float64.
    assert_true(result.column("f32").dtype() == DataType.FLOAT32)
    assert_true(result.column("f64").dtype() == DataType.FLOAT64)
    # Polars: [None, None, 0.9999997615814209, 1.0000004768371582]; it
    # rounds intermediate means to Float32, these moments are Float64.
    var self_corr = result.column("self").cast(DataType.FLOAT64)
    assert_true(self_corr.get(1).is_null())
    for row in range(2, 4):
        assert_true(abs(self_corr.get(row).float64() - 1) < 1e-5)
    var cov = _expected("N 1.0 -0.5 0.0")
    _assert_values(result.column("f64"), cov[0], cov[1], "cov")
    with assert_raises(contains="two numeric expressions"):
        _ = frame.select_exprs([rolling_corr("a", "s", window_size=2)])
    with assert_raises(contains="window_size must be at least 1"):
        _ = (
            frame.lazy()
            .select_exprs([rolling_cov("a", "i", window_size=0)])
            .collect()
        )
