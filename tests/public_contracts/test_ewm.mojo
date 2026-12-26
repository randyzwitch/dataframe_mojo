"""Exponentially weighted means, variances, deviations and sums, by row and
over a time index."""
# contract-group: expr.rolling_quantiles
from std.math import abs, isnan, sqrt
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Expr, Series, col
from tests.support.coverage_generators import chunk_layout


def _assert_values(
    column: Series, expected: List[Float64], valid: List[Bool], label: String
) raises:
    var floats = column.cast(DataType.FLOAT64)
    assert_equal(len(floats), len(expected), label)
    for row in range(len(expected)):
        var item = floats.get(row)
        assert_equal(
            item.is_null(), not valid[row], label + " row " + String(row)
        )
        if valid[row]:
            var e = expected[row]
            assert_true(
                abs(item.float64() - e) <= 1e-9 * (1 + abs(e)),
                label
                + " row "
                + String(row)
                + ": "
                + String(item.float64())
                + " != "
                + String(e),
            )


def test_ewm_functions_match_polars_with_nulls() raises:
    # Values 1, null, 3, 4, null, 6 with alpha 0.5 (Polars 2.0 answers).
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [1, 0, 3, 4, 0, 6], [True, False, True, True, False, True]
                ),
            )
        ]
    )
    var present: List[Bool] = [True, False, True, True, False, True]
    var exprs: List[Expr] = [
        col("x").ewm_mean(alpha=0.5).alias("mean"),
        col("x").ewm_mean(alpha=0.5, ignore_nulls=True).alias("ignored"),
        col("x").ewm_mean(alpha=0.5, adjust=False).alias("plain"),
        col("x").ewm_std(alpha=0.5).alias("std"),
        col("x").ewm_var(alpha=0.5, bias=True, min_samples=2).alias("var"),
        col("x").ewm_sum(alpha=0.5).alias("sum"),
        col("x").ewm_mean(com=1).alias("com"),
        col("x").ewm_mean(span=3).alias("span"),
    ]
    var eager = chunk_layout(frame).select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    for result in [eager.copy(), lazy^]:
        var mean: List[Float64] = [
            1.0,
            0,
            2.6,
            3.4615384615384617,
            0,
            5.266666666666667,
        ]
        _assert_values(result.column("mean"), mean, present, "mean")
        _assert_values(result.column("com"), mean, present, "com")
        _assert_values(result.column("span"), mean, present, "span")
        _assert_values(
            result.column("ignored"),
            [
                1.0,
                0,
                2.333333333333333,
                3.2857142857142856,
                0,
                4.733333333333333,
            ],
            present,
            "ignored",
        )
        _assert_values(
            result.column("plain"),
            [
                1.0,
                0,
                2.333333333333333,
                3.1666666666666665,
                0,
                5.055555555555555,
            ],
            present,
            "plain",
        )
        _assert_values(
            result.column("std"),
            [
                0,
                0,
                1.4142135623730951,
                1.1677484162422844,
                0,
                1.834452886095565,
            ],
            [False, False, True, True, False, True],
            "std",
        )
        _assert_values(
            result.column("var"),
            [0, 0, 0.64, 0.7100591715976331, 0, 1.5288888888888887],
            [False, False, True, True, False, True],
            "var",
        )
        _assert_values(
            result.column("sum"),
            [1.0, 0, 3.25, 5.625, 0, 7.40625],
            present,
            "sum",
        )


def test_ewm_restarts_per_partition_and_keeps_float32() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Float64]([1, 10, 3, 20, 5, 30])),
            Series("g", Column[Int64]([0, 1, 0, 1, 0, 1])),
            Series("i", Column[Int32]([1, 10, 3, 20, 5, 30])),
        ]
    )
    var all = List[Bool](length=6, fill=True)
    var result = frame.select_exprs(
        [
            col("x").ewm_mean(alpha=0.5).over("g").alias("g"),
            col("x").cast(DataType.FLOAT32).ewm_mean(alpha=0.5).alias("f32"),
            col("i").ewm_mean(alpha=0.5).alias("i32"),
        ]
    )
    assert_true(result.column("f32").dtype() == DataType.FLOAT32)
    assert_true(result.column("i32").dtype() == DataType.FLOAT64)
    # Group 0: 1, 3, 5 -> 1, 7/3, 27/7; group 1: 10, 20, 30.
    _assert_values(
        result.column("g"),
        [1.0, 10.0, 7.0 / 3.0, 50.0 / 3.0, 27.0 / 7.0, 170.0 / 7.0],
        all,
        "grouped",
    )


def test_ewm_by_decays_with_elapsed_time() raises:
    # Days 1, 2, 4, 3, 9 (out of order), half-life 2 days (Polars 2.0).
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 1, 3, 2, 8])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Float64](
                    [5, 1, 4, 0, 2], [True, True, True, False, True]
                ),
            ),
        ]
    )
    var present: List[Bool] = [True, True, True, False, True]
    var exprs: List[Expr] = [
        col("x").ewm_mean_by("t", "2d").alias("mean"),
        col("x").ewm_sum_by(col("t"), "48h").alias("sum"),
    ]
    var eager = frame.select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    for result in [eager.copy(), lazy^]:
        _assert_values(
            result.column("mean"),
            [5.0, 3.8284271247461903, 3.914213562373095, 0, 2.3383883476483183],
            present,
            "mean",
        )
        _assert_values(
            result.column("sum"),
            [5.0, 4.535533905932738, 6.267766952966369, 0, 3.107995128834866],
            present,
            "sum",
        )


def test_ewm_rejects_bad_options() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Float64]([1, 2, 3])),
            Series("t", Column[Int64]([0, 1, 2])).with_dtype(DataType.DATE),
        ]
    )
    with assert_raises(contains="one of com, span, half_life or alpha"):
        _ = frame.select_exprs([col("x").ewm_mean()])
    with assert_raises(contains="one of com, span, half_life or alpha"):
        _ = frame.select_exprs([col("x").ewm_mean(com=1, alpha=0.5)])
    with assert_raises(contains="alpha"):
        _ = frame.select_exprs([col("x").ewm_mean(alpha=1.5)])
    with assert_raises(contains="span"):
        _ = frame.lazy().select_exprs([col("x").ewm_std(span=0.5)]).collect()
    with assert_raises(contains="half_life"):
        _ = frame.select_exprs([col("x").ewm_mean_by("t", "1mo")])


def test_ewm_deviation_of_large_close_values() raises:
    """The deviation does not depend on where the values lie: values near
    1.8e19 that differ by thousands give what the differences alone give."""
    var steps: List[Float64] = [0, 30, 7, 45, 3, 3, 60, 12, 0, 51]
    var near = List[Float64]()
    var far = List[Float64]()
    for step in steps:
        # Multiples of 2048, the gap between doubles there: sums are exact.
        near.append(step * 2048)
        far.append(Float64(1 << 60) * 15.5 + step * 2048)
    var frame = DataFrame(
        [
            Series("near", Column[Float64](near^)),
            Series("far", Column[Float64](far^)),
        ]
    )
    for alpha in [0.1, 0.5, 0.9]:
        for adjust in [False, True]:
            var result = frame.select_exprs(
                [
                    col("near")
                    .ewm_std(alpha=alpha, adjust=adjust)
                    .alias("near"),
                    col("far").ewm_std(alpha=alpha, adjust=adjust).alias("far"),
                ]
            )
            for row in range(1, len(steps)):
                var expected = result.item(row, "near").float64()
                var actual = result.item(row, "far").float64()
                assert_true(
                    abs(actual - expected) <= 1e-12 * expected,
                    String(actual) + " != " + String(expected),
                )


def test_ewm_variance_after_a_value_that_is_not_finite() raises:
    """No spread is defined around a mean that is not finite: NaN from the
    second value on."""
    var inf = Float64(1) / Float64(0)
    var examples: List[List[Float64]] = [[1, inf, 2, 3], [inf, 1, 2, 3]]
    for values in examples:
        var result = Series("x", Column[Float64](values.copy())).ewm_var(
            alpha=0.5, bias=True
        )
        assert_equal(result.get(0).float64(), 0)
        for row in range(1, 4):
            assert_true(isnan(result.get(row).float64()))


def _spread_frame(scale: Float64) raises -> DataFrame:
    """1, 2, null, 4, 9, 3 times `scale`, in Float64 and in Float32."""
    var base: List[Float64] = [1, 2, 0, 4, 9, 3]
    var valid: List[Bool] = [True, True, False, True, True, True]
    var wide = List[Float64]()
    var narrow = List[Float32]()
    for value in base:
        wide.append(value * scale)
        narrow.append(Float32(value * scale))
    return DataFrame(
        [
            Series("x", Column[Float64](wide^, valid.copy())),
            Series("n", Column[Float32](narrow^, valid.copy())),
            Series("g", Column[Int64]([0, 0, 0, 0, 0, 0])),
        ]
    )


def _spread_exprs(name: String) raises -> List[Expr]:
    var x = col(name)
    return [
        x.ewm_std(alpha=0.5).alias("std"),
        x.ewm_std(alpha=0.3, adjust=False, bias=True).alias("plain"),
        x.ewm_std(alpha=0.5, ignore_nulls=True, min_samples=2).alias("skip"),
        x.ewm_std(alpha=0.5).over("g").alias("over"),
        x.ewm_var(alpha=0.5).alias("var"),
        x.ewm_var(alpha=0.3, adjust=False, bias=True).alias("plain_var"),
    ]


def _assert_scaled(
    result: DataFrame,
    unit: DataFrame,
    name: String,
    factor: Float64,
    tolerance: Float64,
    label: String,
) raises:
    """`result`'s column is `unit`'s times `factor`, nulls where it has."""
    var wanted = unit.column(name).cast(DataType.FLOAT64)
    var found = result.column(name).cast(DataType.FLOAT64)
    for row in range(unit.height()):
        var expected = wanted.get(row)
        var actual = found.get(row)
        var place = label + " " + name + " row " + String(row)
        assert_equal(actual.is_null(), expected.is_null(), place)
        if expected.is_null():
            continue
        var e = expected.float64() * factor
        var a = actual.float64()
        assert_true(
            abs(a - e) <= tolerance * abs(e),
            place + ": " + String(a) + " != " + String(e),
        )


def test_ewm_deviation_and_variance_at_any_scale() raises:
    """A deviation is as large as the values, so it is right wherever they
    fit, though their squares do not; a variance wherever it fits."""
    var unit = _spread_frame(1).select_exprs(_spread_exprs("x"))
    assert_true(abs(unit.item(1, "std").float64() - 0.7071067811865476) < 1e-15)
    for scale in [1e-300, 1e-200, 1e-150, 1.0, 1e150, 1e200, 1e300]:
        var frame = _spread_frame(scale)
        var label = "scale " + String(scale)
        var eager = chunk_layout(frame).select_exprs(_spread_exprs("x"))
        var lazy = frame.lazy().select_exprs(_spread_exprs("x")).collect()
        for result in [eager.copy(), lazy^]:
            for name in ["std", "plain", "skip", "over"]:
                _assert_scaled(result, unit, name, scale, 1e-12, label)
            if scale >= 1e-150 and scale <= 1e150:
                for name in ["var", "plain_var"]:
                    _assert_scaled(
                        result, unit, name, scale * scale, 1e-12, label
                    )
        var column = frame.column("x").ewm_std(alpha=0.5).rename("std")
        _assert_scaled(DataFrame([column^]), unit, "std", scale, 1e-12, label)
    # A variance that does not fit is infinite or zero, not NaN.
    var huge = _spread_frame(1e200).column("x").ewm_var(alpha=0.5)
    var tiny = _spread_frame(1e-200).column("x").ewm_var(alpha=0.5)
    for row in [1, 3, 4, 5]:
        assert_true(huge.get(row).float64() > 1e308, "huge variance")
        assert_equal(tiny.get(row).float64(), 0, "tiny variance")


def test_ewm_deviation_at_any_scale_in_float32() raises:
    """Float32 squares leave its range past about 1e19 and under 1e-19."""
    var unit = _spread_frame(1).select_exprs(_spread_exprs("n"))
    assert_true(unit.column("std").dtype() == DataType.FLOAT32)
    for scale in [1e-38, 1e-30, 1e-12, 1.0, 1e12, 1e30, 1e37]:
        var frame = _spread_frame(scale)
        var label = "float32 scale " + String(scale)
        var eager = chunk_layout(frame).select_exprs(_spread_exprs("n"))
        var lazy = frame.lazy().select_exprs(_spread_exprs("n")).collect()
        for result in [eager.copy(), lazy^]:
            assert_true(result.column("std").dtype() == DataType.FLOAT32)
            for name in ["std", "plain", "skip", "over"]:
                _assert_scaled(result, unit, name, scale, 1e-5, label)
            if scale >= 1e-12 and scale <= 1e12:
                for name in ["var", "plain_var"]:
                    _assert_scaled(
                        result, unit, name, scale * scale, 1e-5, label
                    )


def test_ewm_deviation_scales_each_partition_on_its_own() raises:
    """Partitions of very different sizes in one column, values of very
    different sizes in one partition, zeros, and an infinity among large
    values."""
    var base: List[Float64] = [1, 2, 4, 9, 3]
    var scales: List[Float64] = [1e250, 1, 1e-250, 0]
    var values = List[Float64]()
    var groups = List[Int64]()
    for row in range(len(base)):
        for g in range(len(scales)):
            values.append(base[row] * scales[g])
            groups.append(Int64(g))
    var frame = DataFrame(
        [
            Series("x", Column[Float64](values^)),
            Series("g", Column[Int64](groups^)),
        ]
    )
    var unit = Series("x", Column[Float64](base.copy())).ewm_std(alpha=0.5)
    var exprs: List[Expr] = [col("x").ewm_std(alpha=0.5).over("g").alias("s")]
    var eager = chunk_layout(frame).select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    for result in [eager.copy(), lazy^]:
        for row in range(1, len(base)):
            for g in range(len(scales)):
                var e = unit.get(row).float64() * scales[g]
                var a = result.item(row * len(scales) + g, "s").float64()
                assert_true(
                    abs(a - e) <= 1e-12 * e,
                    "group "
                    + String(g)
                    + " row "
                    + String(row)
                    + ": "
                    + String(a)
                    + " != "
                    + String(e),
                )
    # Small values beside large ones count for nothing against them, and
    # the deviation is that of the large ones.
    var mixed = Series(
        "x", Column[Float64]([1e200, 1e-200, 4e200, 1.0, 3e200])
    ).ewm_std(alpha=0.5)
    var alone = Series("x", Column[Float64]([1.0, 0, 4, 0, 3])).ewm_std(
        alpha=0.5
    )
    for row in range(1, 5):
        var e = alone.get(row).float64() * 1e200
        var a = mixed.get(row).float64()
        assert_true(abs(a - e) <= 1e-12 * e, String(a) + " != " + String(e))
    # Before an infinity the large values still have their deviation; from
    # it on there is none.
    var inf = Float64(1) / Float64(0)
    var broken = Series(
        "x", Column[Float64]([1e200, 2e200, inf, 4e200])
    ).ewm_std(alpha=0.5)
    var e = unit.get(1).float64() * 1e200
    assert_true(abs(broken.get(1).float64() - e) <= 1e-12 * e)
    assert_true(isnan(broken.get(2).float64()))
    assert_true(isnan(broken.get(3).float64()))
