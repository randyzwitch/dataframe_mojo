"""approx_quantile: a mergeable sketch read within its documented bound."""
# contract-group: expr.approx_quantile
from std.math import sqrt, pi
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Expr, Series, col
from tests.support.coverage_generators import chunk_layout, offset_layout


def _floats(series: Series) raises -> List[Float64]:
    var wide = series.cast(DataType.FLOAT64).rechunk()
    ref column = wide._data[Column[Float64]]
    var out = List[Float64]()
    for i in range(len(column)):
        out.append(column._get(i) if column._valid(i) else -1e300)
    return out^


def _within(
    sorted: List[Float64], q: Float64, value: Float64, label: String
) raises:
    """`value` lies between the values at ranks q -/+ the bound (plus one
    row either way for interpolation)."""
    var n = len(sorted)
    var slack = pi * sqrt(q * (1 - q)) / 100.0 * Float64(n) + 1
    var rank = q * Float64(n - 1)
    var lo = max(0, Int(rank - slack))
    var hi = min(n - 1, Int(rank + slack) + 1)
    assert_true(
        sorted[lo] <= value and value <= sorted[hi],
        label
        + ": "
        + String(value)
        + " outside ["
        + String(sorted[lo])
        + ", "
        + String(sorted[hi])
        + "]",
    )


def test_approx_quantile_small_groups_select_agg_and_over() raises:
    var frame = DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 1, 2, 2, 3])),
            Series(
                "i",
                Column[Int32](
                    [5, 1, 3, 10, 0, 7], [True, True, True, True, True, False]
                ),
            ),
            Series("f", Column[Float32]([0.5, 1.5, 2.5, -1.0, 4.0, 9.0])),
        ]
    )
    var exprs: List[Expr] = [
        col("i").approx_quantile(0.5).alias("med"),
        col("i").approx_quantile(0.0).alias("lo"),
        col("i").approx_quantile(1.0).alias("hi"),
        col("f").approx_quantile(0.5).alias("fmed"),
    ]
    for source in [frame.copy(), offset_layout(frame), chunk_layout(frame)]:
        for result in [
            source.group_by("g").agg(exprs).sort("g"),
            source.lazy()
            .group_by("g")
            .agg(exprs)
            .sort("g")
            .collect(batch_size=2),
        ]:
            assert_equal(result.column("med").dtype(), DataType.INT32)
            assert_equal(result.column("fmed").dtype(), DataType.FLOAT32)
            var med = _floats(result.column("med"))
            assert_equal(med[0], 3)
            assert_true(med[1] >= 0 and med[1] <= 10)
            assert_equal(med[2], -1e300)
            var lo = _floats(result.column("lo"))
            var hi = _floats(result.column("hi"))
            assert_equal(lo[0], 1)
            assert_equal(hi[0], 5)
            assert_equal(lo[1], 0)
            assert_equal(hi[1], 10)
            assert_equal(_floats(result.column("fmed"))[0], 1.5)
        var whole = source.lazy().select_exprs(exprs).collect(batch_size=2)
        assert_equal(_floats(whole.column("med"))[0], 3)
        var window = source.select(
            col("i").approx_quantile(0.5).over("g").alias("w")
        )
        var w = _floats(window.column("w"))
        assert_equal(w[0], 3)
        assert_equal(w[2], 3)
        assert_equal(w[5], -1e300)
    with assert_raises(contains="quantile must be between 0 and 1"):
        _ = frame.select(col("i").approx_quantile(1.5))
    with assert_raises(contains="approx_quantile requires a numeric"):
        _ = DataFrame([Series("s", Column[String](["a"]))]).select(
            col("s").approx_quantile(0.5)
        )


def test_approx_quantile_large_input_stays_within_bound() raises:
    var n = 24000
    var values = List[Float64](capacity=n)
    var groups = List[Int64](capacity=n)
    for row in range(n):
        # A skewed, shuffled distribution.
        var u = Float64((row * 2654435761) % 1000003) / 1000003.0
        values.append(u * u * 1000.0)
        groups.append(Int64(row % 3))
    var frame = DataFrame(
        [
            Series("g", Column[Int64](groups^)),
            Series("x", Column[Float64](values.copy())),
        ]
    )
    var all_sorted = values.copy()
    sort(all_sorted)
    for q in [0.01, 0.5, 0.999]:
        var expr = col("x").approx_quantile(q).alias("a")
        for result in [
            frame.select(expr),
            frame.lazy().select(expr).collect(batch_size=1024),
        ]:
            _within(all_sorted, q, _floats(result.column("a"))[0], String(q))
        var grouped = (
            frame.lazy()
            .group_by("g")
            .agg(expr)
            .sort("g")
            .collect(batch_size=999)
        )
        var got = _floats(grouped.column("a"))
        for g in range(3):
            var part = List[Float64]()
            for row in range(g, n, 3):
                part.append(values[row])
            sort(part)
            _within(part, q, got[g], String(q) + " group " + String(g))
