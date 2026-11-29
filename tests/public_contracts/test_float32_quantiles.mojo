"""A median or quantile of Float32 values is Float32 (it lies among or
between the values), in global, grouped, window and list reductions, eager
and lazy. Other numbers give Float64."""
# contract-group: reduce.global
# contract-group: reduce.grouped
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Expr, Series, col


def _frame(n: Int) raises -> DataFrame:
    """`n` rows: x is Float32 (every 7th null), g one of 3 groups, i the
    row as Int32."""
    var x = List[Float32](capacity=n)
    var valid = List[Bool](capacity=n)
    var g = List[Int64](capacity=n)
    var i = List[Int32](capacity=n)
    for r in range(n):
        x.append(Float32(r % 11) * Float32(0.5))
        valid.append(r % 7 != 3)
        g.append(Int64(r % 3))
        i.append(Int32(r))
    return DataFrame(
        [
            Series("x", Column[Float32](x^, valid^)),
            Series("g", Column[Int64](g^)),
            Series("i", Column[Int32](i^)),
        ]
    )


def _median(values: List[Float64]) -> Float64:
    var sorted = values.copy()
    sort(sorted)
    var n = len(sorted)
    if n % 2 == 1:
        return sorted[n // 2]
    return (sorted[n // 2 - 1] + sorted[n // 2]) / 2


def _valid_values(frame: DataFrame, group: Int) raises -> List[Float64]:
    """The valid x values of group `group` (-1 for all rows)."""
    var values = List[Float64]()
    var x = frame.column("x").rechunk()
    var g = frame.column("g").rechunk()
    for r in range(frame.height()):
        if group >= 0 and g.get(r).numeric[DType.int64]() != Int64(group):
            continue
        var cell = x.get(r)
        if not cell.is_null():
            values.append(Float64(cell.float32()))
    return values^


def _close(actual: Float64, expected: Float64, context: String) raises:
    assert_true(
        abs(actual - expected) <= 1e-6 * (1 + abs(expected)),
        context
        + ": observed "
        + String(actual)
        + ", expected "
        + String(expected),
    )


def _select(
    frame: DataFrame, exprs: List[Expr], lazy: Bool
) raises -> DataFrame:
    if lazy:
        return frame.lazy().select_exprs(exprs).collect()
    return frame.select_exprs(exprs)


def test_global_median_and_quantile_of_float32_are_float32() raises:
    for n in [5, 4000]:
        var frame = _frame(n)
        var expected = _median(_valid_values(frame, -1))
        for lazy in [False, True]:
            var out = _select(
                frame,
                [
                    col("x").median().alias("median"),
                    col("x").quantile(0.5, "linear").alias("linear"),
                    col("x").quantile(0.5, "midpoint").alias("midpoint"),
                    col("x").quantile(0.3, "nearest").alias("nearest"),
                    col("i").median().alias("int_median"),
                    col("x").mean().alias("mean"),
                ],
                lazy,
            )
            for name in ["median", "linear", "midpoint", "nearest"]:
                assert_equal(out.column(name).dtype(), DataType.FLOAT32)
            # Integers and means are unchanged.
            assert_equal(out.column("int_median").dtype(), DataType.FLOAT64)
            assert_equal(out.column("mean").dtype(), DataType.FLOAT64)
            _close(Float64(out.item(0, "median").float32()), expected, "median")
            _close(Float64(out.item(0, "linear").float32()), expected, "linear")


def test_grouped_median_and_quantile_of_float32_are_float32() raises:
    for n in [9, 30000]:
        var frame = _frame(n)
        for lazy in [False, True]:
            var exprs: List[Expr] = [
                col("x").median().alias("median"),
                col("x").quantile(0.25, "linear").alias("q"),
            ]
            var out = (
                frame.lazy()
                .group_by("g")
                .agg(exprs)
                .collect() if lazy else frame.group_by("g")
                .agg(exprs)
            ).sort("g")
            assert_equal(out.column("median").dtype(), DataType.FLOAT32)
            assert_equal(out.column("q").dtype(), DataType.FLOAT32)
            for group in range(3):
                _close(
                    Float64(out.item(group, "median").float32()),
                    _median(_valid_values(frame, group)),
                    "group " + String(group),
                )
            var each = (
                frame.lazy()
                .group_by("g")
                .median()
                .collect() if lazy else frame.group_by("g")
                .median()
            ).sort("g")
            assert_equal(each.column("x").dtype(), DataType.FLOAT32)
            _close(
                Float64(each.item(1, "x").float32()),
                _median(_valid_values(frame, 1)),
                "GroupBy.median",
            )


def test_window_and_list_medians_of_float32_are_float32() raises:
    var frame = _frame(12)
    for lazy in [False, True]:
        var out = _select(
            frame,
            [
                col("x").median().over("g").alias("over"),
                col("x").implode().list().median().alias("list"),
            ],
            lazy,
        )
        assert_equal(out.column("over").dtype(), DataType.FLOAT32)
        assert_equal(out.column("list").dtype(), DataType.FLOAT32)
        _close(
            Float64(out.item(1, "over").float32()),
            _median(_valid_values(frame, 1)),
            "over",
        )
        _close(
            Float64(out.item(0, "list").float32()),
            _median(_valid_values(frame, -1)),
            "list",
        )
    var series = frame.column("x")
    _close(
        Float64(series.median().float32()),
        _median(_valid_values(frame, -1)),
        "Series.median",
    )
