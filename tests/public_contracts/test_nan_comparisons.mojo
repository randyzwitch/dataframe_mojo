"""Float comparisons use one total order: NaN equals NaN and is greater than
every other value, infinity included, and -0.0 equals 0.0. Every surface
that compares (operators, filter, when, is_between, is_in, list filter,
inequality joins, Parquet pruning) agrees, eagerly and lazily."""
# contract-group: table.filter
# contract-group: table.join
from std.math import isnan
from std.os import getenv, mkdir
from std.os.path import exists
from std.testing import assert_equal, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    element,
    lit,
    read_parquet,
    scan_parquet,
    when,
    write_parquet,
)
from tests.support.group_strategy_reference import ScopedEnvironment

comptime NAN = Float64(FloatLiteral.nan)
comptime INF = Float64(FloatLiteral.infinity)


def _floats(
    name: String, values: List[Float64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Float64](values.copy(), valid))


def _sample() raises -> DataFrame:
    """Pairs covering NaN against NaN, NaN against numbers and infinity,
    signed zeros, and a null."""
    return DataFrame(
        [
            _floats(
                "a",
                [1.0, NAN, 3.0, 0.0, INF, -0.0, NAN],
                [True, True, True, False, True, True, True],
            ),
            _floats(
                "b",
                [NAN, NAN, 1.0, 2.0, NAN, 0.0, INF],
                [True, True, True, True, True, True, True],
            ),
        ]
    )


def _flags(frame: DataFrame, name: String) raises -> String:
    """A column of Booleans as a string: T, F, or . for null."""
    var column = frame.column(name)
    var out = String()
    for row in range(len(column)):
        var item = column.get(row)
        if item.is_null():
            out += "."
        elif item.bool():
            out += "T"
        else:
            out += "F"
    return out


def _both(frame: DataFrame, exprs: List[Expr]) raises -> List[DataFrame]:
    """`exprs` selected eagerly and lazily."""
    return [
        frame.select_exprs(exprs),
        frame.lazy().select_exprs(exprs).collect(),
    ]


def test_column_comparisons_follow_the_total_order() raises:
    var a = col("a")
    var b = col("b")
    var exprs: List[Expr] = [
        (a > b).alias("gt"),
        (a < b).alias("lt"),
        (a >= b).alias("ge"),
        (a <= b).alias("le"),
        (a == b).alias("eq"),
        (a != b).alias("ne"),
    ]
    for f32 in [False, True]:
        var frame = _sample()
        if f32:
            frame = DataFrame(
                [
                    frame.column("a").cast(DataType.FLOAT32),
                    frame.column("b").cast(DataType.FLOAT32),
                ]
            )
        for result in _both(frame, exprs):
            assert_equal(_flags(result, "gt"), "FFT.FFT")
            assert_equal(_flags(result, "lt"), "TFF.TFF")
            assert_equal(_flags(result, "ge"), "FTT.FTT")
            assert_equal(_flags(result, "le"), "TTF.TTF")
            assert_equal(_flags(result, "eq"), "FTF.FTF")
            assert_equal(_flags(result, "ne"), "TFT.TFT")


def test_literal_comparisons_follow_the_total_order() raises:
    var a = col("a")
    var exprs: List[Expr] = [
        (a > 2.0).alias("gt"),
        (a <= INF).alias("le_inf"),
        (a == NAN).alias("eq_nan"),
        (a < NAN).alias("lt_nan"),
        (a >= NAN).alias("ge_nan"),
        (a != NAN).alias("ne_nan"),
        (lit(2.0) < a).alias("flipped"),
    ]
    for result in _both(_sample(), exprs):
        # a = [1, NaN, 3, null, inf, -0.0, NaN]
        assert_equal(_flags(result, "gt"), "FTT.TFT")
        assert_equal(_flags(result, "le_inf"), "TFT.TTF")
        assert_equal(_flags(result, "eq_nan"), "FTF.FFT")
        assert_equal(_flags(result, "lt_nan"), "TFT.TTF")
        assert_equal(_flags(result, "ge_nan"), "FTF.FFT")
        assert_equal(_flags(result, "ne_nan"), "TFT.TTF")
        assert_equal(_flags(result, "flipped"), "FTT.TFT")


def test_when_is_between_and_is_in() raises:
    var a = col("a")
    var exprs: List[Expr] = [
        when(a > 2.0)
        .then(lit(Int64(1)))
        .otherwise(lit(Int64(0)))
        .alias("when"),
        a.is_between(lit(2.0), lit(NAN)).alias("between"),
        a.is_between(lit(2.0), lit(INF)).alias("finite"),
        a.is_in([lit(NAN), lit(1.0)]).alias("in"),
    ]
    for result in _both(_sample(), exprs):
        var chosen = result.column("when")
        var expected: List[Int64] = [0, 1, 1, 0, 1, 0, 1]
        for row in range(len(expected)):
            assert_equal(chosen.get(row).int64(), expected[row])
        assert_equal(_flags(result, "between"), "FTT.TFT")
        assert_equal(_flags(result, "finite"), "FFT.TFF")
        assert_equal(_flags(result, "in"), "TTF.FFT")


def _sorted_floats(frame: DataFrame, name: String) raises -> List[Float64]:
    """The column's valid values, ascending with NaN last."""
    var column = frame.sort([name]).column(name)
    var out = List[Float64]()
    for row in range(len(column)):
        var item = column.get(row)
        if not item.is_null():
            out.append(item.float64())
    return out^


def _same_floats(actual: List[Float64], expected: List[Float64]) raises:
    assert_equal(len(actual), len(expected))
    for i in range(len(expected)):
        if isnan(expected[i]):
            assert_true(isnan(actual[i]))
        else:
            assert_equal(actual[i], expected[i])


def test_filters_keep_nan_above_every_number() raises:
    var a = col("a")
    var source = _sample()
    var cases: List[Expr] = [
        a > 2.0,
        (a > 2.0) & (a != 3.0),
        (a >= 2.0) & (a < NAN),
        a == NAN,
        a <= INF,
        a > col("b"),
    ]
    var expected: List[List[Float64]] = [
        [3.0, INF, NAN, NAN],
        [INF, NAN, NAN],
        [3.0, INF],
        [NAN, NAN],
        [-0.0, 1.0, 3.0, INF],
        [3.0, NAN],
    ]
    for threads in ["1", "8"]:
        var workers = ScopedEnvironment("DATAFRAME_THREADS", threads)
        for k in range(len(cases)):
            var eager = source.filter(cases[k])
            var lazy = source.lazy().filter(cases[k]).collect()
            _same_floats(_sorted_floats(eager, "a"), expected[k])
            _same_floats(_sorted_floats(lazy, "a"), expected[k])
        _ = workers^


def test_long_columns_match_a_scalar_model() raises:
    """Enough rows for full SIMD lanes, several morsels and both thread
    counts, against a row-at-a-time model of the order."""
    var n = 5000
    var xs = List[Float64](capacity=n)
    var ys = List[Float64](capacity=n)
    for i in range(n):
        xs.append(NAN if i % 7 == 3 else Float64((i * 37) % 11) - 5.0)
        ys.append(NAN if i % 5 == 1 else Float64((i * 13) % 9) - 4.0)
    var valid = List[Bool](length=n, fill=True)
    for i in range(0, n, 17):
        valid[i] = False
    var frame = DataFrame([_floats("x", xs, valid), _floats("y", ys, valid)])

    def less(p: Float64, q: Float64) -> Bool:
        if isnan(q):
            return not isnan(p)
        return p < q

    def equal(p: Float64, q: Float64) -> Bool:
        return (isnan(p) and isnan(q)) or p == q

    var x = col("x")
    var y = col("y")
    var predicates: List[Expr] = [x < y, x <= y, x > y, x >= y, x == y, x != y]
    for threads in ["1", "8"]:
        var workers = ScopedEnvironment("DATAFRAME_THREADS", threads)
        for op in range(6):
            var count = 0
            for i in range(n):
                if not valid[i]:
                    continue
                var p = xs[i]
                var q = ys[i]
                var keep = (
                    less(p, q) if op
                    == 0 else (less(p, q) or equal(p, q)) if op
                    == 1 else less(q, p) if op
                    == 2 else not less(p, q) if op
                    == 3 else equal(p, q) if op
                    == 4 else not equal(p, q)
                )
                count += Int(keep)
            var eager = frame.filter(predicates[op])
            var lazy = frame.lazy().filter(predicates[op]).collect()
            assert_equal(eager.height(), count, "op " + String(op))
            assert_equal(lazy.height(), count, "op " + String(op))
            var flags = frame.select_exprs([predicates[op].alias("f")])
            var trues = 0
            for i in range(n):
                var item = flags.column("f").get(i)
                trues += Int(not item.is_null() and item.bool())
            assert_equal(trues, count, "select op " + String(op))
        _ = workers^


def test_list_filter_keeps_nan_above_a_bound() raises:
    var frame = DataFrame([_floats("x", [1.0, NAN, 3.0], [True, True, True])])
    var e = element()
    var listed = frame.select_exprs([col("x").implode().alias("l")])
    var outs: List[DataFrame] = [
        listed.select_exprs([col("l").list().filter(e > 2.0).alias("f")]),
        listed.lazy()
        .select_exprs([col("l").list().filter(e > 2.0).alias("f")])
        .collect(),
    ]
    for result in outs:
        var kept = (
            result.select_exprs([col("f").explode()])
            .column("f")
            .cast(DataType.FLOAT64)
        )
        assert_equal(len(kept), 2)
        assert_true(isnan(kept.get(0).float64()))
        assert_equal(kept.get(1).float64(), 3.0)


def test_inequality_join_matches_nan_as_the_largest_key() raises:
    var left = DataFrame([_floats("k", [1.0, NAN, 2.0], [True, True, True])])
    var right = DataFrame(
        [
            _floats("k2", [NAN, 2.0], [True, True]),
            Series("v", Column[Int64]([1, 2])),
        ]
    )
    for threads in ["1", "8"]:
        var workers = ScopedEnvironment("DATAFRAME_THREADS", threads)
        var predicates: List[Expr] = [col("k") >= col("k2")]
        var eager = left.join_where(right, predicates)
        var lazy = left.lazy().join_where(right.lazy(), predicates).collect()
        for result in [eager^, lazy^]:
            # (NaN, NaN), (NaN, 2) and (2, 2).
            assert_equal(result.height(), 3)
            var v = result.sort(["v", "k"]).column("v")
            assert_equal(v.get(0).int64(), 1)
            assert_equal(v.get(1).int64(), 2)
            assert_equal(v.get(2).int64(), 2)
        var strict: List[Expr] = [col("k") > col("k2")]
        # Only NaN > 2.
        assert_equal(left.join_where(right, strict).height(), 1)
        assert_equal(
            left.lazy().join_where(right.lazy(), strict).collect().height(), 1
        )
        _ = workers^


def test_parquet_row_groups_holding_nan_are_not_pruned() raises:
    var root = getenv("COVERAGE_TEST_TMP") + "/nan-comparisons"
    if not exists(root):
        mkdir(root)
    var path = root + "/groups.parquet"
    # Row groups of three: [1, 2, 3] and [NaN, 0.5, 1]. Bounds leave NaN
    # out, so the second group's max is 1.
    var frame = DataFrame(
        [
            _floats(
                "x",
                [1.0, 2.0, 3.0, NAN, 0.5, 1.0],
                List[Bool](length=6, fill=True),
            )
        ]
    )
    write_parquet(frame, path, row_group_size=3)
    var cases: List[Expr] = [col("x") > 5.0, col("x") >= 5.0, col("x") == NAN]
    for predicate in cases:
        var eager = read_parquet(path).filter(predicate)
        var lazy = scan_parquet(path).filter(predicate).collect()
        for result in [eager^, lazy^]:
            assert_equal(result.height(), 1)
            assert_true(isnan(result.column("x").get(0).float64()))
