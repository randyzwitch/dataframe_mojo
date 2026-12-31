"""Narwhals argument names and defaults (#1700): keyword names, null
placement in sorts, head/tail counts, value_counts and map_batches without
a return type, eager and lazy, with Polars' or Narwhals' answers."""
# contract-group: api.narwhals
# contract-group: table.sort
# contract-group: expr.udf
# contract-group: io.sinks
from std.os import getenv, mkdir
from std.os.path import exists
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    lit,
    read_csv,
    read_parquet,
    scan_csv,
    scan_parquet,
)
from tests.support.coverage_compare import assert_frame


def _ints(
    name: String, values: List[Int64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Int64](values.copy(), valid.copy()))


def _ints(name: String, values: List[Int64]) -> Series:
    return Series(name, Column[Int64](values.copy()))


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            _ints("a", [2, 0, 1], [True, False, True]),
            Series("b", Column[String](["x", "y", "z"])),
        ]
    )


def test_sorts_put_nulls_first_by_default() raises:
    # Polars: df.sort("a") -> a=[None, 1, 2]; descending -> [None, 2, 1].
    var frame = _frame()
    var ascending = DataFrame(
        [
            _ints("a", [0, 1, 2], [False, True, True]),
            Series("b", Column[String](["y", "z", "x"])),
        ]
    )
    var descending = DataFrame(
        [
            _ints("a", [0, 2, 1], [False, True, True]),
            Series("b", Column[String](["y", "x", "z"])),
        ]
    )
    assert_frame(frame.sort("a"), ascending)
    assert_frame(frame.sort(["a"]), ascending)
    assert_frame(frame.sort(col("a")), ascending)
    assert_frame(frame.lazy().sort("a").collect(), ascending)
    assert_frame(frame.lazy().sort(["a"]).collect(), ascending)
    assert_frame(frame.lazy().sort(col("a")).collect(), ascending)
    assert_frame(frame.sort("a", descending=True), descending)
    assert_frame(frame.lazy().sort("a", descending=True).collect(), descending)
    var last = frame.lazy().sort("a", nulls_last=True).collect()
    assert_true(last.item(2, "a").is_null())
    assert_true(frame.sort("a", nulls_last=True).item(2, "a").is_null())
    # Series.sort agrees with Expr.sort: nulls first.
    var series = frame.column("a")
    var sorted = series.sort()
    assert_true(sorted.get(0).is_null())
    assert_equal(sorted.get(1).int64(), 1)
    assert_true(series.sort(nulls_last=True).get(2).is_null())
    assert_frame(
        DataFrame([series.sort()]),
        frame.select_exprs([col("a").sort()]),
    )


def test_keyword_names_match_narwhals() raises:
    var frame = DataFrame([_ints("x", [1, 5, 9])])
    var other = DataFrame(
        [_ints("x", [5, 9]), Series("y", Column[String](["p", "q"]))]
    )
    # join(other) on both frame kinds.
    var joined = frame.join(other=other, on=["x"]).sort("x")
    assert_frame(joined, other)
    assert_frame(
        frame.lazy().join(other=other.lazy(), on=["x"]).collect().sort("x"),
        other,
    )
    # is_in(other), is_between(lower_bound, upper_bound).
    var members: List[Expr] = [lit(5), lit(7)]
    var checks = frame.select_exprs(
        [
            col("x").is_in(other=members).alias("in"),
            col("x")
            .is_between(lower_bound=lit(2), upper_bound=lit(9))
            .alias("between"),
        ]
    )
    assert_equal(checks.item(0, "in").bool(), False)
    assert_equal(checks.item(1, "in").bool(), True)
    assert_equal(checks.item(0, "between").bool(), False)
    assert_equal(checks.item(2, "between").bool(), True)
    var series = frame.column("x")
    var ints: List[Int] = [9]
    assert_equal(series.is_in(other=ints).get(2).bool(), True)
    # clip with either bound alone. Polars: [1, 5, 9].clip(lower_bound=3)
    # -> [3, 5, 9]; clip(upper_bound=3) -> [1, 3, 3].
    var low = DataFrame([_ints("x", [3, 5, 9])])
    var high = DataFrame([_ints("x", [1, 3, 3])])
    assert_frame(frame.select_exprs([col("x").clip(lower_bound=3)]), low)
    assert_frame(frame.select_exprs([col("x").clip(upper_bound=3)]), high)
    assert_frame(
        frame.lazy().select_exprs([col("x").clip(lower_bound=3)]).collect(),
        low,
    )
    assert_frame(DataFrame([series.clip(lower_bound=3)]), low)
    assert_frame(DataFrame([series.clip(upper_bound=3)]), high)
    assert_frame(
        DataFrame([series.clip(lower_bound=3, upper_bound=5)]),
        DataFrame([_ints("x", [3, 5, 5])]),
    )
    # str.pad_start/pad_end(length). Polars: ["ab", "abcd"].pad_start(
    # length=4, fill_char="*") -> ["**ab", "abcd"].
    var text = Series("s", Column[String](["ab", "abcd"]))
    var padded = text.str().pad_start(length=4, fill_char="*")
    assert_equal(padded.get(0).string(), "**ab")
    assert_equal(padded.get(1).string(), "abcd")
    assert_equal(text.str().pad_end(length=3).get(0).string(), "ab ")
    var lazy_padded = (
        DataFrame([text.copy()])
        .lazy()
        .select_exprs([col("s").str().pad_end(length=3, fill_char="-")])
        .collect()
    )
    assert_equal(lazy_padded.item(0, "s").string(), "ab-")


def test_head_and_tail_defaults() raises:
    # Narwhals: Series.head/tail take 10; str.head/tail take 5.
    var values = List[Int64]()
    for i in range(12):
        values.append(Int64(i))
    var series = _ints("x", values)
    assert_equal(len(series.head()), 10)
    assert_equal(series.tail().get(0).int64(), 2)
    assert_equal(len(series.tail()), 10)
    var text = Series(
        "s", Column[String](["abcdefgh", "ab", ""], [True, True, False])
    )
    var heads = text.str().head()
    var tails = text.str().tail()
    assert_equal(heads.get(0).string(), "abcde")
    assert_equal(heads.get(1).string(), "ab")
    assert_true(heads.get(2).is_null())
    assert_equal(tails.get(0).string(), "defgh")
    var frame = DataFrame([text.copy()])
    for lazy in [False, True]:
        var exprs: List[Expr] = [
            col("s").str().head().alias("h"),
            col("s").str().tail().alias("t"),
        ]
        var out = (
            frame.lazy()
            .select_exprs(exprs)
            .collect() if lazy else frame.select_exprs(exprs)
        )
        assert_equal(out.item(0, "h").string(), "abcde")
        assert_equal(out.item(0, "t").string(), "defgh")


def test_series_value_counts_defaults_and_normalize() raises:
    var series = _ints(
        "x", [2, 1, 1, 2, 1, 0], [True, True, True, True, True, False]
    )
    # sort=False by default: first-occurrence order.
    var unsorted = series.value_counts()
    assert_equal(unsorted.columns(), ["x", "count"])
    assert_equal(unsorted.item(0, "x").int64(), 2)
    assert_equal(unsorted.item(0, "count").uint32(), 2)
    # Polars: value_counts(sort=True, normalize=True) -> x=[1, 2, None],
    # proportion=[0.5, 0.333.., 0.166..] as Float64.
    var shares = series.value_counts(sort=True, normalize=True)
    assert_equal(shares.columns(), ["x", "proportion"])
    assert_true(shares.column("proportion").dtype() == DataType.FLOAT64)
    assert_equal(shares.item(0, "x").int64(), 1)
    assert_equal(shares.item(0, "proportion").float64(), 0.5)
    assert_true(abs(shares.item(1, "proportion").float64() - 1.0 / 3.0) < 1e-12)
    assert_true(shares.item(2, "x").is_null())
    var named = series.value_counts(normalize=True, name="share")
    assert_equal(named.columns(), ["x", "share"])


def _double(values: Series) raises -> Series:
    return values.apply(col(values.name()) * 2)


def _as_text(values: Series) raises -> Series:
    return values.cast(DataType.STRING)


def _needs_two(values: Series) raises -> Series:
    for i in range(len(values)):
        if not values.get(i).is_null() and values.get(i).int64() == 1:
            raise Error("ones are not allowed")
    return values.copy()


def test_map_batches_finds_its_result_type() raises:
    # Polars infers the type from a call on sample values: s * 2 -> Int64,
    # a cast to String -> String.
    var frame = DataFrame([_ints("x", [1, 2, 3])])
    var exprs: List[Expr] = [
        col("x").map_batches(_double).alias("d"),
        col("x").map_batches(_as_text).alias("t"),
    ]
    var expected = DataFrame(
        [
            _ints("d", [2, 4, 6]),
            Series("t", Column[String](["1", "2", "3"])),
        ]
    )
    assert_frame(frame.select_exprs(exprs), expected)
    var plan = frame.lazy().select_exprs(exprs)
    assert_true(plan.schema().dtypes()[1] == DataType.STRING)
    assert_frame(plan.collect(), expected)
    # A function that fails on the sample values needs return_dtype.
    var other = DataFrame([_ints("x", [2, 3])])
    with assert_raises(contains="Pass return_dtype"):
        _ = other.select_exprs([col("x").map_batches(_needs_two)])
    assert_frame(
        other.select_exprs([col("x").map_batches(_needs_two, DataType.INT64)]),
        other,
    )


def _path(name: String) raises -> String:
    var root = getenv("COVERAGE_TEST_TMP") + "/narwhals-arguments"
    if not exists(root):
        mkdir(root)
    return root + "/" + name


def test_file_arguments_use_narwhals_names() raises:
    var frame = _frame()
    var parquet = _path("sink.parquet")
    frame.lazy().sink_parquet(file=parquet)
    assert_frame(read_parquet(source=parquet), frame)
    assert_frame(scan_parquet(source=parquet).collect(), frame)
    var csv = _path("frame.csv")
    frame.write_csv(csv)
    assert_frame(read_csv(source=csv), frame)
    assert_frame(scan_csv(source=csv).collect(), frame)
