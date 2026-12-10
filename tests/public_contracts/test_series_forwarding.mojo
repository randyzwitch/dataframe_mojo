"""Series methods and namespaces equal the matching expression over the same
column: `series.method(args)` is `frame.select(col(name).method(args))`."""
# contract-group: series.forwarding
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    AnyValue,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    as_struct,
    col,
    lit,
    when,
)
from tests.support.coverage_compare import assert_frame


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series(
                "i",
                Column[Int64](
                    [3, -1, 4, 4, 0, 7], [True, True, True, True, False, True]
                ),
            ),
            Series(
                "f",
                Column[Float64](
                    [1.5, -2.0, Float64(FloatLiteral.nan), 0.25, 9.0, 4.0],
                    [True, True, True, True, False, True],
                ),
            ),
            Series(
                "s",
                Column[String](
                    ["Ab,c", "", "xyz,w", "ab,c", "q", "  pad  "],
                    [True, True, True, True, False, True],
                ),
            ),
            Series("b", Column[Bool]([True, False, True, True, False, True])),
            Series(
                "d", Column[Int64]([0, 365, 800, 19000, 19001, 20000])
            ).with_dtype(DataType.DATE),
            Series(
                "us",
                Column[Int64](
                    [
                        0,
                        86_400_000_000,
                        1_700_000_000_000_000,
                        5,
                        6,
                        1_000_000_000_000_000,
                    ]
                ),
            ).with_dtype(DataType.parse("datetime[us]")),
        ]
    ).with_columns([col("s").str().split(",").alias("l")])


def _same(frame: DataFrame, actual: Series, expr: Expr) raises:
    """`actual` equals the expression's column of the frame."""
    var expected = frame.select_exprs([expr.copy()]).column(actual.name())
    assert_frame(DataFrame([actual.copy()]), DataFrame([expected^]))


def test_methods_equal_their_expressions() raises:
    var frame = _frame()
    var i = frame.column("i")
    var f = frame.column("f")
    var b = frame.column("b")
    _same(frame, i.is_unique(), col("i").is_unique())
    _same(frame, i.is_duplicated(), col("i").is_duplicated())
    _same(frame, i.is_first_distinct(), col("i").is_first_distinct())
    _same(frame, i.is_last_distinct(), col("i").is_last_distinct())
    _same(frame, i.mode(), col("i").mode())
    _same(frame, i.drop_nulls(), col("i").drop_nulls())
    _same(frame, f.is_nan(), col("f").is_nan())
    _same(frame, f.is_finite(), col("f").is_finite())
    _same(frame, f.fill_nan(0.5), col("f").fill_nan(lit(0.5)))
    _same(frame, f.sqrt(), col("f").sqrt())
    _same(frame, f.exp(), col("f").exp())
    _same(frame, f.log(), col("f").log())
    _same(frame, f.log(2.0), col("f").log(2.0))
    _same(frame, f.floor(), col("f").floor())
    _same(frame, f.ceil(), col("f").ceil())
    _same(frame, f.sin(), col("f").sin())
    _same(frame, f.cos(), col("f").cos())
    _same(frame, i.shift(2), col("i").shift(2))
    _same(frame, i.shift(-1), col("i").shift(-1))
    _same(frame, i.diff(), col("i").diff())
    _same(frame, i.rank("dense", descending=True), col("i").rank("dense", True))
    _same(frame, i.cum_sum(), col("i").cum_sum())
    _same(frame, i.cum_sum(reverse=True), col("i").cum_sum(True))
    _same(frame, i.cum_prod(), col("i").cum_prod())
    _same(frame, i.cum_min(), col("i").cum_min())
    _same(frame, i.cum_max(), col("i").cum_max())
    _same(frame, i.cum_count(), col("i").cum_count())
    var wanted: List[Int] = [3, 4]
    _same(frame, i.is_in(wanted), col("i").is_in([lit(3), lit(4)]))
    _same(
        frame,
        f.is_in([lit(1.5), lit(4.0)]),
        col("f").is_in([lit(1.5), lit(4.0)]),
    )
    _same(
        frame,
        frame.column("s").is_in(["q", ""]),
        col("s").is_in(["q", ""]),
    )
    _same(
        frame,
        i.is_between(0, 4, "left"),
        col("i").is_between(lit(0), lit(4), "left"),
    )
    _same(
        frame,
        f.is_between(0.0, 2.0),
        col("f").is_between(lit(0.0), lit(2.0)),
    )
    _same(frame, i.clip(0, 3), col("i").clip(lit(0), lit(3)))
    _same(frame, f.clip(-1.0, 2.0), col("f").clip(lit(-1.0), lit(2.0)))
    _same(
        frame,
        i.replace_strict({3: 30, 4: 40, -1: 0, 7: 70}, default=lit(-9)),
        col("i").replace_strict({3: 30, 4: 40, -1: 0, 7: 70}, default=lit(-9)),
    )
    _same(
        frame,
        i.rolling_sum(3, min_samples=1),
        col("i").rolling_sum(3, 1),
    )
    _same(
        frame,
        f.rolling_mean(2, center=True),
        col("f").rolling_mean(2, -1, center=True),
    )
    _same(frame, f.rolling_var(3, min_samples=2), col("f").rolling_var(3, 2, 1))
    _same(frame, f.rolling_std(3, ddof=0), col("f").rolling_std(3, -1, 0))
    _same(
        frame,
        f.ewm_mean(com=1.0, min_samples=2),
        col("f").ewm_mean(com=1.0, min_samples=2),
    )
    _same(
        frame,
        i.filter(b),
        col("i").filter(col("b")),
    )
    _same(frame, i.filter(col("i") > 0), col("i").filter(col("i") > 0))
    assert_frame(
        DataFrame([i.gather_every(2, 1)]),
        DataFrame([frame.gather_every(2, 1).column("i")]),
    )


def test_scalar_results() raises:
    var frame = _frame()
    var f = frame.column("f").drop_nulls().fill_nan(0.0)
    var i = frame.column("i")
    assert_equal(i.arg_min(), 1)
    assert_equal(i.arg_max(), 5)
    assert_equal(len(i), i.len())
    assert_equal(i.shape()[0], 6)
    assert_true(not i.is_empty())
    assert_true(i.head(0).is_empty())
    assert_true(i.is_sorted() == False)
    assert_true(i.sort().drop_nulls().is_sorted())
    assert_true(i.sort(descending=True).drop_nulls().is_sorted(descending=True))
    assert_true(
        f.skew().float64()
        == frame.select_exprs([col("f").drop_nulls().fill_nan(lit(0.0)).skew()])
        .item()
        .float64()
    )
    assert_true(
        f.kurtosis(False, False).float64()
        == frame.select_exprs(
            [col("f").drop_nulls().fill_nan(lit(0.0)).kurtosis(False, False)]
        )
        .item()
        .float64()
    )
    assert_equal(i.item(2).int64(), 4)
    assert_equal(i.head(1).item().int64(), 3)
    with assert_raises():
        _ = i.item()
    assert_equal(i.any_value(ignore_nulls=True).int64(), 3)


def test_naming_conversion_and_construction() raises:
    var i = _frame().column("i")
    assert_equal(i.alias("z").name(), "z")
    assert_equal(i.rename("y").name(), "y")
    var as_frame = i.to_frame()
    assert_equal(as_frame.columns()[0], "i")
    assert_equal(len(i.to_list()), 6)
    assert_true(i.to_list()[4].is_null())
    var numbers: List[Int64] = [1, 2, 3]
    var built = Series.from_iterable("n", numbers^, DataType.parse("int32"))
    assert_true(built.dtype() == DataType.parse("int32"))
    assert_equal(built.get(2).int32(), 3)
    var letters: List[String] = ["a", "b"]
    var words = Series.from_iterable("w", letters^)
    assert_equal(words.get(1).string(), "b")


def test_arg_true_zip_with_scatter() raises:
    var frame = _frame()
    var b = frame.column("b")
    var i = frame.column("i")
    var positions = b.arg_true()
    assert_equal(len(positions), 4)
    assert_equal(positions.get(3).uint32(), UInt32(5))
    var other = Series("k", Column[Int64]([10, 20, 30, 40, 50, 60]))
    var zipped = i.zip_with(b, other)
    var expected = (
        frame.with_column(other.copy())
        .select_exprs(
            [when(col("b")).then(col("i")).otherwise(col("k")).alias("i")]
        )
        .column("i")
    )
    assert_frame(DataFrame([zipped.copy()]), DataFrame([expected^]))
    var scattered = i.scatter([0, -1], Series("v", Column[Int64]([100, 200])))
    assert_equal(scattered.get(0).int64(), 100)
    assert_equal(scattered.get(5).int64(), 200)
    assert_equal(scattered.get(2).int64(), 4)
    with assert_raises():
        _ = i.scatter([6], Series("v", Column[Int64]([1])))


def _double(s: Series) raises -> Series:
    return s + s


def test_pipe_runs_the_function() raises:
    var i = _frame().column("i")
    assert_equal(i.pipe(_double).get(0).int64(), 6)


def test_string_namespace() raises:
    var frame = _frame()
    var s = frame.column("s")
    _same(frame, s.str().to_uppercase(), col("s").str().to_uppercase())
    _same(frame, s.str().len_chars(), col("s").str().len_chars())
    _same(frame, s.str().strip_chars(), col("s").str().strip_chars())
    _same(frame, s.str().contains("b"), col("s").str().contains("b"))
    _same(
        frame,
        s.str().replace_all("b", "X"),
        col("s").str().replace_all("b", "X"),
    )
    _same(frame, s.str().slice(1, 2), col("s").str().slice(1, 2))
    _same(frame, s.str().split(","), col("s").str().split(","))
    _same(frame, s.str().zfill(6), col("s").str().zfill(6))


def test_datetime_namespace() raises:
    var frame = _frame()
    var d = frame.column("d")
    var us = frame.column("us")
    _same(frame, d.dt().year(), col("d").dt().year())
    _same(frame, d.dt().month(), col("d").dt().month())
    _same(frame, d.dt().weekday(), col("d").dt().weekday())
    _same(frame, d.dt().is_leap_year(), col("d").dt().is_leap_year())
    _same(frame, us.dt().hour(), col("us").dt().hour())
    _same(frame, us.dt().date(), col("us").dt().date())
    _same(frame, us.dt().truncate("1d"), col("us").dt().truncate("1d"))
    _same(frame, us.dt().strftime("%Y-%m"), col("us").dt().strftime("%Y-%m"))
    _same(frame, d.dt().epoch("s"), col("d").dt().epoch("s"))


def test_list_cat_and_struct_namespaces() raises:
    var frame = _frame()
    var l = frame.column("l")
    _same(frame, l.list().len(), col("l").list().len())
    _same(frame, l.list().first(), col("l").list().first())
    _same(frame, l.list().get(1), col("l").list().get(1))
    _same(frame, l.list().sort(), col("l").list().sort())
    _same(frame, l.list().join("-"), col("l").list().join("-"))
    _same(frame, l.list().contains("c"), col("l").list().contains("c"))
    var categories = frame.with_columns(
        [col("s").cast("categorical").alias("k")]
    )
    var k = categories.column("k")
    _same(categories, k.cat().len_chars(), col("k").cat().len_chars())
    _same(categories, k.cat().starts_with("a"), col("k").cat().starts_with("a"))
    var packed = frame.with_columns(
        [as_struct([col("i"), col("f")]).alias("p")]
    )
    var p = packed.column("p")
    var field = p.struct().field("i")
    assert_equal(field.name(), "i")
    assert_equal(field.get(0).int64(), 3)
    assert_true(field.get(4).is_null())


def test_remaining_methods_equal_their_expressions() raises:
    var frame = _frame()
    var i = frame.column("i")
    var f = frame.column("f")
    var l = frame.column("l")
    _same(frame, f.is_not_nan(), col("f").is_not_nan())
    _same(frame, f.is_infinite(), col("f").is_infinite())
    _same(frame, f.drop_nans(), col("f").drop_nans())
    _same(frame, i.forward_fill(), col("i").forward_fill())
    _same(frame, i.backward_fill(1), col("i").backward_fill(1))
    _same(frame, i.unique_counts(), col("i").unique_counts())
    _same(frame, i.pct_change(), col("i").pct_change())
    _same(frame, f.interpolate(), col("f").interpolate())
    _same(frame, i.top_k(2), col("i").top_k(2))
    _same(frame, i.bottom_k(2), col("i").bottom_k(2))
    _same(frame, i.gather([0, 2]), col("i").gather([0, 2]))
    _same(frame, f.log10(), col("f").log10())
    _same(frame, f.log1p(), col("f").log1p())
    _same(frame, f.sign(), col("f").sign())
    _same(frame, f.cbrt(), col("f").cbrt())
    _same(frame, f.truncate(), col("f").truncate())
    _same(frame, f.tan(), col("f").tan())
    _same(frame, f.arctan(), col("f").arctan())
    _same(frame, f.sinh(), col("f").sinh())
    _same(frame, f.degrees(), col("f").degrees())
    _same(frame, f.radians(), col("f").radians())
    _same(frame, f.clip_min(lit(0.0)), col("f").clip_min(lit(0.0)))
    _same(frame, f.clip_max(lit(2.0)), col("f").clip_max(lit(2.0)))
    _same(frame, f.pow(lit(2.0)), col("f").pow(lit(2.0)))
    _same(frame, f.rolling_min(2), col("f").rolling_min(2))
    _same(frame, f.rolling_max(3, 1), col("f").rolling_max(3, 1))
    _same(frame, f.rolling_median(3, 1), col("f").rolling_median(3, 1))
    _same(frame, f.ewm_var(com=1.0), col("f").ewm_var(com=1.0))
    _same(frame, f.ewm_std(alpha=0.5), col("f").ewm_std(alpha=0.5))
    _same(frame, f.ewm_sum(span=3.0), col("f").ewm_sum(span=3.0))
    _same(frame, f.cut([0.0, 3.0]), col("f").cut([0.0, 3.0]))
    _same(frame, f.qcut([0.5]), col("f").qcut([0.5]))
    _same(frame, i.replace(3, 30), col("i").replace(lit(3), lit(30)))
    _same(
        frame,
        frame.column("s").replace("Ab,c", "x"),
        col("s").replace("Ab,c", "x"),
    )
    _same(frame, i.eq_missing(lit(3)), col("i").eq_missing(lit(3)))
    _same(frame, i.ne_missing(lit(3)), col("i").ne_missing(lit(3)))
    _same(frame, i.implode(), col("i").implode())
    _same(frame, l.explode(), col("l").explode())
    assert_equal(i.has_nulls(), True)
    assert_equal(i.drop_nulls().has_nulls(), False)
    assert_equal(
        i.approx_n_unique(),
        Int(frame.select_exprs([col("i").approx_n_unique()]).item().uint32()),
    )
    assert_equal(
        i.product().int64(),
        frame.select_exprs([col("i").product()]).item().int64(),
    )


def test_bare_scalars_on_the_right_and_left() raises:
    var frame = _frame()
    var i = frame.column("i")
    var f = frame.column("f")
    _same(frame, 1 + i, (lit(1) + col("i")).alias("i"))
    _same(frame, 10 - i, (lit(10) - col("i")).alias("i"))
    _same(frame, 2 * i, (lit(2) * col("i")).alias("i"))
    _same(frame, 1.0 / f, (lit(1.0) / col("f")).alias("f"))
    _same(frame, 7 // i, (lit(7) // col("i")).alias("i"))
    _same(frame, i + 1, col("i") + lit(1))
    _same(frame, i > 3, col("i") > lit(3))
    _same(frame, i.fill_null(0), col("i").fill_null(lit(0)))
    var s = frame.column("s")
    _same(frame, s.eq("q"), col("s").eq("q"))
    _same(frame, s.ne("q"), col("s").ne("q"))
    _same(frame, s.fill_null("none"), col("s").fill_null("none"))


def test_array_and_binary_namespaces() raises:
    var words = DataFrame(
        [Series("w", Column[String](["a,b", "c,d", "e,f"]))]
    ).with_columns(
        [
            col("w").str().split(",").list().to_array(2).alias("a"),
            col("w").cast(DataType.BINARY).alias("b"),
        ]
    )
    var a = words.column("a")
    var b = words.column("b")
    _same(words, a.arr().len(), col("a").arr().len())
    _same(words, a.arr().first(), col("a").arr().first())
    _same(words, a.arr().join("-"), col("a").arr().join("-"))
    _same(words, a.arr().contains("c"), col("a").arr().contains("c"))
    _same(words, a.arr().n_unique(), col("a").arr().n_unique())
    _same(words, b.bin().size(), col("b").bin().size())
    _same(words, b.bin().starts_with("a"), col("b").bin().starts_with("a"))
    _same(words, b.bin().ends_with("b"), col("b").bin().ends_with("b"))
    _same(words, b.bin().encode("hex"), col("b").bin().encode("hex"))
