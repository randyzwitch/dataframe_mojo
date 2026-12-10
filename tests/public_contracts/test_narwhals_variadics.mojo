"""Narwhals variadic forms (#1700): `select("a", "b")`, `filter(p, q)`,
`col("a", "b")` and the rest take their columns or expressions as separate
arguments, eager and lazy, with Polars' answers."""
# contract-group: api.narwhals
from std.testing import assert_equal, assert_true
from dataframe import (
    Column,
    DataFrame,
    Expr,
    LazyFrame,
    Series,
    all_horizontal,
    any_horizontal,
    coalesce,
    col,
    concat_str,
    exclude,
    lit,
    max_horizontal,
    mean_horizontal,
    min_horizontal,
    nth,
    sum_horizontal,
    when,
)
from tests.support.coverage_compare import assert_frame


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("a", Column[Int64]([3, 1, 2, 1])),
            Series("b", Column[Int64]([10, 20, 30, 40])),
            Series("g", Column[String](["x", "y", "x", "y"])),
            Series(
                "s",
                Column[String](["p", "", "q", "r"], [True, False, True, True]),
            ),
        ]
    )


def _ints(name: String, values: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](values.copy()))


def _strings(name: String, values: List[String]) raises -> Series:
    return Series(name, Column[String](values.copy()))


def _bools(name: String, values: List[Bool]) raises -> Series:
    return Series(name, Column[Bool](values.copy()))


def _abgs(
    a: List[Int64], b: List[Int64], g: List[String], s: Series
) raises -> DataFrame:
    return DataFrame([_ints("a", a), _ints("b", b), _strings("g", g), s.copy()])


def _eager_lazy(eager: DataFrame, lazy: LazyFrame, expected: DataFrame) raises:
    assert_frame(eager, expected)
    assert_frame(lazy.collect(), expected)


def test_select_and_with_columns_take_separate_arguments() raises:
    var frame = _frame()
    var names = DataFrame([_ints("b", [10, 20, 30, 40]), frame.column("a")])
    _eager_lazy(frame.select("b", "a"), frame.lazy().select("b", "a"), names)
    # One name is a frame of that column.
    _eager_lazy(
        frame.select("a"),
        frame.lazy().select("a"),
        DataFrame([frame.column("a")]),
    )
    var doubled = DataFrame(
        [_ints("a", [6, 2, 4, 2]), _ints("c", [10, 20, 30, 40])]
    )
    _eager_lazy(
        frame.select(col("a") * lit(2), col("b").alias("c")),
        frame.lazy().select(col("a") * lit(2), col("b").alias("c")),
        doubled,
    )
    var added = frame.with_columns(
        (col("a") + lit(1)).alias("a1"), (col("b") * lit(2)).alias("b2")
    )
    assert_frame(
        added,
        frame.with_columns(
            [(col("a") + lit(1)).alias("a1"), (col("b") * lit(2)).alias("b2")]
        ),
    )
    assert_frame(
        frame.lazy()
        .with_columns(
            (col("a") + lit(1)).alias("a1"), (col("b") * lit(2)).alias("b2")
        )
        .collect(),
        added,
    )
    assert_equal(added.columns(), ["a", "b", "g", "s", "a1", "b2"])
    assert_equal(added.item(0, "a1").int64(), 4)
    assert_equal(added.item(3, "b2").int64(), 80)


def test_filter_keeps_rows_every_predicate_keeps() raises:
    # Polars: df.filter(pl.col("a") > 1, pl.col("b") < 30) -> the first row.
    var frame = _frame()
    var expected = _abgs([3], [10], ["x"], _strings("s", ["p"]))
    _eager_lazy(
        frame.filter(col("a") > lit(1), col("b") < lit(30)),
        frame.lazy().filter(col("a") > lit(1), col("b") < lit(30)),
        expected,
    )
    # Expr.filter(*predicates): b where a > 1 and b < 30, summed -> 10.
    var summed = DataFrame([_ints("b", [10])])
    var expr = col("b").filter(col("a") > lit(1), col("b") < lit(30)).sum()
    _eager_lazy(frame.select(expr.copy()), frame.lazy().select(expr), summed)


def test_group_by_and_agg_take_separate_arguments() raises:
    var frame = _frame()
    # Polars: group_by("g", "a", maintain_order=True).agg(pl.col("b").sum())
    var by_two = DataFrame(
        [
            _strings("g", ["x", "y", "x"]),
            _ints("a", [3, 1, 2]),
            _ints("b", [10, 60, 30]),
        ]
    )
    _eager_lazy(
        frame.group_by("g", "a", maintain_order=True).agg(col("b").sum()),
        frame.lazy()
        .group_by("g", "a", maintain_order=True)
        .agg(col("b").sum()),
        by_two,
    )
    var by_g = DataFrame(
        [
            _strings("g", ["x", "y"]),
            _ints("a", [5, 2]),
            _ints("b", [30, 40]),
        ]
    )
    _eager_lazy(
        frame.group_by("g", maintain_order=True).agg(
            col("a").sum(), col("b").max()
        ),
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg(col("a").sum(), col("b").max()),
        by_g,
    )
    _eager_lazy(
        frame.group_by(col("g"), col("a"), maintain_order=True).agg(
            col("b").sum()
        ),
        frame.lazy()
        .group_by(col("g"), col("a"), maintain_order=True)
        .agg(col("b").sum()),
        by_two,
    )


def test_drop_and_explode_take_separate_names() raises:
    var frame = _frame()
    var kept = DataFrame([frame.column("b"), frame.column("g")])
    _eager_lazy(frame.drop("a", "s"), frame.lazy().drop("a", "s"), kept)
    _eager_lazy(
        frame.drop("s"),
        frame.lazy().drop("s"),
        DataFrame([frame.column("a"), frame.column("b"), frame.column("g")]),
    )
    # Polars: group_by("g", maintain_order=True).agg("a", "b") (lists) then
    # explode("a", "b") gives the rows back grouped by g.
    var lists = frame.group_by("g", maintain_order=True).agg(
        col("a").implode(), col("b").implode()
    )
    var expected = DataFrame(
        [
            _strings("g", ["x", "x", "y", "y"]),
            _ints("a", [3, 2, 1, 1]),
            _ints("b", [10, 30, 20, 40]),
        ]
    )
    _eager_lazy(
        lists.explode("a", "b"), lists.lazy().explode("a", "b"), expected
    )


def test_sort_takes_more_keys_as_arguments() raises:
    var frame = _frame()
    var s_desc = Series(
        "s", Column[String](["p", "q", "", "r"], [True, True, False, True])
    )
    # Polars: sort("g", "a", descending=[False, True], maintain_order=True).
    var mixed = _abgs(
        [3, 2, 1, 1], [10, 30, 20, 40], ["x", "x", "y", "y"], s_desc
    )
    _eager_lazy(
        frame.sort("g", "a", descending=[False, True], maintain_order=True),
        frame.lazy().sort(
            "g", "a", descending=[False, True], maintain_order=True
        ),
        mixed,
    )
    _eager_lazy(
        frame.sort(col("g"), -col("a"), maintain_order=True),
        frame.lazy().sort(col("g"), -col("a"), maintain_order=True),
        mixed,
    )
    var s_asc = Series(
        "s", Column[String](["q", "p", "", "r"], [True, True, False, True])
    )
    var ascending = _abgs(
        [2, 3, 1, 1], [30, 10, 20, 40], ["x", "x", "y", "y"], s_asc
    )
    _eager_lazy(
        frame.sort("g", "a", maintain_order=True),
        frame.lazy().sort("g", "a", maintain_order=True),
        ascending,
    )
    var s_both = Series(
        "s", Column[String](["r", "", "q", "p"], [True, False, True, True])
    )
    var descending = _abgs(
        [1, 1, 2, 3], [40, 20, 30, 10], ["y", "y", "x", "x"], s_both
    )
    _eager_lazy(
        frame.sort(col("g"), col("b"), descending=[True, True]),
        frame.lazy().sort(col("g"), col("b"), descending=[True, True]),
        descending,
    )
    _eager_lazy(
        frame.sort("g", "b", descending=True),
        frame.lazy().sort("g", "b", descending=True),
        descending,
    )


def test_col_exclude_and_nth_take_separate_arguments() raises:
    var frame = _frame()
    var sums = DataFrame([_ints("a", [7]), _ints("b", [100])])
    _eager_lazy(
        frame.select(col("a", "b").sum()),
        frame.lazy().select(col("a", "b").sum()),
        sums,
    )
    var numbers = DataFrame([frame.column("a"), frame.column("b")])
    _eager_lazy(
        frame.select(exclude("g", "s")),
        frame.lazy().select(exclude("g", "s")),
        numbers,
    )
    # Polars: pl.nth(1, 0) -> b then a.
    var swapped = DataFrame([frame.column("b"), frame.column("a")])
    _eager_lazy(
        frame.select(nth(1, 0)), frame.lazy().select(nth(1, 0)), swapped
    )
    _eager_lazy(
        frame.select(nth(-1)),
        frame.lazy().select(nth(-1)),
        DataFrame([frame.column("s")]),
    )


def test_when_combines_predicates() raises:
    var frame = _frame()
    var chosen = when(col("a") > lit(1), col("b") > lit(10))
    var labels = DataFrame([_strings("label", ["lo", "lo", "hi", "lo"])])
    var label = chosen.then(lit("hi")).otherwise(lit("lo")).alias("label")
    _eager_lazy(frame.select(label.copy()), frame.lazy().select(label), labels)
    # Then.when(*predicates) too: [1, 0, 0, 2] in Polars.
    var chained = (
        when(col("a") == lit(3))
        .then(lit(Int64(1)))
        .when(col("a") == lit(1), col("b") == lit(40))
        .then(lit(Int64(2)))
        .otherwise(lit(Int64(0)))
        .alias("n")
    )
    _eager_lazy(
        frame.select(chained.copy()),
        frame.lazy().select(chained),
        DataFrame([_ints("n", [1, 0, 0, 2])]),
    )


def test_row_functions_take_separate_arguments() raises:
    var frame = _frame()
    var filled = DataFrame([_strings("s", ["p", "y", "q", "r"])])
    _eager_lazy(
        frame.select(coalesce(col("s"), col("g"))),
        frame.lazy().select(coalesce(col("s"), col("g"))),
        filled,
    )
    _eager_lazy(
        frame.select(coalesce("s", "g")),
        frame.lazy().select(coalesce("s", "g")),
        filled,
    )
    var joined = DataFrame(
        [
            Series(
                "c1",
                Column[String](
                    ["x-p", "", "x-q", "y-r"], [True, False, True, True]
                ),
            ),
            _strings("c2", ["x-p", "y", "x-q", "y-r"]),
        ]
    )
    var c1 = concat_str(col("g"), col("s"), separator="-").alias("c1")
    var c2 = concat_str("g", "s", separator="-", ignore_nulls=True).alias("c2")
    _eager_lazy(
        frame.select(c1.copy(), c2.copy()),
        frame.lazy().select(c1, c2),
        joined,
    )
    # Polars: sum/min/max/mean_horizontal("a", "b") and any/all_horizontal.
    var rows = DataFrame(
        [
            _ints("a", [13, 21, 32, 41]),
            _ints("mn", [3, 1, 2, 1]),
            _ints("mx", [10, 20, 30, 40]),
            Series("me", Column[Float64]([6.5, 10.5, 16.0, 20.5])),
            _bools("an", [True, False, False, True]),
            _bools("al", [False, True, True, True]),
        ]
    )
    var named: List[Expr] = [
        sum_horizontal("a", "b"),
        min_horizontal("a", "b").alias("mn"),
        max_horizontal("a", "b").alias("mx"),
        mean_horizontal("a", "b").alias("me"),
        any_horizontal(col("a") > lit(2), col("b") > lit(30)).alias("an"),
        all_horizontal(col("a") >= lit(1), col("b") >= lit(20)).alias("al"),
    ]
    _eager_lazy(
        frame.select_exprs(named), frame.lazy().select_exprs(named), rows
    )
    var exprs: List[Expr] = [
        sum_horizontal(col("a"), col("b")),
        min_horizontal(col("a"), col("b")).alias("mn"),
        max_horizontal(col("a"), col("b")).alias("mx"),
        mean_horizontal(col("a"), col("b")).alias("me"),
        any_horizontal("p", "q").alias("an"),
        all_horizontal("p", "q").alias("al"),
    ]
    var flags = frame.with_columns(
        (col("a") > lit(2)).alias("p"), (col("b") > lit(30)).alias("q")
    )
    var numeric = DataFrame(
        [
            rows.column("a"),
            rows.column("mn"),
            rows.column("mx"),
            rows.column("me"),
            rows.column("an"),
            _bools("al", [False, False, False, False]),
        ]
    )
    _eager_lazy(
        flags.select_exprs(exprs), flags.lazy().select_exprs(exprs), numeric
    )


def test_over_takes_partitions_as_arguments() raises:
    var frame = _frame()
    # Polars: col("b").sum().over("g", "a") and
    # col("a").cum_sum().over("g", order_by="b").
    var expected = DataFrame(
        [_ints("b", [10, 60, 30, 60]), _ints("c", [3, 1, 5, 2])]
    )
    var exprs: List[Expr] = [
        col("b").sum().over("g", "a"),
        col("a").cum_sum().over("g", order_by="b").alias("c"),
    ]
    _eager_lazy(
        frame.select_exprs(exprs), frame.lazy().select_exprs(exprs), expected
    )
    var both: List[Expr] = [
        col("a").cum_sum().over("g", "s", order_by="b"),
        col("a").cum_sum().over("g", "s", order_by=["b"]).alias("c"),
    ]
    var unique = DataFrame([frame.column("a"), _ints("c", [3, 1, 2, 1])])
    _eager_lazy(
        frame.select_exprs(both), frame.lazy().select_exprs(both), unique
    )
