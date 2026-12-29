"""Narwhals arguments (#1700): `group_by(drop_null_keys=)`, `drop(strict=)`,
`unique(order_by=)`, `with_row_index(order_by=)`, `first/last(order_by)`,
`join_asof(by_left=, by_right=)`, `explode(empty_as_null=, keep_nulls=)`,
`fill_null(strategy=, limit=)`, `mode(keep=)`, `*_horizontal(ignore_nulls=)`,
`concat(items, how=)`, `to_dict[as_series]`, `rows[named]` and
`iter_rows[named]` with `buffer_size`, `pivot(maintain_order=)`,
`value_counts(parallel=)`, eager and lazy, with Polars' answers."""
# contract-group: api.narwhals
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    Column,
    DataFrame,
    LazyFrame,
    ListColumn,
    Series,
    all_horizontal,
    any_horizontal,
    col,
    concat,
)
from tests.support.coverage_compare import assert_frame


def _ints(name: String, values: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](values.copy()))


def _nullable_ints(
    name: String, values: List[Int64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Int64](values.copy(), valid.copy()))


def _strings(name: String, values: List[String]) raises -> Series:
    return Series(name, Column[String](values.copy()))


def _nullable_strings(
    name: String, values: List[String], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[String](values.copy(), valid.copy()))


def _bools(name: String, values: List[Bool]) raises -> Series:
    return Series(name, Column[Bool](values.copy()))


def _eager_lazy(eager: DataFrame, lazy: LazyFrame, expected: DataFrame) raises:
    assert_frame(eager, expected)
    assert_frame(lazy.collect(), expected)


def _keyed() raises -> DataFrame:
    # k: p q p q p; o: 3 1 1 null 2; v: 1..5
    return DataFrame(
        [
            _strings("k", ["p", "q", "p", "q", "p"]),
            _nullable_ints(
                "o", [3, 1, 1, 0, 2], [True, True, True, False, True]
            ),
            _ints("v", [1, 2, 3, 4, 5]),
        ]
    )


def test_group_by_drop_null_keys_drops_rows_with_a_null_key() raises:
    var frame = DataFrame(
        [
            _nullable_strings(
                "g", ["x", "", "x", "y", ""], [True, False, True, True, False]
            ),
            _ints("b", [10, 20, 30, 40, 50]),
        ]
    )
    # Polars: df.drop_nulls("g").group_by("g", maintain_order=True)
    #   .agg(pl.col("b").sum()) -> [("x", 40), ("y", 40)]
    var expected = DataFrame([_strings("g", ["x", "y"]), _ints("b", [40, 40])])
    _eager_lazy(
        frame.group_by("g", maintain_order=True, drop_null_keys=True).agg(
            col("b").sum()
        ),
        frame.lazy()
        .group_by("g", maintain_order=True, drop_null_keys=True)
        .agg(col("b").sum()),
        expected,
    )
    _eager_lazy(
        frame.group_by(col("g"), maintain_order=True, drop_null_keys=True).agg(
            col("b").sum()
        ),
        frame.lazy()
        .group_by(col("g"), maintain_order=True, drop_null_keys=True)
        .agg(col("b").sum()),
        expected,
    )
    # The default keeps the null group.
    assert_equal(
        frame.group_by("g", maintain_order=True).agg(col("b").sum()).height(),
        3,
    )


def test_drop_strict_false_ignores_missing_names() raises:
    var frame = _keyed()
    var kept = DataFrame([frame.column("k"), frame.column("v")])
    _eager_lazy(
        frame.drop("zz", "o", strict=False),
        frame.lazy().drop("zz", "o", strict=False),
        kept,
    )
    _eager_lazy(
        frame.drop(["o", "zz"], strict=False),
        frame.lazy().drop(["o", "zz"], strict=False),
        kept,
    )
    with assert_raises():
        _ = frame.drop("zz")
    with assert_raises():
        _ = frame.lazy().drop("zz").collect()


def test_unique_order_by_picks_first_and_last_in_that_order() raises:
    var frame = _keyed()
    # Polars: sort("o", maintain_order=True).unique("k", keep=...), the
    # null `o` first, then sorted by k.
    var first = DataFrame(
        [
            _strings("k", ["p", "q"]),
            _nullable_ints("o", [1, 0], [True, False]),
            _ints("v", [3, 4]),
        ]
    )
    var last = DataFrame(
        [_strings("k", ["p", "q"]), _ints("o", [3, 1]), _ints("v", [1, 2])]
    )
    _eager_lazy(
        frame.unique(["k"], keep="first", order_by="o").sort("k"),
        frame.lazy().unique(["k"], keep="first", order_by="o").sort("k"),
        first,
    )
    _eager_lazy(
        frame.unique(["k"], keep="last", order_by=["o"]).sort("k"),
        frame.lazy().unique(["k"], keep="last", order_by=["o"]).sort("k"),
        last,
    )
    # maintain_order=True: the survivors in input order. Polars (as
    # Narwhals runs it): with_row_index, sort by o, unique, sort by index.
    _eager_lazy(
        frame.unique(["k"], keep="first", maintain_order=True, order_by="o"),
        frame.lazy().unique(
            ["k"], keep="first", maintain_order=True, order_by="o"
        ),
        first,
    )
    _eager_lazy(
        frame.unique(["k"], keep="last", maintain_order=True, order_by="o"),
        frame.lazy().unique(
            ["k"], keep="last", maintain_order=True, order_by="o"
        ),
        last,
    )


def test_with_row_index_order_by_numbers_rows_in_that_order() raises:
    var frame = _keyed()
    # Polars: select(pl.int_range(pl.len()).over(order_by="o")
    #   .alias("index"), pl.all()) -> 4 1 2 0 3 (null first).
    var expected = DataFrame(
        [
            _ints("index", [4, 1, 2, 0, 3]),
            frame.column("k"),
            frame.column("o"),
            frame.column("v"),
        ]
    )
    _eager_lazy(
        frame.with_row_index(order_by="o"),
        frame.lazy().with_row_index(order_by="o"),
        expected,
    )
    # Two keys: over(order_by=["k", "o"]) -> 2 4 0 3 1; with an offset.
    var two = DataFrame(
        [
            _ints("i", [12, 14, 10, 13, 11]),
            frame.column("k"),
            frame.column("o"),
            frame.column("v"),
        ]
    )
    _eager_lazy(
        frame.with_row_index("i", 10, order_by=["k", "o"]),
        frame.lazy().with_row_index("i", 10, order_by=["k", "o"]),
        two,
    )
    with assert_raises():
        _ = frame.with_row_index("v", order_by="o")


def test_first_and_last_order_by() raises:
    var frame = _keyed()
    # Polars: pl.col("v").sort_by("o").first() / .last() -> 4, 1.
    var expected = DataFrame([_ints("f", [4]), _ints("l", [1])])
    _eager_lazy(
        frame.select(
            col("v").first("o").alias("f"), col("v").last("o").alias("l")
        ),
        frame.lazy().select(
            col("v").first("o").alias("f"), col("v").last("o").alias("l")
        ),
        expected,
    )
    # Per group: p -> 3, 1; q -> 4, 2.
    var grouped = DataFrame(
        [_strings("k", ["p", "q"]), _ints("f", [3, 4]), _ints("l", [1, 2])]
    )
    _eager_lazy(
        frame.group_by("k", maintain_order=True).agg(
            col("v").first("o").alias("f"), col("v").last("o").alias("l")
        ),
        frame.lazy()
        .group_by("k", maintain_order=True)
        .agg(col("v").first("o").alias("f"), col("v").last("o").alias("l")),
        grouped,
    )
    # Several keys: sort_by(["k", "o"]) -> first 3, last 2.
    var multi = DataFrame([_ints("f", [3]), _ints("l", [2])])
    _eager_lazy(
        frame.select(
            col("v").first(["k", "o"]).alias("f"),
            col("v").last(["k", "o"]).alias("l"),
        ),
        frame.lazy().select(
            col("v").first(["k", "o"]).alias("f"),
            col("v").last(["k", "o"]).alias("l"),
        ),
        multi,
    )


def test_join_asof_by_left_and_by_right() raises:
    var left = DataFrame(
        [
            _ints("t", [1, 5, 10]),
            _strings("g", ["a", "b", "a"]),
            _ints("x", [1, 2, 3]),
        ]
    )
    var right = DataFrame(
        [
            _ints("t", [0, 4, 9]),
            _strings("h", ["a", "a", "b"]),
            _ints("y", [10, 20, 30]),
        ]
    )
    # Polars: left.join_asof(right, on="t", by_left="g", by_right="h")
    var expected = DataFrame(
        [
            left.column("t"),
            left.column("g"),
            left.column("x"),
            _nullable_ints("y", [10, 0, 20], [True, False, True]),
        ]
    )
    _eager_lazy(
        left.join_asof(right, on="t", by_left=["g"], by_right=["h"]),
        left.lazy().join_asof(
            right.lazy(), on="t", by_left=["g"], by_right=["h"]
        ),
        expected,
    )
    # A right column already named like a left group column takes the
    # suffix: Polars gives g_right = zz, null, zz.
    var clash = right.with_columns(col("h").str().replace("a", "zz").alias("g"))
    var with_clash = DataFrame(
        [
            left.column("t"),
            left.column("g"),
            left.column("x"),
            _nullable_ints("y", [10, 0, 20], [True, False, True]),
            _nullable_strings("g_right", ["zz", "", "zz"], [True, False, True]),
        ]
    )
    _eager_lazy(
        left.join_asof(clash, on="t", by_left=["g"], by_right=["h"]),
        left.lazy().join_asof(
            clash.lazy(), on="t", by_left=["g"], by_right=["h"]
        ),
        with_clash,
    )
    with assert_raises():
        _ = left.join_asof(right, on="t", by_left=["g"], by_right=[])
    with assert_raises():
        _ = left.join_asof(
            right, on="t", by=["g"], by_left=["g"], by_right=["h"]
        )


def _lists() raises -> DataFrame:
    # a: [1, 2], [], null, [3]; b: [5, 6], null, [], [7]
    return DataFrame(
        [
            _ints("i", [1, 2, 3, 4]),
            Series(
                "a",
                ListColumn(
                    [0, 2, 2, 2, 3], _ints("item", [1, 2, 3]), [UInt8(0b1011)]
                ),
            ),
            Series(
                "b",
                ListColumn(
                    [0, 2, 2, 2, 3], _ints("item", [5, 6, 7]), [UInt8(0b1101)]
                ),
            ),
        ]
    )


def _exploded(
    i: List[Int64], a: List[Int64], a_valid: List[Bool]
) raises -> DataFrame:
    return DataFrame([_ints("i", i), _nullable_ints("a", a, a_valid)])


def test_frame_explode_empty_as_null_and_keep_nulls() raises:
    var frame = _lists().select(["i", "a"])
    # Polars: explode("a", empty_as_null=..., keep_nulls=...)
    var both = _exploded(
        [1, 1, 2, 3, 4], [1, 2, 0, 0, 3], [True, True, False, False, True]
    )
    _eager_lazy(frame.explode("a"), frame.lazy().explode("a"), both)
    var no_nulls = _exploded(
        [1, 1, 2, 4], [1, 2, 0, 3], [True, True, False, True]
    )
    _eager_lazy(
        frame.explode("a", keep_nulls=False),
        frame.lazy().explode("a", keep_nulls=False),
        no_nulls,
    )
    var no_empty = _exploded(
        [1, 1, 3, 4], [1, 2, 0, 3], [True, True, False, True]
    )
    _eager_lazy(
        frame.explode("a", empty_as_null=False),
        frame.lazy().explode("a", empty_as_null=False),
        no_empty,
    )
    var neither = _exploded([1, 1, 4], [1, 2, 3], [True, True, True])
    _eager_lazy(
        frame.explode(["a"], empty_as_null=False, keep_nulls=False),
        frame.lazy().explode(["a"], empty_as_null=False, keep_nulls=False),
        neither,
    )
    # Two columns: the first decides. Polars, empty_as_null=False:
    # rows 1 1 3 4 (row 2 has a = [] next to b = null).
    var two = _lists()
    var expected = DataFrame(
        [
            _ints("i", [1, 1, 3, 4]),
            _nullable_ints("a", [1, 2, 0, 3], [True, True, False, True]),
            _nullable_ints("b", [5, 6, 0, 7], [True, True, False, True]),
        ]
    )
    _eager_lazy(
        two.explode("a", "b", empty_as_null=False),
        two.lazy().explode("a", "b", empty_as_null=False),
        expected,
    )


def test_fill_null_strategy_on_expressions_and_series() raises:
    var s = _nullable_ints(
        "s", [0, 1, 0, 0, 4, 0], [False, True, False, False, True, False]
    )
    var frame = DataFrame([s.copy()])
    # Polars: fill_null(strategy="forward", limit=1) -> null 1 1 null 4 4
    var forward = DataFrame(
        [
            _nullable_ints(
                "s", [0, 1, 1, 0, 4, 4], [False, True, True, False, True, True]
            )
        ]
    )
    _eager_lazy(
        frame.select(col("s").fill_null(strategy="forward", limit=1)),
        frame.lazy().select(col("s").fill_null(strategy="forward", limit=1)),
        forward,
    )
    assert_frame(DataFrame([s.fill_null(strategy="forward", limit=1)]), forward)
    # backward -> 1 1 4 4 4 null
    var backward = DataFrame(
        [
            _nullable_ints(
                "s", [1, 1, 4, 4, 4, 0], [True, True, True, True, True, False]
            )
        ]
    )
    _eager_lazy(
        frame.select(col("s").fill_null(strategy="backward")),
        frame.lazy().select(col("s").fill_null(strategy="backward")),
        backward,
    )
    assert_frame(DataFrame([s.fill_null(strategy="backward")]), backward)
    # min -> 1 1 1 1 4 1; Series also takes mean (Polars: 2, truncated).
    var minimum = DataFrame([_ints("s", [1, 1, 1, 1, 4, 1])])
    _eager_lazy(
        frame.select(col("s").fill_null(strategy="min")),
        frame.lazy().select(col("s").fill_null(strategy="min")),
        minimum,
    )
    assert_frame(
        DataFrame([s.fill_null(strategy="mean")]),
        DataFrame([_ints("s", [2, 1, 2, 2, 4, 2])]),
    )
    with assert_raises():
        _ = frame.select(col("s").fill_null(strategy="zero"))
    with assert_raises():
        _ = frame.select(col("s").fill_null(strategy="min", limit=1))


def test_mode_keep_any_gives_one_mode() raises:
    var frame = DataFrame(
        [_ints("m", [1, 1, 2, 2, 3]), _strings("g", ["a", "a", "a", "b", "b"])]
    )
    # Every mode: 1 and 2 (ascending here). keep="any": one of them; this
    # library keeps the smallest.
    _eager_lazy(
        frame.select(col("m").mode(keep="all")),
        frame.lazy().select(col("m").mode(keep="all")),
        DataFrame([_ints("m", [1, 2])]),
    )
    _eager_lazy(
        frame.select(col("m").mode(keep="any")),
        frame.lazy().select(col("m").mode(keep="any")),
        DataFrame([_ints("m", [1])]),
    )
    # Polars: group_by("g").agg(pl.col("m").mode().first()): a has the
    # one mode 1; b's modes are 2 and 3, of which this keeps 2.
    _eager_lazy(
        frame.group_by("g", maintain_order=True).agg(col("m").mode(keep="any")),
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg(col("m").mode(keep="any")),
        DataFrame([_strings("g", ["a", "b"]), _ints("m", [1, 2])]),
    )
    assert_frame(
        DataFrame([frame.column("m").mode(keep="any")]),
        DataFrame([_ints("m", [1])]),
    )
    with assert_raises():
        _ = col("m").mode(keep="first")


def test_horizontal_ignore_nulls() raises:
    var frame = DataFrame(
        [
            Series(
                "p",
                Column[Bool](
                    [True, False, False, False], [True, False, True, False]
                ),
            ),
            Series(
                "q",
                Column[Bool](
                    [True, True, False, False], [True, True, False, False]
                ),
            ),
        ]
    )
    # Polars (as Narwhals runs it): all_horizontal over fill_null(True)
    # -> T T F T; any_horizontal over fill_null(False) -> T T F F.
    _eager_lazy(
        frame.select(all_horizontal("p", "q", ignore_nulls=True)),
        frame.lazy().select(all_horizontal("p", "q", ignore_nulls=True)),
        DataFrame([_bools("p", [True, True, False, True])]),
    )
    _eager_lazy(
        frame.select(any_horizontal(col("p"), col("q"), ignore_nulls=True)),
        frame.lazy().select(
            any_horizontal(col("p"), col("q"), ignore_nulls=True)
        ),
        DataFrame([_bools("p", [True, True, False, False])]),
    )
    # Kleene logic by default: null where the answer depends on a null.
    var kleene = frame.select(all_horizontal([col("p"), col("q")]))
    assert_true(kleene.item(1, "p").is_null())
    assert_true(kleene.item(3, "p").is_null())


def test_concat_takes_items_and_keyword_how() raises:
    var top = DataFrame([_ints("a", [1])])
    var bottom = DataFrame([_ints("b", [2])])
    var expected = DataFrame(
        [
            _nullable_ints("a", [1, 0], [True, False]),
            _nullable_ints("b", [0, 2], [False, True]),
        ]
    )
    _eager_lazy(
        concat(items=[top.copy(), bottom.copy()], how="diagonal"),
        concat(items=[top.lazy(), bottom.lazy()], how="diagonal"),
        expected,
    )


def test_to_dict_rows_and_iter_rows_named() raises:
    var frame = DataFrame([_ints("a", [1, 2]), _strings("s", ["x", "y"])])
    var series = frame.to_dict()
    assert_equal(series["a"].get(1).int64(), 2)
    var lists = frame.to_dict[as_series=False]()
    assert_equal(len(lists["s"]), 2)
    assert_equal(lists["s"][1].string(), "y")
    assert_equal(lists["a"][0].int64(), 1)
    var tuples = frame.rows()
    assert_equal(tuples[1][0].int64(), 2)
    var named = frame.rows[named=True]()
    assert_equal(len(named), 2)
    assert_equal(named[0]["s"].string(), "x")
    assert_equal(named[1]["a"].int64(), 2)
    var seen = List[String]()
    for row in frame.iter_rows[named=True]():
        seen.append(row["s"].string())
    assert_equal(seen, ["x", "y"])
    var count = 0
    for row in frame.iter_rows():
        assert_equal(row[0].int64(), Int64(count + 1))
        count += 1
    assert_equal(count, 2)
    # buffer_size sizes a conversion batch that views and up-front named
    # rows do not have, so any value gives the same rows.
    count = 0
    for row in frame.iter_rows(buffer_size=1):
        assert_equal(row[0].int64(), Int64(count + 1))
        count += 1
    assert_equal(count, 2)
    seen.clear()
    for row in frame.iter_rows[named=True](buffer_size=1):
        seen.append(row["s"].string())
    assert_equal(seen, ["x", "y"])


def test_pivot_maintain_order_keeps_first_appearance() raises:
    var frame = DataFrame(
        [
            _ints("ix", [2, 1, 2, 1]),
            _strings("col", ["a", "a", "b", "b"]),
            _ints("v", [1, 2, 3, 4]),
        ]
    )
    # Polars, with either maintain_order: ix=[2, 1], a=[1, 2], b=[3, 4].
    var expected = DataFrame(
        [_ints("ix", [2, 1]), _ints("a", [1, 2]), _ints("b", [3, 4])]
    )
    for keep in [True, False]:
        _eager_lazy(
            frame.pivot("col", index=["ix"], values="v", maintain_order=keep),
            frame.lazy().pivot(
                "col", ["a", "b"], index=["ix"], values="v", maintain_order=keep
            ),
            expected,
        )


def test_value_counts_parallel_gives_the_same_counts() raises:
    var series = _nullable_ints("x", [3, 1, 3, 0], [True, True, True, False])
    # Polars value_counts(sort=True, parallel=True): x=[3, 1, None],
    # count=[2, 1, 1]. Polars' counts are UInt32; Series counts are Int64
    # here (#2404).
    var expected = DataFrame(
        [
            _nullable_ints("x", [3, 1, 0], [True, True, False]),
            _ints("count", [2, 1, 1]),
        ]
    )
    assert_frame(series.value_counts(sort=True, parallel=True), expected)
    var frame = DataFrame([series.copy()])
    var plain = frame.select_exprs([col("x").value_counts(sort=True)])
    var hinted = col("x").value_counts(sort=True, parallel=True)
    assert_true(
        frame.select_exprs([hinted.copy()])
        .column("x")
        .equals(plain.column("x"))
    )
    assert_true(
        frame.lazy()
        .select_exprs([hinted.copy()])
        .collect()
        .column("x")
        .equals(plain.column("x"))
    )
