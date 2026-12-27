"""over() partitions by list, array and struct columns as by any other key:
rows whose key values are equal share a partition, null keys one of their
own. Each nested key here names the same partitions as a plain integer
column, so a window over either gives the same column. Eager and lazy, over
one chunk and several, with enough rows that partitions are split among
worker threads."""
# contract-group: expr.nested
from std.testing import assert_equal, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    StringColumn,
    StructColumn,
    col,
)
from dataframe.storage.column import _pack_bits
from tests.support.coverage_generators import chunk_layout


def _frame(n: Int) raises -> DataFrame:
    """g: the partition, i % 97. h: a second key, i % 3.
    lists: g repeated g % 3 + 1 times, null for g = 5.
    pairs: the array [g, -g], null for g = 6.
    records: {g // 10, text of g % 10}, null for g = 7; a null field for
    g = 8, which is a value like any other."""
    var g = List[Int64](capacity=n)
    var h = List[Int64](capacity=n)
    var v = List[Int64](capacity=n)
    var offsets = List[Int64](capacity=n + 1)
    var items = List[Int64]()
    var list_valid = List[Bool](capacity=n)
    var pair_offsets = List[Int64](capacity=n + 1)
    var pair_items = List[Int64](capacity=2 * n)
    var pair_valid = List[Bool](capacity=n)
    var tens = List[Int64](capacity=n)
    var tens_valid = List[Bool](capacity=n)
    var units = List[String](capacity=n)
    var record_valid = List[Bool](capacity=n)
    offsets.append(0)
    pair_offsets.append(0)
    for i in range(n):
        var group = Int64(i % 97)
        g.append(group)
        h.append(Int64(i % 3))
        v.append(Int64((i * 7919) % 1009 - 500))
        list_valid.append(group != 5)
        if group != 5:
            for _ in range(Int(group) % 3 + 1):
                items.append(group)
        offsets.append(Int64(len(items)))
        pair_valid.append(group != 6)
        pair_items.append(group)
        pair_items.append(-group)
        pair_offsets.append(Int64(len(pair_items)))
        tens.append(group // 10)
        tens_valid.append(group != 8)
        units.append(String(group % 10))
        record_valid.append(group != 7)
    var pairs = Series(
        "pairs",
        ListColumn(
            pair_offsets^,
            Series("item", Column[Int64](pair_items^)),
            _pack_bits(pair_valid),
        ),
    ).cast(DataType.array(DataType.INT64, 2))
    return DataFrame(
        [
            Series("g", Column[Int64](g^)),
            Series("h", Column[Int64](h^)),
            Series("v", Column[Int64](v^)),
            Series(
                "lists",
                ListColumn(
                    offsets^,
                    Series("item", Column[Int64](items^)),
                    _pack_bits(list_valid),
                ),
            ),
            pairs^,
            Series(
                "records",
                StructColumn(
                    [
                        Series("tens", Column[Int64](tens^, tens_valid^)),
                        Series("units", StringColumn(units^)),
                    ],
                    _pack_bits(record_valid),
                ),
            ),
        ]
    )


def _windows(key: String, second: String) -> List[Expr]:
    """Windows of every kind over `key`, and over `key` with `second`: a
    whole-partition aggregate, running and shifted values in row order, a
    rank, and an aggregate ordered by another column."""
    return [
        col("v").sum().over(key).alias("sum"),
        col("v").min().over(key).alias("min"),
        col("v").count().over(key).alias("count"),
        col("v").cum_sum().over(key).alias("running"),
        col("v").shift(1).over(key).alias("previous"),
        col("v").rank("ordinal").over(key).alias("rank"),
        col("v").first().over(key, order_by="v").alias("least"),
        col("v").max().over([key, second]).alias("pair_max"),
        col("v").cum_count().over([second, key]).alias("pair_count"),
    ]


def _names() -> List[Expr]:
    var names: List[String] = [
        "sum",
        "min",
        "count",
        "running",
        "previous",
        "rank",
        "least",
        "pair_max",
        "pair_count",
    ]
    var out = List[Expr]()
    for name in names:
        out.append(col(name))
    return out^


def _check(n: Int) raises:
    var source = _frame(n)
    var expected = source.with_columns(_windows("g", "h")).select_exprs(
        _names()
    )
    var keys: List[String] = ["lists", "pairs", "records"]
    for chunked in [False, True]:
        var frame = chunk_layout(source) if chunked else source.copy()
        for key in keys:
            var context = (
                key + (", chunked" if chunked else "") + ", " + String(n)
            )
            var eager = frame.with_columns(_windows(key, "h")).select_exprs(
                _names()
            )
            assert_true(eager.equals(expected), "eager over " + context)
            for streaming in [False, True]:
                var lazy = (
                    frame.lazy()
                    .with_columns(_windows(key, "h"))
                    .select_exprs(_names())
                    .collect(engine="cpu", streaming=streaming)
                )
                assert_true(lazy.equals(expected), "lazy over " + context)


def test_over_nested_keys_few_rows() raises:
    _check(300)


def test_over_nested_keys_many_rows() raises:
    _check(40000)


def test_over_two_nested_keys() raises:
    """Two nested keys together: the partitions of the pair (g, h)."""
    var source = _frame(5000).with_columns(
        (col("g") * 3 + col("h")).alias("both")
    )
    # h as a struct of one field.
    var frame = source.hstack(
        [Series("hs", StructColumn([source.column("h").rename("x")]))]
    )
    var expected = frame.select(col("v").sum().over("both").alias("o"))
    var window = col("v").sum().over(["lists", "hs"]).alias("o")
    assert_true(frame.select(window).equals(expected))
    assert_true(frame.lazy().select(window).collect().equals(expected))
    assert_equal(expected.height(), 5000)
