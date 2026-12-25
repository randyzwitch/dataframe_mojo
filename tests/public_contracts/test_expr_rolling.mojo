"""`Expr.rolling`: aggregations of duration windows as expressions. The
expected values are Polars 2.0's."""
# contract-group: expr.rolling_quantiles
from std.testing import assert_equal, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    StringColumn,
    all,
    col,
    len as row_len,
    lit,
    sum_horizontal,
    when,
)
from tests.support.coverage_compare import assert_frame
from tests.support.coverage_generators import chunk_layout

# A null in an expected column.
comptime NULL = -999


def _source() raises -> DataFrame:
    """Days 1, 2, 4, 5 and 8, with a null value on the second."""
    return DataFrame(
        [
            Series("t", Column[Int64]([1, 2, 4, 5, 8])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int64]([1, 0, 3, 4, 5], [True, False, True, True, True]),
            ),
            Series("g", Column[Int64]([1, 2, 1, 2, 1])),
        ]
    )


def _check(frame: DataFrame, expr: Expr, expected: List[Float64]) raises:
    """`expr` over `frame`, eager and lazy, as `expected`."""
    var exprs: List[Expr] = [expr.alias("v")]
    var results = List[DataFrame]()
    results.append(frame.select_exprs(exprs))
    results.append(chunk_layout(frame).with_columns(exprs))
    for optimize in [False, True]:
        for streaming in [False, True]:
            results.append(
                frame.lazy()
                .with_columns(exprs)
                .select(["v"])
                .collect(optimize=optimize, streaming=streaming, engine="cpu")
            )
    for result in results:
        var column = result.column("v").cast(DataType.FLOAT64)
        assert_equal(len(column), len(expected))
        for row in range(len(expected)):
            var item = column.get(row)
            assert_equal(item.is_null(), expected[row] == NULL)
            if not item.is_null():
                assert_equal(item.float64(), expected[row])


def test_closed_sides_and_offsets() raises:
    var frame = _source()
    var closed: List[String] = ["left", "right", "both", "none"]
    var sums: List[List[Float64]] = [
        [0, 1, 1, 3, 4],
        [1, 1, 3, 7, 5],
        [1, 1, 4, 7, 9],
        [0, 1, 0, 3, 0],
    ]
    var rows: List[List[Float64]] = [
        [0, 1, 2, 2, 1],
        [1, 2, 2, 2, 1],
        [1, 2, 3, 3, 2],
        [0, 1, 1, 1, 0],
    ]
    var offset_sums: List[List[Float64]] = [
        [1, 1, 7, 7, 5],
        [1, 3, 7, 4, 5],
        [1, 4, 7, 7, 5],
        [1, 0, 7, 4, 5],
    ]
    for k in range(4):
        _check(
            frame,
            col("x").sum().rolling("t", "3d", closed=closed[k]),
            sums[k],
        )
        _check(frame, row_len().rolling("t", "3d", closed=closed[k]), rows[k])
        _check(
            frame,
            col("x").sum().rolling("t", "3d", "-1d", closed[k]),
            offset_sums[k],
        )
    # A window after its row can be empty.
    _check(frame, col("x").min().rolling("t", "3d", "0d"), [3, 3, 4, 5, NULL])


def test_nested_uses() raises:
    var frame = _source()
    var sum = col("x").sum().rolling("t", "3d")
    _check(
        frame,
        col("x") - col("x").mean().rolling("t", "3d"),
        [0, NULL, 0, 0.5, 0],
    )
    # Two windows in one expression.
    _check(
        frame,
        sum * 10 + col("x").count().rolling("t", "9d", closed="left"),
        [10, 11, 31, 72, 53],
    )
    # An expression of aggregations, and an index computed from a column.
    _check(
        frame,
        ((col("x") * 2).max() - col("x").min()).rolling("t", "4d"),
        [1, 1, 5, 5, 6],
    )
    _check(
        frame,
        col("x").sum().rolling(col("t").dt().offset_by("1d"), "3d"),
        [1, 1, 3, 7, 5],
    )
    _check(
        frame,
        col("x").filter(col("g") == 1).sum().rolling("t", "3d"),
        [1, 1, 3, 3, 5],
    )
    # A window inside a window reads only the outer window's rows. (Polars
    # gives 1, 1, 1, 3, 3, which its answers over each outer window's rows
    # alone contradict.)
    _check(frame, sum.max().rolling("t", "2d"), [1, 1, 3, 7, 5])
    _check(frame, when(sum > 3).then(1).otherwise(0), [0, 0, 0, 1, 1])
    # Windows stay inside an over()'s partitions, whose rows interleave.
    _check(frame, sum.over("g"), [1, 0, 3, 4, 5])
    _check(
        frame,
        col("x") - col("x").sum().rolling("t", "9d").over("g"),
        [0, NULL, -1, 0, -4],
    )


def test_frame_operations() raises:
    var frame = _source()
    var sum = col("x").sum().rolling("t", "3d")
    for kept in [
        frame.filter(sum > 3),
        frame.lazy().filter(sum > 3).collect(),
    ]:
        assert_equal(kept.height(), 2)
        assert_equal(kept.item(0, "x").int64(), 4)
    assert_equal(frame.select(sum.max()).item(0, "x").int64(), 7)
    for grouped in [
        frame.group_by("g", maintain_order=True).agg(
            col("x").sum().rolling("t", "9d").max()
        ),
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg(col("x").sum().rolling("t", "9d").max())
        .collect(),
    ]:
        assert_equal(grouped.item(0, "x").int64(), 9)
        assert_equal(grouped.item(1, "x").int64(), 4)
    # A selector expands into a column each, under its own name.
    for counts in [
        frame.select(all().count().rolling("t", "3d")),
        frame.lazy().select(all().count().rolling("t", "3d")).collect(),
    ]:
        assert_equal(counts.width(), 3)
        assert_equal(counts.item(3, "t").int64(), 2)
        assert_equal(counts.item(2, "x").int64(), 1)
        assert_equal(counts.item(2, "g").int64(), 2)
    # A column renamed and shadowed below the window.
    var renamed = (
        frame.lazy()
        .with_columns((col("x") + 1).alias("y"))
        .with_columns((col("y") * 2).alias("x"))
        .select(col("x").sum().rolling("t", "3d"))
        .collect()
    )
    assert_equal(renamed.item(3, "x").int64(), 18)
    # implode() collects a window's rows.
    var lists = frame.select(col("x").implode().rolling("t", "3d"))
    assert_equal(
        lists.select(col("x").list().len()).item(3, "x").to_physical(), 2
    )
    var empty = frame.clear().select(sum)
    assert_equal(empty.height(), 0)
    assert_equal(empty.schema().dtypes()[0].name(), "int64")


def test_over_inside_a_window_stays_in_it() raises:
    var frame = _source().with_column(
        Series("o", Column[Int64]([5, 4, 3, 2, 1]))
    )
    var sums = col("x").sum().over("g").sum()
    _check(frame, sums.rolling("t", "9d"), [1, 1, 8, 16, 35])
    _check(
        frame,
        col("x").cum_sum().over("g", order_by="o").max().rolling("t", "4d"),
        [1, 1, 4, 4, 5],
    )
    var windows = frame.rolling("t", "9d").agg(sums)
    assert_equal(windows.item(4, "x").int64(), 35)


def test_unreduced_expressions_give_each_window_as_a_list() raises:
    """A value per row of the window: the list of them (#1774), as
    `DataFrame.rolling(...).agg` gives. The expected values are Polars
    2.0's."""
    var frame = _source()
    var exprs: List[Expr] = [
        col("x").rolling("t", "3d").alias("r"),
        col("x").cum_sum().rolling("t", "3d").alias("c"),
        col("x").rolling("t", "3d").over("g").alias("o"),
    ]
    var expected = DataFrame(
        [
            Series(
                "r",
                ListColumn(
                    [Int64(0), 1, 3, 5, 7, 8],
                    Series(
                        "item",
                        Column[Int64](
                            [1, 1, 0, 0, 3, 3, 4, 5],
                            [True, True, False, False, True, True, True, True],
                        ),
                    ),
                ),
            ),
            Series(
                "c",
                ListColumn(
                    [Int64(0), 1, 3, 5, 7, 8],
                    Series(
                        "item",
                        Column[Int64](
                            [1, 1, 0, 0, 3, 3, 7, 5],
                            [True, True, False, False, True, True, True, True],
                        ),
                    ),
                ),
            ),
            Series(
                "o",
                ListColumn(
                    [Int64(0), 1, 2, 3, 4, 5],
                    Series(
                        "item",
                        Column[Int64](
                            [1, 0, 3, 4, 5], [True, False, True, True, True]
                        ),
                    ),
                ),
            ),
        ]
    )
    assert_frame(frame.select_exprs(exprs), expected)
    assert_frame(chunk_layout(frame).select_exprs(exprs), expected)
    # A literal reads no rows: every window's value is the literal.
    _check(frame, lit(Int64(7)).rolling("t", "3d"), [7, 7, 7, 7, 7])
    for optimize in [False, True]:
        for streaming in [False, True]:
            assert_frame(
                frame.lazy()
                .select_exprs(exprs)
                .collect(optimize=optimize, streaming=streaming, engine="cpu"),
                expected,
            )


def test_rejected_windows() raises:
    var frame = _source()
    var sum = col("x").sum()
    with assert_raises(contains="not sorted"):
        _ = frame.reverse().select(sum.rolling("t", "3d"))
    with assert_raises(contains="not sorted"):
        _ = frame.lazy().reverse().select(sum.rolling("t", "3d")).collect()
    var late = frame.with_columns(
        when(col("g") == 1).then(col("t")).alias("late")
    )
    with assert_raises(contains="nulls"):
        _ = late.select(sum.rolling("late", "3d"))
    with assert_raises(contains="Date or Datetime index"):
        _ = frame.select(sum.rolling("g", "3d"))
    with assert_raises(contains="must be positive"):
        _ = frame.select(sum.rolling("t", "0d"))
    with assert_raises(contains="closed must be"):
        _ = frame.lazy().select(sum.rolling("t", "3d", closed="x")).collect()
    with assert_raises(contains="horizontal"):
        _ = frame.select(sum_horizontal([all()]).sum().rolling("t", "3d"))


def test_text_and_category_columns() raises:
    var frame = DataFrame(
        [
            _source().column("t"),
            Series("s", StringColumn(["b", "a", "b", "a", "a"])),
        ]
    )
    frame = frame.with_columns(
        [
            col("s").cast(DataType.enum(["b", "a"])).alias("e"),
            col("s").cast(DataType.CATEGORICAL).alias("c"),
        ]
    )
    var first: List[String] = ["b", "b", "a", "b", "a"]
    for name in [String("s"), "e", "c"]:
        var expr = col(name).first().rolling("t", "3d").alias("v")
        for result in [
            frame.select(expr),
            frame.lazy().select(expr).collect(),
        ]:
            for row in range(5):
                assert_equal(result.item(row, "v").string(), first[row])
    with assert_raises(contains="enum"):
        _ = frame.select(col("e").max().rolling("t", "3d"))
