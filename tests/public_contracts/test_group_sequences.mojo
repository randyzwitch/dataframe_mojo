"""Expression row selection retains nulls, positions, and group association."""
# contract-group: expr.group_sequences
from std.testing import assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    col,
    lit,
)
from tests.support.coverage_compare import assert_frame
from tests.support.coverage_generators import chunk_layout, offset_layout


def sequence_frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 0, 1, 2, 2])),
            Series(
                "x",
                Column[Int64](
                    [1, 2, 3, 4, 5, 6], [True, False, True, True, False, True]
                ),
            ),
            Series(
                "p",
                Column[Bool](
                    [True, True, False, True, True, False],
                    [True, True, True, False, True, True],
                ),
            ),
        ]
    )


def test_filter_preserves_selected_nulls_in_lists_len_first_and_reductions() raises:
    var frame = sequence_frame()
    var filtered = col("x").filter(col("p"))
    var expressions: List[Expr] = [
        filtered.sum().alias("sum"),
        filtered.len().alias("len"),
        filtered.count().alias("count"),
        filtered.first().alias("first"),
        filtered.alias("values"),
        filtered.drop_nulls().len().alias("nonnull"),
    ]
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 2])),
            Series("sum", Column[Int64]([1, 0, 0])),
            Series("len", Column[Int64]([1, 1, 1])),
            Series("count", Column[Int64]([1, 0, 0])),
            Series("first", Column[Int64]([1, 0, 0], [True, False, False])),
            Series(
                "values",
                ListColumn(
                    [Int64(0), 1, 2, 3],
                    Series(
                        "item", Column[Int64]([1, 0, 0], [True, False, False])
                    ),
                ),
            ),
            Series("nonnull", Column[Int64]([1, 0, 0])),
        ]
    )
    var flat = DataFrame(
        [Series("x", Column[Int64]([1, 0, 0], [True, False, False]))]
    )
    for source in [frame.copy(), chunk_layout(frame), offset_layout(frame)]:
        assert_frame(source.select(filtered), flat)
        assert_frame(
            source.group_by("g", maintain_order=True).agg(expressions), expected
        )
        for optimize in [False, True]:
            assert_frame(
                source.lazy()
                .group_by("g", maintain_order=True)
                .agg(expressions)
                .collect(engine="cpu", optimize=optimize, batch_size=1),
                expected,
            )
        assert_frame(
            source.select(col("x").filter(lit(False)).len().alias("n")),
            DataFrame([Series("n", Column[Int64]([0]))]),
        )
        assert_frame(
            source.select(col("x").filter(lit(True))), source.select(col("x"))
        )


def test_slice_gather_and_scalar_get_apply_to_each_group_before_aggregation() raises:
    var frame = sequence_frame()
    var expressions: List[Expr] = [
        col("x").head(1).alias("head"),
        col("x").tail(1).alias("tail"),
        col("x").slice(-1).sum().alias("sum"),
        col("x").get(-1).alias("get"),
        col("x").gather([1, 0, 1]).alias("gather"),
    ]
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 2])),
            Series(
                "head",
                ListColumn(
                    [Int64(0), 1, 2, 3],
                    Series(
                        "item", Column[Int64]([1, 0, 0], [True, False, False])
                    ),
                ),
            ),
            Series(
                "tail",
                ListColumn(
                    [Int64(0), 1, 2, 3],
                    Series("item", Column[Int64]([3, 4, 6])),
                ),
            ),
            Series("sum", Column[Int64]([3, 4, 6])),
            Series("get", Column[Int64]([3, 4, 6])),
            Series(
                "gather",
                ListColumn(
                    [Int64(0), 3, 6, 9],
                    Series(
                        "item",
                        Column[Int64](
                            [3, 1, 3, 4, 0, 4, 6, 0, 6],
                            [
                                True,
                                True,
                                True,
                                True,
                                False,
                                True,
                                True,
                                False,
                                True,
                            ],
                        ),
                    ),
                ),
            ),
        ]
    )
    for source in [frame.copy(), chunk_layout(frame), offset_layout(frame)]:
        assert_frame(
            source.group_by("g", maintain_order=True).agg(expressions), expected
        )
        assert_frame(
            source.lazy()
            .group_by("g", maintain_order=True)
            .agg(expressions)
            .collect(engine="cpu", batch_size=2),
            expected,
        )
        assert_frame(
            source.select(col("x").head(0)), source.select(col("x")).head(0)
        )
        assert_frame(
            source.select(col("x").tail(0)), source.select(col("x")).head(0)
        )
        assert_frame(
            source.select(col("x").gather(List[Int]())),
            source.select(col("x")).head(0),
        )
        # The window is placed, then clipped: of 6 rows, slice(-7, 3)
        # covers rows -1 to 1 and keeps two, slice(-100, 2) keeps none.
        assert_frame(
            source.select(col("x").slice(-7, 3)),
            source.select(col("x")).head(2),
        )
        assert_frame(
            source.lazy().select(col("x").slice(-7, 3)).collect(),
            source.select(col("x")).head(2),
        )
        assert_frame(
            source.select(col("x").slice(-100, 2)),
            source.select(col("x")).head(0),
        )


def test_sequence_validation_rejects_bad_predicates_indices_and_mixed_heights() raises:
    var source = sequence_frame()
    with assert_raises(contains="Boolean predicate"):
        _ = source.select(col("x").filter(col("x")))
    with assert_raises(contains="different lengths"):
        _ = source.select_exprs(
            [col("x").filter(col("p")).alias("short"), col("x")]
        )
    with assert_raises(contains="out of bounds"):
        _ = source.select(col("x").gather([-7]))
    with assert_raises(contains="out of bounds"):
        _ = source.head(0).select(col("x").get(0))
    with assert_raises(contains="nonnegative"):
        _ = source.select(col("x").head(-1))
    with assert_raises(contains="nonnegative"):
        _ = source.select(col("x").slice(0, -2))


def _pairs(values: List[Int64], valid: List[Bool]) raises -> ListColumn:
    """Three lists of two values each."""
    return ListColumn(
        [Int64(0), 2, 4, 6],
        Series("item", Column[Int64](values.copy(), valid.copy())),
    )


def test_unreduced_expressions_collect_a_list_per_group() raises:
    # A bare column, a window (cum_sum, shift) and row-wise arithmetic still
    # have a value per row, so each group's row holds their list; beside
    # them, reductions stay one value per group.
    var frame = sequence_frame().select(col("g"), col("x"))
    var expressions: List[Expr] = [
        col("x"),
        col("x").cum_sum().alias("cum"),
        col("x").shift(1).alias("shifted"),
        (col("x") * 2).alias("doubled"),
        col("x").sum().alias("sum"),
        col("x").cum_sum().last().alias("last_cum"),
    ]
    var halves: List[Bool] = [True, True, False, True, False, True]
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 2])),
            Series("x", _pairs([Int64(1), 3, 0, 4, 0, 6], halves)),
            Series("cum", _pairs([Int64(1), 4, 0, 4, 0, 6], halves)),
            Series(
                "shifted",
                _pairs(
                    [Int64(0), 1, 0, 0, 0, 0],
                    [False, True, False, False, False, False],
                ),
            ),
            Series("doubled", _pairs([Int64(2), 6, 0, 8, 0, 12], halves)),
            Series("sum", Column[Int64]([4, 4, 6])),
            Series("last_cum", Column[Int64]([4, 4, 6])),
        ]
    )
    for source in [frame.copy(), chunk_layout(frame), offset_layout(frame)]:
        assert_frame(
            source.group_by("g", maintain_order=True).agg(expressions), expected
        )
        assert_frame(source.group_by("g").agg(expressions).sort("g"), expected)
        for optimize in [False, True]:
            assert_frame(
                source.lazy()
                .group_by("g", maintain_order=True)
                .agg(expressions)
                .collect(engine="cpu", optimize=optimize, batch_size=1),
                expected,
            )
            assert_frame(
                source.lazy()
                .group_by("g")
                .agg(expressions)
                .sort("g")
                .collect(engine="cpu", optimize=optimize),
                expected,
            )
        # No rows: no groups, the same list and value types.
        var none = source.filter(col("g") > 9)
        assert_frame(none.group_by("g").agg(expressions), expected.head(0))
        assert_frame(
            none.lazy().group_by("g").agg(expressions).collect(),
            expected.head(0),
        )
    # String keys, the bare column's values in row order (#1745).
    var lettered = DataFrame(
        [
            Series("a", Column[Int64]([3, 1, 2, 1])),
            Series("k", Column[String](["x", "y", "x", "y"])),
        ]
    )
    var listed = DataFrame(
        [
            Series("k", Column[String](["x", "y"])),
            Series(
                "a",
                ListColumn(
                    [Int64(0), 2, 4],
                    Series("item", Column[Int64]([3, 2, 1, 1])),
                ),
            ),
        ]
    )
    assert_frame(
        lettered.group_by("k", maintain_order=True).agg(col("a")), listed
    )
    assert_frame(
        lettered.lazy()
        .group_by("k", maintain_order=True)
        .agg(col("a"))
        .collect(),
        listed,
    )


def test_literals_repeat_once_per_group() raises:
    # A literal reads no rows, so it is each group's value (#1773): alone,
    # beside reductions and lists of rows, and under arithmetic or a cast.
    # Inside an expression over a reduction it combines with each group's
    # reduced value.
    var frame = sequence_frame().select(col("g"), col("x"))
    var expressions: List[Expr] = [
        lit(1).alias("one"),
        col("x").sum().alias("sum"),
        lit("a").alias("text"),
        lit(1.5).alias("half"),
        lit(True).alias("flag"),
        (lit(1) + lit(2)).alias("three"),
        lit(7).cast(DataType.INT32).alias("narrow"),
        (lit(2) * col("x").sum() + lit(1)).alias("scaled"),
        col("x").alias("rows"),
    ]
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 2])),
            Series("one", Column[Int64]([1, 1, 1])),
            Series("sum", Column[Int64]([4, 4, 6])),
            Series("text", Column[String](["a", "a", "a"])),
            Series("half", Column[Float64]([1.5, 1.5, 1.5])),
            Series("flag", Column[Bool]([True, True, True])),
            Series("three", Column[Int64]([3, 3, 3])),
            Series("narrow", Column[Int32]([7, 7, 7])),
            Series("scaled", Column[Int64]([9, 9, 13])),
            Series(
                "rows",
                _pairs(
                    [Int64(1), 3, 0, 4, 0, 6],
                    [True, True, False, True, False, True],
                ),
            ),
        ]
    )
    var alone = expected.select("g", "one")
    for source in [frame.copy(), chunk_layout(frame), offset_layout(frame)]:
        assert_frame(
            source.group_by("g", maintain_order=True).agg(expressions), expected
        )
        assert_frame(source.group_by("g").agg(expressions).sort("g"), expected)
        assert_frame(
            source.group_by("g", maintain_order=True).agg(lit(1).alias("one")),
            alone,
        )
        for optimize in [False, True]:
            assert_frame(
                source.lazy()
                .group_by("g", maintain_order=True)
                .agg(expressions)
                .collect(engine="cpu", optimize=optimize, batch_size=1),
                expected,
            )
            assert_frame(
                source.lazy()
                .group_by("g")
                .agg(expressions)
                .sort("g")
                .collect(engine="cpu", optimize=optimize),
                expected,
            )
            assert_frame(
                source.lazy()
                .group_by("g", maintain_order=True)
                .agg(lit(1).alias("one"))
                .collect(engine="cpu", optimize=optimize),
                alone,
            )
        # No rows: no groups, the same types.
        var none = source.filter(col("g") > 9)
        assert_frame(none.group_by("g").agg(expressions), expected.head(0))
        assert_frame(
            none.lazy().group_by("g").agg(expressions).collect(),
            expected.head(0),
        )
    # Two keys, one of them computed.
    var paired = (
        frame.group_by(col("g"), (col("g") > 0).alias("late"))
        .agg(lit(1).alias("one"))
        .sort("g")
    )
    assert_frame(
        paired,
        DataFrame(
            [
                Series("g", Column[Int64]([0, 1, 2])),
                Series("late", Column[Bool]([False, True, True])),
                Series("one", Column[Int64]([1, 1, 1])),
            ]
        ),
    )
    # A literal named like a key is still refused.
    with assert_raises(contains="collides with grouping key"):
        _ = frame.group_by("g").agg(lit(1).alias("g"))
