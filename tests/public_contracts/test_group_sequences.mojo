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
    corr,
    lit,
    null,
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


def _constant_reductions() raises -> List[Expr]:
    return [
        lit(1).sum().alias("sum"),
        lit(1.5).sum().alias("float_sum"),
        lit(1).mean().alias("mean"),
        lit(1).count().alias("count"),
        lit(1).len().alias("len"),
        lit(1).std().alias("std"),
        lit("a").max().alias("text"),
        null(DataType.INT64).sum().alias("null_sum"),
        null(DataType.INT64).count().alias("null_count"),
        null(DataType.INT64).null_count().alias("nulls"),
        (lit(1) + lit(2)).sum().alias("three"),
        lit(True).sum().alias("true_sum"),
        lit(True).any().alias("any"),
        lit(1).n_unique().alias("distinct"),
        lit(1).first().alias("first"),
        lit(7).cast(DataType.INT32).min().alias("narrow"),
        lit(2).sum().max().alias("twice"),
        lit(1).median().alias("median"),
        lit(3).product().alias("product"),
    ]


def _constant_values(rows: Int) raises -> DataFrame:
    """What `_constant_reductions` give, repeated for `rows` rows: each is
    the reduction of a column holding the one value."""
    var one = DataFrame(
        [
            Series("sum", Column[Int64]([1])),
            Series("float_sum", Column[Float64]([1.5])),
            Series("mean", Column[Float64]([1.0])),
            Series("count", Column[Int64]([1])),
            Series("len", Column[Int64]([1])),
            Series("std", Column[Float64]([0.0], [False])),
            Series("text", Column[String](["a"])),
            Series("null_sum", Column[Int64]([0])),
            Series("null_count", Column[Int64]([0])),
            Series("nulls", Column[Int64]([1])),
            Series("three", Column[Int64]([3])),
            Series("true_sum", Column[UInt32]([1])),
            Series("any", Column[Bool]([True])),
            Series("distinct", Column[Int64]([1])),
            Series("first", Column[Int64]([1])),
            Series("narrow", Column[Int32]([7])),
            Series("twice", Column[Int64]([2])),
            Series("median", Column[Float64]([1.0])),
            Series("product", Column[Int64]([3])),
        ]
    )
    return one.take(List[Int](length=rows, fill=0))


def test_reductions_of_literals_are_of_one_value() raises:
    # A literal is one value whatever rows the input has, so its reduction
    # is that of a column holding the one value (#1926): the same for a
    # frame of any height and for every group.
    var frame = sequence_frame().select(col("g"), col("x"))
    var expressions = _constant_reductions()
    var selected = _constant_values(1)
    var keys = Series("g", Column[Int64]([0, 1, 2]))
    var grouped = DataFrame([keys.copy()]).hstack(_constant_values(3))
    # Beside a reduction of rows, inside arithmetic with one, as a list,
    # and combined with each row.
    var mixed: List[Expr] = [
        col("x").sum().alias("rows"),
        (col("x").sum() + lit(1).sum()).alias("both"),
        lit(1).implode().alias("list"),
    ]
    var singles = ListColumn(
        [Int64(0), 1, 2, 3], Series("item", Column[Int64]([1, 1, 1]))
    )
    var mixed_groups = DataFrame(
        [
            keys.copy(),
            Series("rows", Column[Int64]([4, 4, 6])),
            Series("both", Column[Int64]([5, 5, 7])),
            Series("list", singles.copy()),
        ]
    )
    var mixed_rows = DataFrame(
        [
            Series("rows", Column[Int64]([14])),
            Series("both", Column[Int64]([15])),
            Series(
                "list",
                ListColumn([Int64(0), 1], Series("item", Column[Int64]([1]))),
            ),
        ]
    )
    var by_row = (col("x") + lit(1).sum()).alias("x")
    var shifted = DataFrame(
        [
            Series(
                "x",
                Column[Int64](
                    [2, 0, 4, 5, 0, 7], [True, False, True, True, False, True]
                ),
            )
        ]
    )
    var shifted_groups = DataFrame(
        [
            keys.copy(),
            Series(
                "x",
                _pairs(
                    [Int64(2), 4, 0, 5, 0, 7],
                    [True, True, False, True, False, True],
                ),
            ),
        ]
    )
    for source in [frame.copy(), chunk_layout(frame), offset_layout(frame)]:
        assert_frame(source.select_exprs(expressions), selected)
        assert_frame(source.select_exprs(mixed), mixed_rows)
        assert_frame(source.select(by_row), shifted)
        assert_frame(
            source.select(lit(1).sum().alias("sum")), selected.select("sum")
        )
        assert_frame(
            source.group_by("g", maintain_order=True).agg(expressions), grouped
        )
        assert_frame(source.group_by("g").agg(expressions).sort("g"), grouped)
        assert_frame(
            source.group_by("g", maintain_order=True).agg(mixed), mixed_groups
        )
        assert_frame(
            source.group_by("g", maintain_order=True).agg(by_row),
            shifted_groups,
        )
        # Every row takes the one value.
        assert_frame(
            source.select(col("g")).with_columns(lit(1).sum().alias("sum")),
            DataFrame(
                [
                    Series("g", Column[Int64]([0, 1, 0, 1, 2, 2])),
                    Series("sum", Column[Int64]([1, 1, 1, 1, 1, 1])),
                ]
            ),
        )
        assert_frame(
            source.filter(col("x") > lit(3).sum()).select("x"),
            DataFrame([Series("x", Column[Int64]([4, 6]))]),
        )
        for optimize in [False, True]:
            for batch_size in [1, 1024]:
                assert_frame(
                    source.lazy()
                    .select_exprs(expressions)
                    .collect(
                        engine="cpu", optimize=optimize, batch_size=batch_size
                    ),
                    selected,
                )
                assert_frame(
                    source.lazy()
                    .select_exprs(mixed)
                    .collect(
                        engine="cpu", optimize=optimize, batch_size=batch_size
                    ),
                    mixed_rows,
                )
                assert_frame(
                    source.lazy()
                    .group_by("g", maintain_order=True)
                    .agg(expressions)
                    .collect(
                        engine="cpu", optimize=optimize, batch_size=batch_size
                    ),
                    grouped,
                )
                assert_frame(
                    source.lazy()
                    .group_by("g", maintain_order=True)
                    .agg(mixed)
                    .collect(
                        engine="cpu", optimize=optimize, batch_size=batch_size
                    ),
                    mixed_groups,
                )
            assert_frame(
                source.lazy()
                .group_by("g")
                .agg(expressions)
                .sort("g")
                .collect(engine="cpu", optimize=optimize),
                grouped,
            )
            assert_frame(
                source.lazy().select(by_row).collect(optimize=optimize), shifted
            )
            assert_frame(
                source.lazy()
                .group_by("g", maintain_order=True)
                .agg(by_row)
                .collect(optimize=optimize),
                shifted_groups,
            )
            assert_frame(
                source.lazy()
                .filter(col("x") > lit(3).sum())
                .select("x")
                .collect(optimize=optimize),
                DataFrame([Series("x", Column[Int64]([4, 6]))]),
            )
        # No rows: the one value still, and no groups to repeat it for.
        var none = source.filter(col("g") > 9)
        assert_frame(none.select_exprs(expressions), selected)
        assert_frame(none.lazy().select_exprs(expressions).collect(), selected)
        assert_frame(none.group_by("g").agg(expressions), grouped.head(0))
        assert_frame(
            none.lazy().group_by("g").agg(expressions).collect(),
            grouped.head(0),
        )


def test_reductions_of_literals_repeat_for_many_groups() raises:
    # More groups than one batch of rows: one value for each.
    var count = 5000
    var keys = List[Int64](capacity=2 * count)
    for row in range(2 * count):
        keys.append(Int64(row % count))
    var frame = DataFrame([Series("g", Column[Int64](keys^))])
    var expressions: List[Expr] = [
        lit(1).sum().alias("sum"),
        lit(2).alias("two"),
        (col("g").len() + lit(1).max()).alias("more"),
    ]
    var eager = frame.group_by("g").agg(expressions)
    var lazy = frame.lazy().group_by("g").agg(expressions).collect()
    for result in [eager.copy(), lazy.copy()]:
        assert_frame(
            result.select(
                col("g").len().alias("groups"),
                col("sum").sum(),
                col("two").sum(),
                col("more").sum(),
            ),
            DataFrame(
                [
                    Series("groups", Column[Int64]([5000])),
                    Series("sum", Column[Int64]([5000])),
                    Series("two", Column[Int64]([10000])),
                    Series("more", Column[Int64]([15000])),
                ]
            ),
        )


def _nested_frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 0, 1, 2, 2])),
            Series(
                "x",
                Column[Int64](
                    [1, 0, 3, 4, 0, 6], [True, False, True, True, False, True]
                ),
            ),
            Series("y", Column[Float64]([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])),
        ]
    )


def _nested_reductions() raises -> List[Expr]:
    return [
        # Rows against their group's aggregate, reduced.
        (col("x") - col("x").mean()).abs().sum().alias("deviation"),
        (col("y") / col("y").sum()).max().alias("share"),
        (col("x") - col("x").min()).first().alias("first"),
        (col("x") > col("x").mean()).sum().alias("above"),
        # A reduction of one value per group.
        col("x").sum().max().alias("sum_max"),
        col("y").mean().sum().alias("mean_sum"),
        col("x").count().sum().alias("count_sum"),
        col("y").sum().std().alias("sum_std"),
        # Aggregates two levels down, and beside a literal's reduction.
        (col("y") - (col("y") - col("y").mean()).abs().mean())
        .sum()
        .alias("twice"),
        (col("y") - col("y").mean() + lit(1).sum()).sum().alias("literal"),
    ]


def test_reductions_read_aggregates_inside_their_input() raises:
    # An aggregate inside a reduction's input is its group's value at each
    # of the group's rows (the whole frame's in a select), and a reduction
    # of a reduction is of the one value per group (#1772).
    var frame = _nested_frame()
    var expressions = _nested_reductions()
    var selected = DataFrame(
        [
            Series("deviation", Column[Float64]([6.0])),
            Series("share", Column[Float64]([32.0 / 63.0])),
            Series("first", Column[Int64]([0])),
            Series("above", Column[UInt32]([2])),
            Series("sum_max", Column[Int64]([14])),
            Series("mean_sum", Column[Float64]([10.5])),
            Series("count_sum", Column[Int64]([4])),
            Series("sum_std", Column[Float64]([0.0], [False])),
            Series("twice", Column[Float64]([9.0])),
            Series("literal", Column[Float64]([6.0])),
        ]
    )
    var keys = Series("g", Column[Int64]([0, 1, 2]))
    var none: List[Bool] = [False, False, False]
    var grouped = DataFrame(
        [
            keys.copy(),
            Series("deviation", Column[Float64]([2.0, 0.0, 0.0])),
            Series("share", Column[Float64]([0.8, 0.8, 32.0 / 48.0])),
            Series("first", Column[Int64]([0, 0, 0], [True, False, False])),
            Series("above", Column[UInt32]([1, 0, 0])),
            Series("sum_max", Column[Int64]([4, 4, 6])),
            Series("mean_sum", Column[Float64]([2.5, 5.0, 24.0])),
            Series("count_sum", Column[Int64]([2, 1, 1])),
            Series("sum_std", Column[Float64]([0.0, 0.0, 0.0], none.copy())),
            Series("twice", Column[Float64]([2.0, 4.0, 32.0])),
            Series("literal", Column[Float64]([2.0, 2.0, 2.0])),
        ]
    )
    # Unreduced, the rows against their group's mean are a list per group.
    var centered = (col("x") - col("x").mean()).alias("centered")
    var lists = DataFrame(
        [
            keys.copy(),
            Series(
                "centered",
                ListColumn(
                    [Int64(0), 2, 4, 6],
                    Series(
                        "item",
                        Column[Float64](
                            [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                            [True, True, False, True, False, True],
                        ),
                    ),
                ),
            ),
        ]
    )
    var deviation = expressions[0].copy()
    var partitioned = DataFrame(
        [
            Series(
                "deviation", Column[Float64]([2.0, 0.0, 2.0, 0.0, 0.0, 0.0])
            )
        ]
    )
    var broadcast = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 0, 1, 2, 2])),
            Series(
                "deviation", Column[Float64]([6.0, 6.0, 6.0, 6.0, 6.0, 6.0])
            ),
        ]
    )
    for source in [frame.copy(), chunk_layout(frame), offset_layout(frame)]:
        assert_frame(source.select(expressions), selected)
        assert_frame(
            source.group_by("g", maintain_order=True).agg(expressions), grouped
        )
        assert_frame(source.group_by("g").agg(expressions).sort("g"), grouped)
        assert_frame(
            source.group_by("g", maintain_order=True).agg(centered), lists
        )
        assert_frame(source.select(deviation.over("g")), partitioned)
        assert_frame(
            source.select(col("g")).hstack(
                source.with_columns(deviation).select("deviation")
            ),
            broadcast,
        )
        for optimize in [False, True]:
            for batch_size in [1, 1024]:
                assert_frame(
                    source.lazy()
                    .select(expressions)
                    .collect(
                        engine="cpu", optimize=optimize, batch_size=batch_size
                    ),
                    selected,
                )
                assert_frame(
                    source.lazy()
                    .group_by("g", maintain_order=True)
                    .agg(expressions)
                    .collect(
                        engine="cpu", optimize=optimize, batch_size=batch_size
                    ),
                    grouped,
                )
            assert_frame(
                source.lazy()
                .group_by("g")
                .agg(expressions)
                .sort("g")
                .collect(engine="cpu", optimize=optimize),
                grouped,
            )
            assert_frame(
                source.lazy()
                .group_by("g", maintain_order=True)
                .agg(centered)
                .collect(optimize=optimize),
                lists,
            )
            assert_frame(
                source.lazy()
                .select(deviation.over("g"))
                .collect(optimize=optimize),
                partitioned,
            )
            assert_frame(
                source.lazy()
                .with_columns(deviation)
                .select("g", "deviation")
                .collect(optimize=optimize),
                broadcast,
            )
        # No rows: a select still gives its one row, a grouping no groups.
        var empty = source.filter(col("g") > 9)
        assert_frame(
            empty.select(deviation, col("x").sum().max().alias("sum_max")),
            DataFrame(
                [
                    Series("deviation", Column[Float64]([0.0])),
                    Series("sum_max", Column[Int64]([0])),
                ]
            ),
        )
        assert_frame(empty.group_by("g").agg(expressions), grouped.head(0))
        assert_frame(
            empty.lazy().group_by("g").agg(expressions).collect(),
            grouped.head(0),
        )
    # A correlation's two inputs must each be plain rows.
    with assert_raises(contains="without nested aggregates"):
        _ = frame.select(corr(col("y") - col("y").mean(), col("y")))


def test_nested_reductions_over_many_groups() raises:
    # More groups than one batch of rows, each group's rows apart.
    var count = 5000
    var keys = List[Int64](capacity=4 * count)
    var values = List[Float64](capacity=4 * count)
    for row in range(4 * count):
        keys.append(Int64(row % count))
        values.append(Float64(row))
    var frame = DataFrame(
        [
            Series("g", Column[Int64](keys^)),
            Series("y", Column[Float64](values^)),
        ]
    )
    # Group g holds g, g + 5000, g + 10000 and g + 15000: 20000 from its mean.
    var deviation = (col("y") - col("y").mean()).abs().sum().alias("d")
    var eager = frame.group_by("g").agg(deviation)
    var lazy = frame.lazy().group_by("g").agg(deviation).collect()
    for result in [eager.copy(), lazy.copy()]:
        assert_frame(
            result.select(
                col("g").len().alias("groups"),
                col("d").min().alias("least"),
                col("d").max().alias("most"),
            ),
            DataFrame(
                [
                    Series("groups", Column[Int64]([5000])),
                    Series("least", Column[Float64]([20000.0])),
                    Series("most", Column[Float64]([20000.0])),
                ]
            ),
        )
