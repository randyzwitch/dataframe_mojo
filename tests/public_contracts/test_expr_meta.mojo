"""`Expr.meta()` answers questions about an expression from its nodes alone.
Expected values were checked against Polars 2.1's `Expr.meta`, except where
a comment says otherwise."""
# contract-group: api.inspect
from std.testing import assert_equal, assert_false, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    concat_str,
    exclude,
    lit,
    sum_horizontal,
    when,
)
from dataframe import all as all_columns
from dataframe import len as row_len
from dataframe import selectors as cs


def _names(expr: Expr) -> String:
    var out = String()
    for name in expr.meta().root_names():
        out += name + ","
    return out^


def test_output_name_follows_aliases_and_first_input() raises:
    assert_equal(col("a").meta().output_name(), "a")
    assert_equal(col("a").alias("b").meta().output_name(), "b")
    assert_equal((col("a") * col("b")).meta().output_name(), "a")
    assert_equal((lit(1) + col("a")).meta().output_name(), "literal")
    assert_equal(lit(1).meta().output_name(), "literal")
    assert_equal(row_len().meta().output_name(), "len")
    assert_equal(col("a").sum().over("g").meta().output_name(), "a")
    assert_equal(col("a").name().suffix("_x").meta().output_name(), "a_x")
    assert_equal(
        when(col("a") > 1)
        .then(col("b"))
        .otherwise(col("c"))
        .meta()
        .output_name(),
        "b",
    )
    assert_equal(concat_str([col("s"), col("t")]).meta().output_name(), "s")
    assert_equal(sum_horizontal(col("a"), col("b")).meta().output_name(), "a")
    # A selector names each output after the column it matches.
    with assert_raises(contains="selector"):
        _ = all_columns().meta().output_name()
    with assert_raises(contains="selector"):
        _ = cs.numeric().sum().meta().output_name()


def test_root_names_list_column_reads_in_order_with_repeats() raises:
    assert_equal(_names(col("a")), "a,")
    assert_equal(_names(col("a").alias("b")), "a,")
    assert_equal(_names(col("a") * col("b")), "a,b,")
    assert_equal(_names(col("a") + col("a") * 2), "a,a,")
    assert_equal(_names(lit(1)), "")
    assert_equal(_names(row_len()), "")
    assert_equal(_names(col("a").sum().over("g")), "a,g,")
    assert_equal(
        _names((col("a") - col("a").mean()).over(["g", "h"])), "a,a,g,h,"
    )
    assert_equal(_names(col("a").filter(col("b") > 0)), "a,b,")
    assert_equal(_names(col("a").sum() + col("b").mean()), "a,b,")
    # Polars lists the branches first (b, c, a); here the condition comes
    # first, in the order the expression was written.
    assert_equal(
        _names(when(col("a") > 1).then(col("b")).otherwise(col("c"))),
        "a,b,c,",
    )
    # Columns a selector matches are known only with a schema.
    assert_equal(_names(all_columns()), "")
    assert_equal(_names(exclude("a")), "")
    assert_equal(_names(cs.numeric()), "")


def test_column_literal_and_selection_predicates() raises:
    assert_true(col("a").meta().is_column())
    assert_false(col("a").alias("b").meta().is_column())
    assert_false(col("a").alias("a").meta().is_column())
    assert_false((col("a") * 2).meta().is_column())
    assert_false(all_columns().meta().is_column())

    assert_true(lit(1).meta().is_literal())
    assert_true(Expr(2.5).meta().is_literal())
    assert_true(lit("x").meta().is_literal())
    assert_false(lit(1).alias("x").meta().is_literal())
    assert_true(lit(1).alias("x").meta().is_literal(allow_aliasing=True))
    assert_false((lit(1) + col("a")).meta().is_literal())
    assert_false(lit(1).sum().meta().is_literal())

    assert_true(col("a").meta().is_column_selection())
    assert_false(col("a").alias("b").meta().is_column_selection())
    assert_true(
        col("a").alias("b").meta().is_column_selection(allow_aliasing=True)
    )
    assert_true(all_columns().meta().is_column_selection())
    assert_true(col("a", "b").meta().is_column_selection())
    assert_true(cs.numeric().meta().is_column_selection())
    assert_true(
        col("a")
        .name()
        .suffix("_x")
        .meta()
        .is_column_selection(allow_aliasing=True)
    )
    assert_false((col("a") * col("b")).meta().is_column_selection())

    assert_true(col("^a.*$").meta().is_regex_projection())
    assert_false(col("a").meta().is_regex_projection())

    assert_true(all_columns().meta().has_multiple_outputs())
    assert_true(col("a", "b").meta().has_multiple_outputs())
    assert_true(cs.numeric().sum().meta().has_multiple_outputs())
    assert_false(col("a").meta().has_multiple_outputs())


def test_shape_predicates() raises:
    # (expression, is_scalar, is_length_preserving, is_row_separable)
    var cases: List[Tuple[Expr, Bool, Bool, Bool]] = [
        (col("a"), False, True, True),
        (col("a").alias("b"), False, True, True),
        (col("a") * col("b"), False, True, True),
        (lit(1), True, False, True),
        (lit(1) + col("a"), False, True, True),
        (col("a").sum(), True, False, False),
        (col("a").sum().over("g"), False, True, False),
        (col("a").cum_sum(), False, True, False),
        (col("a").shift(1), False, True, False),
        (col("a").rank(), False, True, False),
        (col("a").sort(), False, True, False),
        (col("a").unique(), False, False, False),
        (col("a").head(2), False, False, False),
        (row_len(), True, False, False),
        (col("a").first(), True, False, False),
        (col("a").count(), True, False, False),
        (col("a").cast(DataType.INT32), False, True, True),
        (col("a").fill_null(0), False, True, True),
        (col("s").str().to_uppercase(), False, True, True),
        (
            when(col("a") > 1).then(col("b")).otherwise(col("c")),
            False,
            True,
            True,
        ),
        (sum_horizontal(col("a"), col("b")), False, True, True),
        (lit(1).sum(), True, False, False),
    ]
    for item in cases:
        var meta = item[0].meta()
        assert_equal(meta.is_scalar(), item[1], item[0].meta().tree_format())
        assert_equal(
            meta.is_length_preserving(), item[2], item[0].meta().tree_format()
        )
        assert_equal(
            meta.is_row_separable(), item[3], item[0].meta().tree_format()
        )
    # Polars calls a filter row separable (each batch can be filtered
    # alone); here a filter is a step over the whole column, as it is
    # evaluated, so it is not.
    assert_false(col("a").filter(col("b") > 0).meta().is_row_separable())
    assert_false(col("a").filter(col("b") > 0).meta().is_length_preserving())
    # A sum of aggregates is one value per input, not per row (Polars 2.1
    # reports True here).
    assert_false((col("a").sum() + col("b").mean()).meta().is_row_separable())
    assert_true((col("a").sum() + col("b").mean()).meta().is_scalar())
    with assert_raises(contains="several outputs"):
        _ = all_columns().meta().is_scalar()
    with assert_raises(contains="several outputs"):
        _ = cs.numeric().meta().is_row_separable()


def test_has_window() raises:
    # Not in Polars' meta namespace.
    assert_true(col("a").sum().over("g").meta().has_window())
    assert_true((col("a").sum().over("g") + 1).meta().has_window())
    assert_false(col("a").cum_sum().meta().has_window())
    assert_false(col("a").sum().meta().has_window())


def test_undo_aliases_restores_the_name_before_renames() raises:
    assert_equal(
        col("a").alias("b").meta().undo_aliases().meta().output_name(), "a"
    )
    assert_true(col("a").alias("b").meta().undo_aliases().meta().is_column())
    assert_equal(
        col("a")
        .alias("b")
        .alias("c")
        .meta()
        .undo_aliases()
        .meta()
        .output_name(),
        "a",
    )
    assert_equal(
        col("a").name().suffix("_x").meta().undo_aliases().meta().output_name(),
        "a",
    )
    assert_equal(
        lit(1).alias("x").meta().undo_aliases().meta().output_name(), "literal"
    )
    assert_equal(
        (col("a").alias("z") + col("b"))
        .meta()
        .undo_aliases()
        .meta()
        .output_name(),
        "a",
    )
    assert_equal(
        (col("a").alias("q") * 2)
        .alias("r")
        .meta()
        .undo_aliases()
        .meta()
        .output_name(),
        "a",
    )
    assert_equal(
        col("a").sum().over("g").meta().undo_aliases().meta().output_name(),
        "a",
    )
    # A selector's name operations are dropped too.
    var renamed = cs.numeric().name().suffix("_x")
    assert_false(renamed.meta().is_column_selection())
    assert_true(renamed.meta().undo_aliases().meta().is_column_selection())
    var frame = DataFrame(
        [
            Series("a", Column[Int64]([1, 2])),
            Series("s", Column[String](["x", "y"])),
        ]
    )
    var out = frame.select(renamed.meta().undo_aliases())
    assert_equal(out.columns()[0], "a")
    # The undone expression still evaluates, eager and lazy.
    var undone = (col("a") * 2).alias("r").meta().undo_aliases()
    assert_equal(frame.select(undone).columns()[0], "a")
    assert_equal(frame.lazy().select(undone).collect().columns()[0], "a")


def test_eq_and_tree_format() raises:
    assert_true(col("a").sum().meta().eq(col("a").sum()))
    assert_false(col("a").sum().meta().eq(col("a").mean()))
    assert_true(col("a").meta().ne(col("a").alias("b")))
    assert_equal(
        col("a").sum().over("g").meta().tree_format(),
        "over(partition_by=[g])\n  sum\n    col(a)\n",
    )
    assert_equal(
        (col("a") * 2).alias("r").meta().tree_format(),
        "alias(r)\n  *\n    col(a)\n    lit(2)\n",
    )
    assert_equal(
        when(col("a") > 1)
        .then(lit("x"))
        .otherwise(lit("y"))
        .meta()
        .tree_format(),
        'when\n  >\n    col(a)\n    lit(1)\n  lit("x")\n  lit("y")\n',
    )
    assert_equal(all_columns().meta().tree_format(), "all()\n")


def test_explain_tree_format() raises:
    var left = DataFrame(
        [Series("k", Column[Int64]([1, 2])), Series("v", Column[Int64]([3, 4]))]
    )
    var right = DataFrame(
        [Series("k", Column[Int64]([1, 2])), Series("w", Column[Int64]([5, 6]))]
    )
    var plan = left.lazy().filter(col("v") > 3).join(right.lazy(), on=["k"])
    var plain = plan.explain(streaming=False)
    var tree = plan.explain(streaming=False, format="tree")
    var plain_lines = plain.split("\n")
    var tree_lines = tree.split("\n")
    assert_equal(len(plain_lines), len(tree_lines))
    assert_true("├─ " in tree, tree)
    assert_true("└─ " in tree, tree)
    # Same operators, same order.
    for i in range(len(plain_lines)):
        var label = String(plain_lines[i].strip())
        assert_true(tree_lines[i].endswith(label), tree)
    with assert_raises(contains="explain format"):
        _ = plan.explain(format="dot")
