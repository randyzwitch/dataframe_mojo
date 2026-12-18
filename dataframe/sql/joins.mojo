"""Joins whose ON holds conditions that are not equalities of keys.

The library's joins match rows by key. A condition that reads both sides,
such as `a.x < b.y`, is applied to the rows the keys matched; a left row
whose matches all fail it then counts as unmatched.
"""
from dataframe.expr import Expr, col, lit, when
from dataframe.lazy_api import LazyFrame

comptime _ROW_NUMBER = "__sql_row"
comptime _MATCHED = "__sql_matched"
comptime _KEY = "__sql_every_row"


def conditional_join(
    left: LazyFrame,
    right: LazyFrame,
    left_keys: List[String],
    right_keys: List[String],
    condition: Expr,
    how: String,
    left_names: List[String],
    right_names: List[String],
) raises -> LazyFrame:
    """The `left`, `semi` or `anti` join of rows whose keys are equal and for
    which `condition`, over both sides' columns, is true."""
    var keys = left_keys.copy()
    var other_keys = right_keys.copy()
    var rows = left.with_row_index(_ROW_NUMBER)
    var other = right.copy()
    if len(keys) == 0:
        # Every pair of rows.
        rows = rows.with_columns(lit(True).alias(_KEY))
        other = other.with_columns(lit(True).alias(_KEY))
        keys.append(_KEY)
        other_keys.append(_KEY)
    if how == "semi":
        return (
            rows.join(other, left_on=keys, right_on=other_keys, how="inner")
            .filter(condition)
            .unique([_ROW_NUMBER])
            .select(left_names)
        )
    var joined = rows.join(
        other.with_columns(lit(True).alias(_MATCHED)),
        left_on=keys,
        right_on=other_keys,
        how="left",
    ).with_columns(
        (col(_MATCHED).is_not_null() & condition)
        .fill_null(lit(False))
        .alias(_MATCHED)
    )
    var alone = ~col(_MATCHED).any().over(_ROW_NUMBER)
    if how == "anti":
        return joined.filter(alone).unique([_ROW_NUMBER]).select(left_names)
    # A left row without a match stays once, with nulls on the right.
    var first = col(_ROW_NUMBER).cum_count().over(_ROW_NUMBER) == Expr(1)
    var output = List[Expr]()
    for name in left_names:
        output.append(col(name))
    for name in right_names:
        output.append(when(col(_MATCHED)).then(col(name)).alias(name))
    return joined.filter(col(_MATCHED) | (alone & first)).select_exprs(output)
