"""SQL forms the TPC-DS queries need beyond those of test_sql_select.mojo.

`tests/sql/check_answers.py --tpcds SCALE` compares all 99 queries with
DuckDB.
"""
# contract-group: sql
from std.collections import Dict
from std.testing import assert_equal, assert_true

from dataframe import Column, DataFrame, Series, sql, to_csv_string


def _frames() raises -> Dict[String, DataFrame]:
    var frames = Dict[String, DataFrame]()
    frames["t"] = DataFrame(
        [
            Series(
                "i",
                Column[Int32](
                    [1, 2, 0, 4, 2, 7], [True, True, False, True, True, True]
                ),
            ),
            Series(
                "j",
                Column[Int64](
                    [10, -20, 30, 0, 5, 5],
                    [True, True, True, False, True, True],
                ),
            ),
            Series(
                "g",
                Column[String](
                    ["x", "x", "y", "y", "", ""],
                    [True, True, True, True, False, False],
                ),
            ),
        ]
    )
    frames["u"] = DataFrame(
        [
            Series("k", Column[Int32]([2, 7, 9])),
            Series("name", Column[String](["two", "seven", "nine"])),
        ]
    )
    return frames^


def _gives(query: String, expected: String) raises:
    """The result as CSV, with rows separated by ` / `."""
    var text = to_csv_string(sql(query, _frames()).collect())
    var rows = String(text[byte = 0 : text.byte_length() - 1]).replace(
        "\n", " / "
    )
    assert_equal(rows, expected, query)


def test_where_filters_the_kept_side_of_an_outer_join() raises:
    """A part of WHERE that reads only the side an outer join keeps gives
    the same rows applied before the join; the other parts see the joined
    rows, nulls included."""
    _gives(
        "SELECT a.i, b.j FROM t a LEFT JOIN t b ON a.i = b.i AND b.j > 4"
        " WHERE a.i + 1 > 2 ORDER BY a.i, a.j",
        "i,j / 2,5 / 2,5 / 4, / 7,5",
    )
    _gives(
        "SELECT a.i, b.j FROM t a LEFT JOIN t b ON a.i = b.i AND b.j > 5"
        " WHERE a.i > 1 AND b.j IS NULL ORDER BY a.i, a.j",
        "i,j / 2, / 2, / 4, / 7,",
    )
    _gives(
        "SELECT a.j, b.i FROM t a RIGHT JOIN t b ON a.i = b.i AND a.j > 4"
        " WHERE b.i + 1 > 2 ORDER BY b.i, b.j",
        "j,i / 5,2 / 5,2 / ,4 / 5,7",
    )
    _gives(
        "SELECT a.i, b.i other FROM t a FULL JOIN t b ON a.i = b.j"
        " WHERE a.i > 1 ORDER BY a.i, other",
        "i,other / 2, / 2, / 4, / 7,",
    )
    _gives(
        "SELECT i FROM t SEMI JOIN t b ON t.i = b.i - 1 WHERE t.j > 0"
        " ORDER BY i",
        "i / 1",
    )


def test_where_joins_the_tables_under_an_outer_join() raises:
    """An equality in WHERE between two tables of the kept side is a key of
    their join, and outer joins may follow one another."""
    _gives(
        "SELECT a.i, b.j, c.g FROM t a JOIN t b ON a.i = b.i"
        " LEFT JOIN t c ON c.j = a.j AND c.g = 'x'"
        " WHERE a.j <= b.j AND a.g = b.g ORDER BY 1, 2, 3",
        "i,j,g / 1,10,x / 2,-20,x",
    )
    _gives(
        "SELECT a.i, b.j, c.j cj FROM t a LEFT JOIN t b ON a.i = b.j"
        " LEFT JOIN t c ON a.j = c.j + 5 WHERE a.i < 7 ORDER BY 1, 2, 3",
        "i,j,cj / 1,,5 / 1,,5 / 2,, / 2,, / 4,,",
    )


def test_the_filter_runs_below_the_outer_join() raises:
    var plan = sql(
        "SELECT a.i, b.j FROM t a LEFT JOIN t b ON a.i = b.i"
        " WHERE a.i + 1 > 2",
        _frames(),
    ).explain()
    var join = plan.find("JOIN left")
    var filter = plan.find("FILTER")
    assert_true(Bool(join) and Bool(filter), plan)
    assert_true(join.value() < filter.value(), plan)


def test_a_name_of_both_sides_is_still_refused() raises:
    var found = String("no error")
    try:
        _ = sql(
            "SELECT a.i FROM t a LEFT JOIN t b ON a.i = b.i WHERE j > 1",
            _frames(),
        )
    except error:
        found = String(error)
    assert_true("SQL error at line 1, column 54: " in found, found)
    assert_true("matches both 'a.j' and 'b.j'" in found, found)


def _joins(query: String, kind: String) raises:
    """Whether the plan has a join of `kind` and no outer join besides."""
    var plan = sql(query, _frames()).explain()
    assert_true(Bool(plan.find("JOIN " + kind)), query + "\n" + plan)
    if kind != "left":
        assert_true(not Bool(plan.find("JOIN left")), query + "\n" + plan)


def test_an_outer_join_whose_unmatched_rows_where_drops_is_inner() raises:
    """A row the join adds for a row with no match has nulls on the other
    side. When WHERE, or the ON of an inner join above, cannot be true of
    such a row, the join is planned as an inner join."""
    var on = "SELECT a.i, b.j FROM t a LEFT JOIN t b ON a.i = b.i "
    _gives(on + "WHERE b.j > 4 ORDER BY 1, 2", "i,j / 1,10 / 2,5 / 2,5 / 7,5")
    _joins(on + "WHERE b.j > 4", "inner")
    _gives(
        on + "WHERE b.j IS NOT NULL AND a.j < 10 ORDER BY 1, 2",
        "i,j / 2,-20 / 2,-20 / 2,5 / 2,5 / 7,5",
    )
    _joins(on + "WHERE b.j IS NOT NULL AND a.j < 10", "inner")
    _gives(
        on + "WHERE b.j BETWEEN 5 AND 10 ORDER BY 1, 2",
        "i,j / 1,10 / 2,5 / 2,5 / 7,5",
    )
    _joins(on + "WHERE b.j BETWEEN 5 AND 10", "inner")
    _gives(
        "SELECT a.i, b.g FROM t a LEFT JOIN t b ON a.i = b.i"
        " WHERE b.g LIKE 'x%' ORDER BY 1, 2",
        "i,g / 1,x / 2,x / 2,x",
    )
    _joins(on + "WHERE b.g LIKE 'x%'", "inner")
    # Each side of an OR must fail for the unmatched rows.
    _gives(
        on + "WHERE b.j IN (5, 10) OR b.i = 4 ORDER BY 1, 2",
        "i,j / 1,10 / 2,5 / 2,5 / 4, / 7,5",
    )
    _joins(on + "WHERE b.j IN (5, 10) OR b.i = 4", "inner")
    _gives(
        on + "WHERE (b.j > 4) IS TRUE ORDER BY 1, 2",
        "i,j / 1,10 / 2,5 / 2,5 / 7,5",
    )
    _joins(on + "WHERE (b.j > 4) IS TRUE", "inner")
    _gives(
        "SELECT a.j, b.i FROM t a RIGHT JOIN t b ON a.i = b.i"
        " WHERE a.j + 1 < 7 ORDER BY 1, 2",
        "j,i / -20,2 / -20,2 / 5,2 / 5,2 / 5,7",
    )
    _joins(
        "SELECT a.j, b.i FROM t a RIGHT JOIN t b ON a.i = b.i"
        " WHERE a.j + 1 < 7",
        "inner",
    )
    # An equality with a third table: the join can now start from it.
    var third = (
        "SELECT a.i, b.j, u.name FROM t a LEFT JOIN t b"
        " ON a.i = b.i AND b.j > 4"
    )
    _gives(
        third + ", u WHERE b.i = u.k ORDER BY 1, 2",
        "i,j,name / 2,5,two / 2,5,two / 7,5,seven",
    )
    _joins(third + ", u WHERE b.i = u.k", "inner")
    _gives(
        third + " JOIN u ON b.i = u.k ORDER BY 1, 2",
        "i,j,name / 2,5,two / 2,5,two / 7,5,seven",
    )
    _joins(third + " JOIN u ON b.i = u.k", "inner")
    # Both joins of a nested pair, from one condition on the innermost.
    var nested = (
        "SELECT a.i, b.j, c.j cj FROM t a LEFT JOIN (t b LEFT JOIN t c"
        " ON b.j = c.j AND c.i = 7) ON a.i = b.i WHERE c.j = 5"
    )
    _gives(nested + " ORDER BY 1, 2, 3", "i,j,cj / 2,5,5 / 2,5,5 / 7,5,5")
    _joins(nested, "inner")


def test_an_outer_join_where_may_keep_unmatched_rows_stays_outer() raises:
    var on = (
        "SELECT a.i, b.j FROM t a LEFT JOIN t b ON a.i = b.i AND b.j > 5"
        " WHERE "
    )
    var order = " ORDER BY a.i, a.j"
    var unmatched = "i,j / 2, / 2, / 4, / 7, / ,"
    var with_match = "i,j / 1,10 / 2, / 2, / 4, / 7, / ,"
    _gives(on + "b.j IS NULL" + order, unmatched)
    _joins(on + "b.j IS NULL", "left")
    _gives(on + "coalesce(b.j, 0) = 0" + order, unmatched)
    _joins(on + "coalesce(b.j, 0) = 0", "left")
    _gives(on + "b.j = 10 OR b.j IS NULL" + order, with_match)
    _joins(on + "b.j = 10 OR b.j IS NULL", "left")
    _gives(
        on + "CASE WHEN b.j IS NULL THEN true ELSE b.j > 5 END" + order,
        with_match,
    )
    _joins(on + "CASE WHEN b.j IS NULL THEN true ELSE b.j > 5 END", "left")
    _gives(on + "b.j > 5 OR a.i = 4" + order, "i,j / 1,10 / 4,")
    _joins(on + "b.j > 5 OR a.i = 4", "left")
    _gives(on + "(b.j > 5) IS NOT TRUE" + order, unmatched)
    _joins(on + "(b.j > 5) IS NOT TRUE", "left")
    _gives(on + "b.j IS NOT DISTINCT FROM NULL" + order, unmatched)
    _joins(on + "b.j IS NOT DISTINCT FROM NULL", "left")
    _gives(on + "NOT (b.j IS NOT NULL)" + order, unmatched)
    _joins(on + "NOT (b.j IS NOT NULL)", "left")
    _gives(on + "a.j > 0" + order, "i,j / 1,10 / 2, / 7, / ,")
    _joins(on + "a.j > 0", "left")


def test_where_stays_above_the_side_an_outer_join_fills() raises:
    """A side an outer join may fill with nulls is never filtered by WHERE
    first, even when that side is a join that keeps its own left rows:
    `a` 1 matches only `b` 1, which WHERE drops, so `a` 1 is gone rather
    than null-extended (#2365)."""
    var nest = "(t b LEFT JOIN u c ON b.i = c.k)"
    var shown = "SELECT a.i, b.j, c.name FROM "
    var order = " ORDER BY 1, 2, 3"
    var kept = (
        "i,j,name / 2,-20,two / 2,5,seven / 2,5,two / 4,, / 7,5,seven"
        " / 7,5,two / ,30,"
    )
    var left = shown + "t a LEFT JOIN " + nest + " ON a.j = b.j WHERE "
    _gives(
        left + "b.i > 1" + order,
        "i,j,name / 2,-20,two / 2,5,seven / 2,5,two / 7,5,seven / 7,5,two",
    )
    # `b.i > 1` is untrue of the rows the outer join adds, so that join is
    # inner; the nested one stays a LEFT join, as `c` may be missing.
    var plan = sql(left + "b.i > 1", _frames()).explain()
    assert_true(Bool(plan.find("JOIN inner")), plan)
    _gives(left + "b.i > 1 OR b.i IS NULL" + order, kept)
    _gives(left + "coalesce(b.i, 2) > 1" + order, kept)
    _gives(
        shown
        + nest
        + " RIGHT JOIN t a ON a.j = b.j WHERE b.i > 1 OR b.i IS NULL"
        + order,
        kept,
    )
    _gives(
        shown
        + "t a FULL JOIN "
        + nest
        + " ON a.j = b.j WHERE b.i > 1 OR b.i IS NULL"
        + order,
        kept + " / ,,",
    )
    _gives(
        shown
        + nest
        + " FULL JOIN t a ON a.j = b.j WHERE b.i > 1 OR b.i IS NULL"
        + order,
        kept + " / ,,",
    )
    # Two levels down: `c` is filled by the joins on both sides of it.
    _gives(
        "SELECT a.i, b.j, c.j cj, d.name FROM t a LEFT JOIN (t b LEFT JOIN"
        " (t c LEFT JOIN u d ON c.i = d.k) ON b.i = c.i) ON a.j = b.j"
        " WHERE c.i > 1 OR c.i IS NULL ORDER BY 1, 2, 3, 4",
        "i,j,cj,name / 2,-20,-20,two / 2,-20,5,two / 2,5,-20,two"
        " / 2,5,5,seven / 2,5,5,two / 4,,, / 7,5,-20,two / 7,5,5,seven"
        " / 7,5,5,two / ,30,,",
    )


def test_where_does_not_reach_the_hidden_side_of_a_semi_join() raises:
    """A SEMI or ANTI join shows its left side only, so `j` in WHERE is the
    left table's `j` even when a table on the right has a `j` too."""
    _gives(
        "SELECT i, j FROM t SEMI JOIN (t b LEFT JOIN u ON u.k = b.i)"
        " ON t.i = b.i WHERE j > 0 ORDER BY 1, 2",
        "i,j / 1,10 / 2,5 / 7,5",
    )
    _gives(
        "SELECT t.i, t.j FROM t SEMI JOIN (u LEFT JOIN t b"
        " ON u.k = b.i AND b.j < 0) ON t.i = u.k AND b.j IS NULL"
        " WHERE j > 0 ORDER BY 1, 2",
        "i,j / 7,5",
    )
    _gives(
        "SELECT t.i, t.j FROM t ANTI JOIN (u LEFT JOIN t b"
        " ON u.k = b.i AND b.j < 0) ON t.i = u.k AND b.j IS NULL"
        " WHERE j > 0 ORDER BY 1, 2",
        "i,j / 1,10 / 2,5 / ,30",
    )
