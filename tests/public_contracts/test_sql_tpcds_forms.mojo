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
