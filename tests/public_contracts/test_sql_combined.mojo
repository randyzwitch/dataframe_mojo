"""SQL forms that need two parts of the binder at once: windows over
grouping sets, and subqueries tied to the outer row other than by `=`.

`tests/sql/check_answers.py` compares many more queries with DuckDB.
"""
# contract-group: sql
from std.collections import Dict
from std.testing import assert_equal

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


def test_windows_over_grouping_sets() raises:
    """A window is computed over the rows of every grouping set, and may
    partition or order by GROUPING."""
    _gives(
        "SELECT g, sum(j) s, rank() OVER (PARTITION BY grouping(g) ORDER BY"
        " sum(j) DESC) r FROM t GROUP BY ROLLUP (g) ORDER BY grouping(g), r, g",
        "g,s,r / y,30,1 / ,10,2 / x,-10,3 / ,30,1",
    )
    _gives(
        "SELECT g, i, grouping(g) + grouping(i) lvl, rank() OVER (PARTITION BY"
        " grouping(g) + grouping(i), CASE WHEN grouping(i) = 0 THEN g END"
        " ORDER BY sum(j) DESC) r FROM t GROUP BY ROLLUP (g, i) ORDER BY lvl"
        " DESC, g, r, i",
        "g,i,lvl,r / ,,2,1 / x,,1,3 / y,,1,1 / ,,1,2 / x,1,0,1 / x,2,0,2 / "
        "y,,0,1 / y,4,0,2 / ,2,0,1 / ,7,0,1",
    )
    _gives(
        "SELECT g, sum(sum(j)) OVER (ORDER BY grouping(g), g) running FROM t"
        " GROUP BY GROUPING SETS ((g), ()) ORDER BY grouping(g), g",
        "g,running / x,-10 / y,20 / ,30 / ,60",
    )


def test_exists_as_a_value_compares_by_any_operator() raises:
    """EXISTS used as a value is true for the rows that have a match by the
    subquery's conditions, whatever they compare by, and false for the
    others; DISTINCT in a subquery used as a value counts equal values
    once."""
    _gives(
        "SELECT i, EXISTS (SELECT * FROM t u WHERE u.i > t.i) e, NOT EXISTS"
        " (SELECT * FROM t u WHERE u.j < t.j) n FROM t ORDER BY i, j",
        "i,e,n / 1,true,false / 2,true,true / 2,true,false / 4,true,true / "
        "7,false,false / ,false,false",
    )
    _gives(
        "SELECT i, (SELECT DISTINCT u.g FROM t u WHERE u.i <= t.i AND u.g ="
        " 'x') g FROM t ORDER BY i, j",
        "i,g / 1,x / 2,x / 2,x / 4,x / 7,x / ,",
    )


def test_tilde_matches_anywhere() raises:
    """`~` is true if the pattern matches some part of the text; SIMILAR TO
    must match all of it."""
    _gives(
        "SELECT g, (g || 'yz') ~ 'xy' a, (g || 'yz') SIMILAR TO 'xy' b,"
        " (g || 'yz') !~ '^y' c, (g || 'yz') ~* 'XY' d FROM t WHERE i = 1 OR"
        " i = 4",
        "g,a,b,c,d / x,true,false,true,true / y,false,false,false,false",
    )
