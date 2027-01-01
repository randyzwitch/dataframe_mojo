"""SQL grouping sets, set operations that keep duplicates, comparisons with
ANY and ALL, and subqueries used as values that read the row around them.

tests/sql/check_answers.py compares many more queries with DuckDB.
"""
# contract-group: sql
from std.collections import Dict
from std.testing import assert_equal, assert_true

from dataframe import (
    Column,
    DataFrame,
    DataType,
    Series,
    sql,
    to_csv_string,
)


def _frames() raises -> Dict[String, DataFrame]:
    """`t` has null keys; `u` has repeated and null keys and a null value."""
    var frames = Dict[String, DataFrame]()
    frames["t"] = DataFrame(
        [
            Series(
                "g",
                Column[String](
                    ["x", "x", "y", "y", "", ""],
                    [True, True, True, True, False, False],
                ),
            ),
            Series(
                "b",
                Column[Bool](
                    [True, False, False, True, False, False],
                    [True, True, False, True, True, True],
                ),
            ),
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
        ]
    )
    frames["u"] = DataFrame(
        [
            Series(
                "i",
                Column[Int64]([1, 2, 2, 0, 9], [True, True, True, False, True]),
            ),
            Series(
                "g",
                Column[String](
                    ["x", "x", "y", "", "z"], [True, True, True, False, True]
                ),
            ),
            Series(
                "k",
                Column[Int32](
                    [100, 200, 0, 400, 5], [True, True, False, True, True]
                ),
            ),
        ]
    )
    return frames^


def _gives(query: String, expected: String) raises:
    """The result as CSV, with rows separated by ` / `."""
    var text = to_csv_string(sql(query, _frames()).collect())
    # Only the last line end goes: a row holding one null is an empty line.
    var rows = String(text[byte = 0 : text.byte_length() - 1]).replace(
        "\n", " / "
    )
    assert_equal(rows, expected, query)


def _fails(query: String, column: Int, message: String) raises:
    var found = String("no error")
    try:
        _ = sql(query, _frames())
    except error:
        found = String(error)
    var place = "SQL error at line 1, column " + String(column) + ": "
    assert_true(place in found, query + "\n" + place + "\n" + found)
    assert_true(message in found, query + "\n" + message + "\n" + found)


def test_rollup_and_cube() raises:
    """A key a grouping set leaves out is null in that set's rows, beside the
    rows whose key is null in the data."""
    _gives(
        "SELECT g, sum(j) s, count(*) n FROM t GROUP BY ROLLUP (g) ORDER BY g,"
        " n",
        "g,s,n / x,-10,2 / y,30,2 / ,10,2 / ,30,6",
    )
    _gives(
        "SELECT g, b, count(*) n FROM t GROUP BY ROLLUP (g, b) ORDER BY g, b, "
        "n",
        "g,b,n / x,false,1 / x,true,1 / x,,2 / y,true,1 / y,,1 / y,,2 / "
        ",false,2 / ,,2 / ,,6",
    )
    _gives(
        "SELECT g, b, sum(i) s FROM t GROUP BY CUBE (g, b) ORDER BY g, b, s",
        "g,b,s / x,false,2 / x,true,1 / x,,3 / y,true,4 / y,,4 / y,, / "
        ",false,9 / ,false,11 / ,true,5 / ,,9 / ,,16 / ,,",
    )
    _gives(
        "SELECT b, g, count(*) n FROM t GROUP BY b, ROLLUP (g) ORDER BY b, g, "
        "n",
        "b,g,n / false,x,1 / false,,2 / false,,3 / true,x,1 / true,y,1 / "
        "true,,2 / ,y,1 / ,,1",
    )
    _gives(
        "SELECT g, count(*) n FROM t GROUP BY g, ROLLUP (g) ORDER BY g",
        "g,n / x,2 / x,2 / y,2 / y,2 / ,2 / ,2",
    )
    _gives(
        "SELECT g, sum(i) s FROM t WHERE i > 99 GROUP BY ROLLUP (g)",
        "g,s / ,",
    )
    _gives(
        "SELECT count(*) n, sum(j) s FROM t GROUP BY ()",
        "n,s / 6,30",
    )
    _gives(
        "SELECT i + 1 AS k, count(*) n FROM t GROUP BY ROLLUP (i + 1) ORDER BY"
        " k, n",
        "k,n / 2,1 / 3,2 / 5,1 / 8,1 / ,1 / ,6",
    )
    _gives(
        "SELECT upper(g) ug, count(DISTINCT i) n FROM t GROUP BY CUBE (g) "
        "ORDER BY ug, n",
        "ug,n / X,2 / Y,1 / ,2 / ,4",
    )


def test_grouping_sets() raises:
    """Each set groups once; a set written twice gives its rows twice."""
    _gives(
        "SELECT g, b, i, count(*) n FROM t GROUP BY GROUPING SETS ((g, b), "
        "(i), ()) ORDER BY g, b, i, n",
        "g,b,i,n / x,false,,1 / x,true,,1 / y,true,,1 / y,,,1 / ,false,,2 / "
        ",,1,1 / ,,2,2 / ,,4,1 / ,,7,1 / ,,,1 / ,,,6",
    )
    _gives(
        "SELECT g, i, count(*) n FROM t GROUP BY GROUPING SETS ((g), (g), (i))"
        " ORDER BY g, i, n",
        "g,i,n / x,,2 / x,,2 / y,,2 / y,,2 / ,1,1 / ,2,2 / ,4,1 / ,7,1 / ,,1 /"
        " ,,2 / ,,2",
    )
    _gives(
        "SELECT g, b, count(*) n FROM t GROUP BY GROUPING SETS (ROLLUP (g), "
        "(b)) ORDER BY g, b, n",
        "g,b,n / x,,2 / y,,2 / ,false,3 / ,true,2 / ,,1 / ,,2 / ,,6",
    )


def test_grouping_function() raises:
    """GROUPING tells a set's null from the data's, in SELECT, HAVING and
    ORDER BY."""
    _gives(
        "SELECT g, grouping(g) gg, sum(j) s FROM t GROUP BY ROLLUP (g) ORDER "
        "BY gg, g",
        "g,gg,s / x,0,-10 / y,0,30 / ,0,10 / ,1,30",
    )
    _gives(
        "SELECT g, b, grouping(g, b) gid, count(*) n FROM t GROUP BY CUBE (g, "
        "b) ORDER BY gid, g, b",
        "g,b,gid,n / x,false,0,1 / x,true,0,1 / y,true,0,1 / y,,0,1 / "
        ",false,0,2 / x,,1,2 / y,,1,2 / ,,1,2 / ,false,2,3 / ,true,2,2 / ,,2,1"
        " / ,,3,6",
    )
    _gives(
        "SELECT g, b, count(*) n FROM t GROUP BY ROLLUP (g, b) HAVING "
        "grouping(b) = 1 ORDER BY grouping(g), g",
        "g,b,n / x,,2 / y,,2 / ,,2 / ,,6",
    )
    _gives(
        "SELECT CASE WHEN grouping(g) = 1 THEN 'all' ELSE g END label, sum(j) "
        "s FROM t GROUP BY ROLLUP (g) ORDER BY grouping(g), g",
        "label,s / x,-10 / y,30 / ,10 / all,30",
    )
    _gives(
        "SELECT g, grouping(g) + grouping(b) lvl, count(*) n FROM t GROUP BY "
        "ROLLUP (g, b) HAVING count(*) > 1 ORDER BY lvl, g",
        "g,lvl,n / ,0,2 / x,1,2 / y,1,2 / ,1,2 / ,2,6",
    )
    _gives(
        "SELECT g, grouping(g) gg FROM t GROUP BY g ORDER BY g",
        "g,gg / x,0 / y,0 / ,0",
    )
    _gives(
        "SELECT g, b, grouping_id(g, b) gid FROM t GROUP BY ROLLUP (g, b) "
        "ORDER BY gid, g, b",
        "g,b,gid / x,false,0 / x,true,0 / y,true,0 / y,,0 / ,false,0 / x,,1 / "
        "y,,1 / ,,1 / ,,3",
    )


def test_intersect_all_and_except_all() raises:
    """A row the left side holds m times and the right side n times stays
    min(m, n) times, or m - n times."""
    _gives(
        "SELECT g FROM t INTERSECT ALL SELECT g FROM u ORDER BY g",
        "g / x / x / y / ",
    )
    _gives(
        "SELECT g FROM t EXCEPT ALL SELECT g FROM u ORDER BY g",
        "g / y / ",
    )
    _gives(
        "SELECT i FROM u EXCEPT ALL SELECT i FROM t ORDER BY i",
        "i / 9",
    )
    _gives(
        "SELECT i, g FROM t INTERSECT ALL SELECT i, g FROM u ORDER BY i, g",
        "i,g / 1,x / 2,x",
    )
    _gives(
        "SELECT j FROM t EXCEPT ALL SELECT 5 ORDER BY j",
        "j / -20 / 5 / 10 / 30 / ",
    )
    _gives(
        "SELECT g FROM t EXCEPT ALL SELECT g FROM t",
        "g",
    )


def test_any_and_all() raises:
    """Over no rows ANY is false and ALL true; a null on either side leaves
    what no row settles unknown."""
    _gives(
        "SELECT i FROM t WHERE i < ANY (SELECT k FROM u) ORDER BY i",
        "i / 1 / 2 / 2 / 4 / 7",
    )
    _gives(
        "SELECT i FROM t WHERE i >= ALL (SELECT i FROM u WHERE i < 3) ORDER BY"
        " i",
        "i / 2 / 2 / 4 / 7",
    )
    _gives(
        "SELECT i, i > ALL (SELECT i FROM u) a, i > ANY (SELECT i FROM u) b "
        "FROM t ORDER BY i, a",
        "i,a,b / 1,false, / 2,false,true / 2,false,true / 4,false,true / "
        "7,false,true / ,,",
    )
    _gives(
        "SELECT i, i < ALL (SELECT k FROM u WHERE k > 999) a, i < ANY (SELECT "
        "k FROM u WHERE k > 999) b FROM t ORDER BY i",
        "i,a,b / 1,true,false / 2,true,false / 2,true,false / 4,true,false / "
        "7,true,false / ,true,false",
    )
    _gives(
        "SELECT i, i = ALL (SELECT i FROM u WHERE i = 2) a, i <> ANY (SELECT i"
        " FROM u WHERE i = 2) b FROM t ORDER BY i",
        "i,a,b / 1,false,true / 2,true,false / 2,true,false / 4,false,true / "
        "7,false,true / ,,",
    )
    _gives(
        "SELECT g FROM t WHERE g <= ALL (SELECT g FROM u WHERE g IS NOT NULL)",
        "g / x / x",
    )
    _gives(
        "SELECT i, j FROM t a WHERE j > ALL (SELECT i FROM u WHERE u.g = a.g) "
        "ORDER BY i, j",
        "i,j / 1,10 / 2,5 / 7,5 / ,30",
    )
    _gives(
        "SELECT i, j >= ANY (SELECT k FROM u WHERE u.i = a.i) x FROM t a ORDER"
        " BY i, j",
        "i,x / 1,false / 2, / 2, / 4,false / 7,false / ,false",
    )


def test_value_subqueries_that_read_the_row() raises:
    """A subquery used as a value may compare the row by more than equality,
    group, filter its groups and take its first row."""
    _gives(
        "SELECT i, (SELECT sum(k) FROM u WHERE u.i < a.i) s FROM t a ORDER BY "
        "i, j",
        "i,s / 1, / 2,100 / 2,100 / 4,300 / 7,300 / ,",
    )
    _gives(
        "SELECT i, (SELECT count(*) FROM u WHERE u.i > a.i) n FROM t a ORDER "
        "BY i, j",
        "i,n / 1,3 / 2,1 / 2,1 / 4,1 / 7,1 / ,0",
    )
    _gives(
        "SELECT i, j FROM t a WHERE j > (SELECT avg(k) FROM u WHERE u.i >= "
        "a.i) ORDER BY i",
        "i,j",
    )
    _gives(
        "SELECT i, (SELECT max(u.k) + a.j FROM u WHERE u.i = a.i) m FROM t a "
        "ORDER BY i, j",
        "i,m / 1,110 / 2,180 / 2,205 / 4, / 7, / ,",
    )
    _gives(
        "SELECT i, (SELECT a.j * u.k FROM u WHERE u.i = a.i AND u.g = 'x') m "
        "FROM t a ORDER BY i, j",
        "i,m / 1,1000 / 2,-4000 / 2,1000 / 4, / 7, / ,",
    )
    _gives(
        "SELECT i, (SELECT k FROM u WHERE u.g = a.g ORDER BY k DESC LIMIT 1) k"
        " FROM t a ORDER BY i, j",
        "i,k / 1,200 / 2,200 / 2, / 4, / 7, / ,",
    )
    _gives(
        "SELECT i, (SELECT sum(k) FROM u WHERE u.i = a.i GROUP BY u.i) s FROM "
        "t a ORDER BY i, j",
        "i,s / 1,100 / 2,200 / 2,200 / 4, / 7, / ,",
    )
    _gives(
        "SELECT i, (SELECT count(*) FROM u WHERE u.g = a.g HAVING count(*) > "
        "1) n FROM t a ORDER BY i, j",
        "i,n / 1,2 / 2,2 / 2, / 4, / 7, / ,",
    )
    _gives(
        "SELECT i, (SELECT count(*) FROM u WHERE u.g = a.g HAVING count(*) >= "
        "0) n FROM t a ORDER BY i, j",
        "i,n / 1,2 / 2,2 / 2,0 / 4,1 / 7,0 / ,1",
    )
    _gives(
        "SELECT i, (SELECT g FROM u WHERE u.i = a.i GROUP BY g ORDER BY "
        "count(*) DESC, g LIMIT 1) g FROM t a ORDER BY i, j",
        "i,g / 1,x / 2,x / 2,x / 4, / 7, / ,",
    )


def test_more_subqueries_that_read_the_row() raises:
    """IN as a value, EXISTS whatever the subquery's form, subqueries of one
    aggregate or without FROM, SELECT and HAVING reading the row beside
    aggregates, and subqueries after GROUP BY."""
    # IN is null where the subquery has a null or the value is null.
    _gives(
        "SELECT i, i IN (SELECT u.i FROM u WHERE u.g = a.g) x, i NOT IN"
        " (SELECT u.i FROM u WHERE u.g = a.g) y FROM t a ORDER BY i, j",
        "i,x,y / 1,true,false / 2,true,false / 2,false,true / 4,false,true"
        " / 7,false,true / ,,",
    )
    _gives(
        "SELECT i, j FROM t a WHERE i IN (SELECT u.i FROM u WHERE u.g = a.g)"
        " OR j > 20 ORDER BY i, j",
        "i,j / 1,10 / 2,-20 / ,30",
    )
    _gives(
        "SELECT i, j IN (SELECT k FROM u WHERE u.i > a.i) x FROM t a ORDER BY"
        " i, j",
        "i,x / 1, / 2,false / 2,true / 4, / 7,true / ,false",
    )
    # EXISTS asks only whether there is a row: LIMIT and ORDER BY change
    # nothing, an aggregate without GROUP BY always makes one, and HAVING
    # decides whether a group or that one row is kept.
    _gives(
        "SELECT i FROM t a WHERE EXISTS (SELECT 1 FROM u WHERE u.i = a.i"
        " ORDER BY k LIMIT 1) ORDER BY i, j",
        "i / 1 / 2 / 2",
    )
    _gives(
        "SELECT i, EXISTS (SELECT 1 FROM u WHERE u.g = a.g GROUP BY u.g"
        " HAVING count(*) > 1) x, EXISTS (SELECT max(k) FROM u WHERE u.i ="
        " a.i) y FROM t a ORDER BY i, j",
        "i,x,y / 1,true,true / 2,true,true / 2,false,true / 4,false,true /"
        " 7,false,true / ,false,true",
    )
    _gives(
        "SELECT i FROM t a WHERE EXISTS (SELECT count(*) FROM u WHERE u.g ="
        " a.g HAVING count(*) > 1) ORDER BY i, j",
        "i / 1 / 2",
    )
    # One aggregate is one row, so ALL is the comparison with it.
    _gives(
        "SELECT i, j FROM t a WHERE j > ALL (SELECT max(k) FROM u WHERE u.i ="
        " a.i) ORDER BY i, j",
        "i,j",
    )
    _gives(
        "SELECT i, (SELECT a.i + 1) x, (SELECT a.j WHERE a.i > 1) y, EXISTS"
        " (SELECT 1 WHERE a.j > 5) z FROM t a ORDER BY i, j",
        "i,x,y,z / 1,2,,true / 2,3,-20,false / 2,3,5,false / 4,5,,false /"
        " 7,8,5,false / ,,,true",
    )
    # A count over no rows is 0, plus the row's j.
    _gives(
        "SELECT i, (SELECT count(*) + a.j FROM u WHERE u.i = a.i) x, (SELECT"
        " max(k) FROM u WHERE u.g = a.g HAVING count(*) > a.i) y FROM t a"
        " ORDER BY i, j",
        "i,x,y / 1,11,200 / 2,-18, / 2,7, / 4,, / 7,5, / ,30,",
    )
    _gives(
        "SELECT g, count(*) c, (SELECT sum(k) FROM u WHERE u.g = a.g) s FROM"
        " t a GROUP BY g ORDER BY g",
        "g,c,s / x,2,300 / y,2, / ,2,",
    )
    _gives(
        "SELECT g FROM t a GROUP BY g HAVING count(*) >= (SELECT count(*)"
        " FROM u WHERE u.g = a.g) ORDER BY g",
        "g / x / y / ",
    )
    _gives(
        "SELECT g, max(i) m FROM t a GROUP BY g HAVING max(i) IN (SELECT u.i"
        " FROM u WHERE u.g = a.g) OR NOT EXISTS (SELECT 1 FROM u WHERE u.g ="
        " a.g) ORDER BY g",
        "g,m / x,2 / ,7",
    )


def test_subqueries_that_read_two_levels_out() raises:
    """A subquery inside a subquery may read the outermost query: its rows
    are paired with the middle query's rows, and the inner subquery reads
    each pair."""
    _gives(
        "SELECT i FROM t a WHERE EXISTS (SELECT 1 FROM u WHERE u.g = a.g AND"
        " EXISTS (SELECT 1 FROM u v WHERE v.i = u.i AND v.k < a.j * 20)) ORDER"
        " BY i",
        "i / 1 / ",
    )
    # A count over no pairs is 0.
    _gives(
        "SELECT i, (SELECT count(*) FROM u WHERE EXISTS (SELECT 1 FROM u v"
        " WHERE v.i = a.i AND v.g = u.g)) c FROM t a ORDER BY i, j",
        "i,c / 1,2 / 2,3 / 2,3 / 4,0 / 7,0 / ,0",
    )
    _gives(
        "SELECT i FROM t a WHERE i NOT IN (SELECT u.i FROM u WHERE EXISTS"
        " (SELECT 1 FROM u v WHERE v.g = u.g AND v.k > a.j)) ORDER BY i",
        "i / 4 / 7",
    )
    _gives(
        "SELECT i, (SELECT max(k) FROM u WHERE u.g = a.g AND k > (SELECT"
        " min(v.k) FROM u v WHERE v.i < a.i)) m FROM t a ORDER BY i, j",
        "i,m / 1, / 2,200 / 2, / 4, / 7, / ,",
    )


def test_first_rows_of_each_outer_row() raises:
    """LIMIT, OFFSET, windows, QUALIFY and DISTINCT ON apply to the rows of
    each outer row apart, and so do GROUP BY and HAVING under IN."""
    _gives(
        "SELECT i, (SELECT k FROM u WHERE u.i = a.i ORDER BY k DESC NULLS"
        " FIRST LIMIT 1 OFFSET 1) x FROM t a ORDER BY i, j",
        "i,x / 1, / 2,200 / 2,200 / 4, / 7, / ,",
    )
    _gives(
        "SELECT i, i IN (SELECT u.i FROM u WHERE u.g = a.g ORDER BY u.k DESC"
        " LIMIT 1) x FROM t a ORDER BY i, j",
        "i,x / 1,false / 2,true / 2,false / 4,false / 7,false / ,",
    )
    _gives(
        "SELECT i, (SELECT k FROM u WHERE u.g = a.g QUALIFY row_number() OVER"
        " (ORDER BY k DESC) = 2) x, (SELECT DISTINCT ON (u.g) k FROM u WHERE"
        " u.g = a.g ORDER BY u.g, k) y FROM t a ORDER BY i, j",
        "i,x,y / 1,100,100 / 2,100,100 / 2,, / 4,, / 7,, / ,,",
    )
    _gives(
        "SELECT i, j FROM t a WHERE i IN (SELECT count(*) FROM u WHERE u.g ="
        " a.g GROUP BY u.i) ORDER BY i, j",
        "i,j / 1,10",
    )
    # HAVING keeps the one row or none; none is not a null to compare.
    _gives(
        "SELECT i, i IN (SELECT max(k) / 100 FROM u WHERE u.g = a.g HAVING"
        " count(*) > 1) x FROM t a ORDER BY i, j",
        "i,x / 1,false / 2,true / 2,false / 4,false / 7,false / ,false",
    )


def test_aggregates_of_constants() raises:
    """A constant has a value at every row of the aggregate's input: the
    rows of the table, of a group, or those a FILTER keeps."""
    _gives(
        "SELECT sum(1) s, count(1 + 1) c, avg(1) a, max(2 + 3) m, min('k') k"
        " FROM t",
        "s,c,a,m,k / 6,6,1.0,5,k",
    )
    _gives(
        "SELECT g, sum(2) s, max(2 + 3) m, count(1 + 1) c, avg(3) a FROM t"
        " GROUP BY g ORDER BY g",
        "g,s,m,c,a / x,4,5,2,3.0 / y,4,5,2,3.0 / ,4,5,2,3.0",
    )
    # i > 1 keeps four rows, one of them in x.
    _gives(
        "SELECT sum(1) FILTER (WHERE i > 1) s, count(1 + 1) FILTER (WHERE i >"
        " 1) c, max(5) FILTER (WHERE i > 100) m FROM t",
        "s,c,m / 4,4,",
    )
    _gives(
        "SELECT g, sum(1) FILTER (WHERE i > 1) s FROM t GROUP BY g ORDER BY g",
        "g,s / x,1 / y,1 / ,2",
    )
    # Equal values count once.
    _gives(
        "SELECT count(DISTINCT 1 + 1) c, min(DISTINCT 4) lo, max(DISTINCT 4)"
        " hi FROM t",
        "c,lo,hi / 1,4,4",
    )
    # No rows: nothing to add up, and nothing to count. No groups either.
    _gives(
        "SELECT sum(1) s, count(1 + 1) c, avg(1) a, max(2) m, count(DISTINCT"
        " 1 + 1) d FROM t WHERE i > 100",
        "s,c,a,m,d / ,0,,,0",
    )
    _gives("SELECT g, sum(1) s FROM t WHERE i > 100 GROUP BY g", "g,s")
    # A null constant is null at every row, which aggregates skip.
    _gives(
        "SELECT sum(CAST(NULL AS INTEGER)) s, count(CAST(NULL AS INTEGER)) c,"
        " max(CAST(NULL AS VARCHAR)) m FROM t",
        "s,c,m / ,0,",
    )
    # Over a window, the rows of the partition.
    _gives(
        "SELECT g, sum(1) OVER (PARTITION BY g) w, count(1 + 1) OVER () c"
        " FROM t ORDER BY g LIMIT 3",
        "g,w,c / x,2,6 / x,2,6 / y,2,6",
    )
    _gives(
        "SELECT g FROM t GROUP BY g HAVING sum(1) > 1 ORDER BY g",
        "g / x / y / ",
    )
    # The types are those of the same aggregate of a column: integers add
    # up as Int64, and an overflow is an error.
    var schema = sql(
        "SELECT sum(1) s, count(1 + 1) c, avg(1) a FROM t", _frames()
    ).schema()
    assert_true(schema["s"] == DataType.INT64)
    assert_true(schema["c"] == DataType.INT64)
    assert_true(schema["a"] == DataType.FLOAT64)
    var found = String("no error")
    try:
        _ = sql("SELECT sum(9223372036854775807) FROM t", _frames()).collect()
    except error:
        found = String(error)
    assert_true("overflow" in found, found)


def test_product_of_no_values_is_null() raises:
    """PRODUCT over no rows, or over only nulls, is null like the other
    aggregates, in a whole table, a group and a partition."""
    _gives("SELECT product(i) p FROM t WHERE i > 100", "p / ")
    _gives(
        "SELECT g, product(k) p FROM u GROUP BY g ORDER BY g",
        "g,p / x,20000 / y, / z,5 / ,400",
    )
    _gives(
        "SELECT g, product(k) OVER (PARTITION BY g) p FROM u ORDER BY g, p",
        "g,p / x,20000 / x,20000 / y, / z,5 / ,400",
    )
    _gives(
        "SELECT product(k) FILTER (WHERE k > 1000) p, product(i) q FROM u",
        "p,q / ,36",
    )


def test_errors_name_the_form() raises:
    _fails("SELECT grouping(g) FROM t", 8, "GROUPING needs a GROUP BY")
    _fails(
        "SELECT g, grouping(i) FROM t GROUP BY ROLLUP (g)",
        20,
        "GROUPING takes expressions that GROUP BY groups by",
    )
    _fails("SELECT i FROM t GROUP BY ROLLUP (g)", 8, "must be in GROUP BY")
    _fails(
        "SELECT i FROM t a WHERE j < (SELECT sum(k) FROM u WHERE u.i > a.i"
        " GROUP BY u.g)",
        29,
        "and has GROUP BY, HAVING or LIMIT is not supported yet",
    )
    _fails(
        "SELECT (SELECT k FROM u WHERE u.i > a.i ORDER BY k LIMIT 1 OFFSET"
        " 1) FROM t a",
        8,
        "and has GROUP BY, HAVING or LIMIT is not supported yet",
    )
    _fails(
        "SELECT (SELECT k FROM u WHERE u.i = a.i QUALIFY row_number() OVER"
        " (ORDER BY k * a.j) = 1) FROM t a",
        8,
        "with window functions is not supported yet",
    )
    _fails(
        "SELECT i FROM t a WHERE i > ALL (SELECT max(k) FROM u WHERE u.i ="
        " a.i GROUP BY ROLLUP (u.g))",
        25,
        "with GROUP BY ALL or grouping sets is not supported yet",
    )
    # After GROUP BY a subquery may read only grouping keys of the rows.
    _fails(
        "SELECT g, (SELECT count(*) FROM u WHERE u.i = a.i) FROM t a GROUP BY"
        " g",
        11,
        "the column 'i' must be in GROUP BY or inside an aggregate",
    )
    # An outer query's table read where no plan reaches it names the form,
    # not a missing table.
    _fails(
        "SELECT i FROM t a WHERE EXISTS (SELECT 1 FROM (SELECT * FROM u WHERE"
        " u.i = a.i) x)",
        76,
        "reading 'a', a table of an outer query, from a subquery in FROM",
    )
    _fails(
        "SELECT i FROM t a WHERE EXISTS (SELECT u.i FROM u WHERE u.i = a.i"
        " UNION SELECT 1 FROM u WHERE u.k = a.j)",
        63,
        "a set operation, a join's ON or ORDER BY inside a subquery, is not"
        " supported yet",
    )
    _fails(
        "SELECT i FROM t a WHERE EXISTS (SELECT 1 FROM u WHERE EXISTS (SELECT"
        " 1 FROM u v LEFT JOIN u w ON w.k = v.k AND w.i = a.i))",
        118,
        "reading 'a', a table of an outer query",
    )
    _fails(
        "SELECT (SELECT sum(k) FROM u WHERE EXISTS (SELECT 1 FROM u v WHERE"
        " v.i = a.i) GROUP BY u.g) FROM t a",
        8,
        "or reads it from a subquery inside, and has GROUP BY, HAVING or"
        " LIMIT is not supported yet",
    )
    _fails(
        "SELECT g, (SELECT count(*) FROM u WHERE u.g = a.g AND u.i < max(a.i))"
        " FROM t a GROUP BY g",
        61,
        "a subquery with an aggregate that reads the outer query is not"
        " supported yet",
    )
