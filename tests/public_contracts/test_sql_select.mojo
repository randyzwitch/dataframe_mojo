"""SQL queries over frames: clauses, SQL's value rules, and error places.

tests/sql/check_answers.py compares many more queries with DuckDB.
"""
# contract-group: sql
from std.collections import Dict
from std.testing import assert_equal, assert_true

from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    col,
    sql,
    to_csv_string,
)


def _table() raises -> DataFrame:
    """Columns of every common type, with nulls."""
    var frame = DataFrame(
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
                "f",
                Column[Float64](
                    [1.5, 2.5, -2.5, 0, 0.5, 3.5],
                    [True, True, True, False, True, True],
                ),
            ),
            Series(
                "s",
                Column[String](
                    ["abc", "Abd", "", "", "a%c_d", "Ünï wörld"],
                    [True, True, False, True, True, True],
                ),
            ),
            Series(
                "day",
                Column[String](
                    [
                        "2024-01-31",
                        "2024-02-29",
                        "",
                        "2013-07-01",
                        "2013-07-14",
                        "1969-12-31",
                    ],
                    [True, True, False, True, True, True],
                ),
            ),
            Series(
                "b",
                Column[Bool](
                    [True, False, False, True, False, False],
                    [True, True, False, True, True, False],
                ),
            ),
            Series(
                "g",
                Column[String](
                    ["x", "x", "y", "y", "", ""],
                    [True, True, True, True, False, False],
                ),
            ),
            Series("Mixed Name", Column[Int8]([-3, 100, 7, 50, 2, 1])),
        ]
    )
    return frame.with_columns(
        [
            col("day").cast("date"),
            col("f").cast("decimal[10,2]").alias("d"),
        ]
    )


def _frames() raises -> Dict[String, DataFrame]:
    var frames = Dict[String, DataFrame]()
    frames["t"] = _table()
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


def test_select_list_and_labels() raises:
    _gives(
        'SELECT i, j AS "J", t.f x, i + 1, COUNT_, i FROM (SELECT *, 9 AS'
        " count_ FROM t) t WHERE i = 4",
        "i,J,x,i + 1,count_,i_1 / 4,,,5,9,4",
    )
    _gives(
        'SELECT "mixed name" * 2 m FROM t WHERE "Mixed Name" < 2' " ORDER BY m",
        "m / -6 / 2",
    )
    _gives("SELECT 1 + 1 AS two, 'a' || 'b' AS ab", "two,ab / 2,ab")
    _gives("SELECT 1 AS one FROM t WHERE i = 2", "one / 1 / 1")
    _gives("SELECT 1 AS one FROM t WHERE i = 99", "one")


def test_ordering_puts_nulls_last() raises:
    _gives("SELECT i FROM t ORDER BY i LIMIT 2", "i / 1 / 2")
    _gives(
        "SELECT i, j FROM t ORDER BY i DESC, 2 DESC LIMIT 4 OFFSET 2",
        "i,j / 2,5 / 2,-20 / 1,10 / ,30",
    )
    _gives("SELECT j FROM t ORDER BY i NULLS FIRST LIMIT 1", "j / 30")
    # An alias is found before a column, and any expression may order rows.
    _gives("SELECT -i AS i FROM t ORDER BY i LIMIT 1", "i / -7")
    _gives("SELECT i FROM t ORDER BY abs(j), i LIMIT 2", "i / 2 / 7")
    _gives("SELECT i FROM t ORDER BY i LIMIT 0", "i")


def test_grouping() raises:
    _gives(
        "SELECT g, count(*) AS n, count(i), sum(i), avg(f), min(s), max(day)"
        " FROM t GROUP BY g ORDER BY g",
        "g,n,count(i),sum(i),avg(f),min(s),max(day)"
        " / x,2,2,3,2.0,Abd,2024-02-29"
        ' / y,2,1,4,-2.5,"",2013-07-01'
        " / ,2,2,9,2.0,a%c_d,2013-07-14",
    )
    # By position, by alias, and by an expression SELECT repeats.
    _gives(
        "SELECT upper(g) AS u, count(*) c FROM t GROUP BY 1 ORDER BY c, u",
        "u,c / X,2 / Y,2 / ,2",
    )
    _gives(
        "SELECT g || '!' AS h, count(*) FROM t GROUP BY h ORDER BY H DESC",
        "h,count(*) / y!,2 / x!,2 / ,2",
    )
    _gives(
        "SELECT i+1, I + 1 + count(*) AS n FROM t GROUP BY i + 1 ORDER BY 1",
        "i+1,n / 2,3 / 3,5 / 5,6 / 8,9 / ,",
    )
    # A key computed from other keys, and a constant one.
    _gives(
        "SELECT i, i - 1 AS p, count(*) c FROM t GROUP BY i, i - 1, 1 + 1"
        " ORDER BY i LIMIT 2",
        "i,p,c / 1,0,1 / 2,1,2",
    )
    _gives("SELECT 'k' AS k, count(*) c FROM t GROUP BY 'k'", "k,c / k,6")
    _gives("SELECT count(*) c FROM t WHERE i > 99 GROUP BY 1 + 1", "c")
    _gives(
        "SELECT g, sum(i) AS n FROM t GROUP BY ALL HAVING n > 3 ORDER BY n",
        "g,n / y,4 / ,9",
    )
    _gives(
        "SELECT g FROM t GROUP BY g HAVING max(j) > 5 ORDER BY sum(j) DESC",
        "g / y / x",
    )


def test_aggregates_follow_sql() raises:
    """Over no values, COUNT is 0 and every other aggregate is null."""
    _gives(
        "SELECT count(*) a, count(i) b, sum(i) c, min(i) d, avg(i) e FROM t"
        " WHERE i > 99",
        "a,b,c,d,e / 0,0,,,",
    )
    _gives("SELECT sum(i) FROM t HAVING count(*) > 99", "sum(i)")
    _gives(
        "SELECT count(DISTINCT i) a, count(DISTINCT g) b, count(1) c,"
        " count(*) FILTER (WHERE b) d, sum(i) FILTER (WHERE NOT b) e,"
        " sum(i > 1) f FROM t",
        "a,b,c,d,e,f / 4,2,6,2,4,4",
    )
    _gives(
        "SELECT bool_and(b) a, bool_or(b) b, arg_max(s, f) c, arg_min(i, j) d"
        ", median(f) e, max(i) - min(i) g FROM t",
        "a,b,c,d,e,g / false,true,Ünï wörld,2,1.5,6",
    )


def test_distinct() raises:
    _gives("SELECT DISTINCT g FROM t ORDER BY g DESC", "g / y / x / ")
    _gives(
        "SELECT DISTINCT i > 2 AS big FROM t ORDER BY big LIMIT 2",
        "big / false / true",
    )


def test_null_rules() raises:
    _gives(
        "SELECT i IN (1, NULL) a, i NOT IN (1, 4) b, i = NULL c,"
        " i IS DISTINCT FROM 2 d FROM t WHERE j >= 10 OR i = 4 ORDER BY i",
        "a,b,c,d / true,false,,true / ,false,,true / ,,,true",
    )
    _gives("SELECT i FROM t WHERE i NOT IN (1, NULL)", "i")
    _gives(
        "SELECT b IS TRUE a, b IS NOT TRUE c, b IS FALSE d, NOT b e FROM t"
        " ORDER BY i LIMIT 3 OFFSET 3",
        "a,c,d,e / true,false,false,false / false,true,false, /"
        " false,true,false,",
    )
    _gives(
        "SELECT coalesce(i, 0) a, coalesce(NULL, g, 'q') c, nullif(i, 2) d"
        " FROM t WHERE i IS NULL OR i = 2 ORDER BY j",
        "a,c,d / 2,x, / 2,q, / 0,y,",
    )
    _gives(
        "SELECT CASE WHEN i > 2 THEN 'big' WHEN i IS NULL THEN NULL ELSE"
        " 'small' END a, CASE i WHEN 2 THEN 10 WHEN 4 THEN 4.5 END b FROM t"
        " ORDER BY i, j",
        "a,b / small, / small,10.0 / small,10.0 / big,4.5 / big, / ,",
    )


def test_literals_take_the_type_they_meet() raises:
    _gives(
        "SELECT i FROM t WHERE day >= '2013-07-01' AND day < DATE"
        " '2024-02-01' ORDER BY day",
        "i / 4 / 2 / 1",
    )
    _gives("SELECT i FROM t WHERE day IN ('2024-01-31', '2030-01-01')", "i / 1")
    _gives(
        "SELECT i FROM t WHERE day = TIMESTAMP '2024-01-31 00:00:00'", ("i / 1")
    )
    # 0.06 - 0.11 is exactly -0.05 in decimals.
    _gives(
        "SELECT count(*) c FROM t WHERE d BETWEEN 0.5 - 3.00 AND 1.5",
        "c / 3",
    )
    _gives("SELECT d * 1.5 x, f * 1.5 y FROM t WHERE i = 1", "x,y / 2.250,2.25")


def test_casts_round() raises:
    """Floats round ties to even and decimals away from zero."""
    _gives(
        "SELECT CAST(f AS INTEGER) a, d::INT b, TRY_CAST(s AS INT) c FROM t"
        " ORDER BY f",
        "a,b,c / -2,-3, / 0,1, / 2,2, / 2,3, / 4,4, / ,,",
    )
    _gives("SELECT '12'::INT + 1 a, NULL::DATE b", "a,b / 13,")


def test_patterns_and_text() raises:
    _gives(
        "SELECT s LIKE 'a%' a, s NOT LIKE '%b%' b, s LIKE '%c' c, s ILIKE"
        " 'ab_' d, s LIKE 'a!%%' ESCAPE '!' e, s LIKE '_nï%' f FROM t"
        " WHERE s <> '' ORDER BY i, j",
        "a,b,c,d,e,f / true,false,true,true,false,false"
        " / false,false,false,true,false,false"
        " / true,true,false,false,true,false"
        " / false,true,false,false,false,true",
    )
    _gives(
        "SELECT length(s) a, upper(s) b, substring(s, 2, 2) c, right(s, 2) d,"
        " regexp_replace(s, '^(.)(.)', '\\2\\1$') e, replace(s, 'b', 'B') f"
        " FROM t WHERE i = 1",
        "a,b,c,d,e,f / 3,ABC,bc,bc,ba$c,aBc",
    )


def test_dates() raises:
    _gives(
        "SELECT year(day) a, EXTRACT(month FROM day) b, dayofweek(day) c,"
        " isodow(day) d, date_trunc('month', day) e FROM t WHERE i = 7",
        "a,b,c,d,e / 1969,12,3,3,1969-12-01",
    )


def test_subqueries_and_with() raises:
    _gives(
        "WITH a AS (SELECT i, j FROM t WHERE i IS NOT NULL), b (x) AS"
        " (SELECT i + j FROM a) SELECT sum(x) total, count(*) n FROM b",
        "total,n / 12,5",
    )
    _gives(
        "SELECT q.g FROM (SELECT g, sum(i) AS n FROM t GROUP BY g) q"
        " WHERE q.n > 3 ORDER BY n",
        "g / y / ",
    )


def test_lazy_frames_and_overflow() raises:
    """The result is a plan over the given plans, and integers overflow
    rather than change type."""
    var frames = Dict[String, LazyFrame]()
    frames["T"] = _table().lazy().filter(col("i") > 1)
    var plan = sql("SELECT sum(j) AS n FROM t", frames)
    assert_equal(to_csv_string(plan.collect()), "n\n-10\n")
    assert_true(
        sql("SELECT sum(i) s FROM t", frames).schema()["s"] == DataType.INT64
    )
    # Int32 values whose sum needs Int64.
    _gives("SELECT sum(i + 1000000000) s FROM t", "s / 5000000016")
    var raised = False
    try:
        _ = sql('SELECT "Mixed Name" * 100 FROM t', _frames()).collect()
    except error:
        raised = "overflow" in String(error)
    assert_true(raised)


def test_joins() raises:
    """Conditions match rows in ON and filter them in WHERE; tables may be
    listed in any order."""
    _gives(
        "SELECT a.i, b.j FROM t a JOIN t b ON a.i = b.i AND a.j < b.j",
        "i,j / 2,5",
    )
    _gives(
        "SELECT a.i, b.i AS other, b.j FROM t a LEFT JOIN t b"
        " ON a.i = b.i AND b.j > 5 ORDER BY a.j, a.i",
        "i,other,j / 2,, / 2,, / 7,, / 1,1,10 / ,, / 4,,",
    )
    _gives(
        "SELECT i, count(*) n FROM t FULL JOIN (SELECT 7 AS i) u"
        " USING (i) GROUP BY i HAVING i > 4",
        "i,n / 7,1",
    )
    _gives(
        "SELECT a.i, c.s FROM t a, (SELECT 1 AS one) o, t c"
        " WHERE a.i = c.i AND a.i = o.one",
        "i,s / 1,abc",
    )
    _gives(
        "SELECT i FROM t ANTI JOIN t b ON t.i = b.i - 1 ORDER BY i",
        "i / 2 / 2 / 4 / 7 / ",
    )


def test_subqueries_in_expressions() raises:
    """EXISTS, IN and subqueries used as values, alone or comparing each row
    with their own."""
    _gives(
        "SELECT i FROM t WHERE i IN (SELECT i FROM t WHERE j > 5) ORDER BY i",
        "i / 1",
    )
    # A null among the values leaves no value surely absent.
    _gives("SELECT i FROM t WHERE i NOT IN (SELECT i FROM t WHERE j > 5)", "i")
    _gives(
        "SELECT i FROM t WHERE i NOT IN (SELECT i FROM t WHERE j = 5)"
        " ORDER BY i",
        "i / 1 / 4",
    )
    _gives(
        "SELECT i, j FROM t a WHERE EXISTS"
        " (SELECT * FROM t b WHERE b.i = a.i AND b.j > a.j)",
        "i,j / 2,-20",
    )
    _gives(
        "SELECT i, (SELECT count(*) FROM t b WHERE b.i = a.i) n,"
        " (SELECT max(j) FROM t) m FROM t a ORDER BY i, j",
        "i,n,m / 1,1,30 / 2,2,30 / 2,2,30 / 4,1,30 / 7,1,30 / ,0,30",
    )
    var raised = String()
    try:
        _ = sql("SELECT (SELECT i FROM t) x FROM t", _frames()).collect()
    except error:
        raised = String(error)
    assert_true("more than one" in raised or "one element" in raised, raised)


def test_set_operations_and_values() raises:
    """Columns pair by position, nulls count as equal, and ORDER BY applies
    to the combined rows."""
    _gives(
        "SELECT i FROM t UNION SELECT j FROM t ORDER BY i",
        "i / -20 / 1 / 2 / 4 / 5 / 7 / 10 / 30 / ",
    )
    _gives(
        "SELECT i FROM t INTERSECT SELECT * FROM (VALUES (2), (9), (NULL)) v"
        " ORDER BY 1",
        "i / 2 / ",
    )
    _gives(
        "SELECT i FROM t EXCEPT VALUES (1), (2), (NULL) ORDER BY i", "i / 4 / 7"
    )
    _gives("VALUES (1, 'b'), (2, 'a') ORDER BY col1", "col0,col1 / 2,a / 1,b")
    _gives(
        "SELECT DISTINCT ON (i) i, j FROM t ORDER BY i, j DESC",
        "i,j / 1,10 / 2,5 / 4, / 7,5 / ,30",
    )


def test_date_arithmetic() raises:
    _gives(
        "SELECT day + 1 a, day - DATE '2024-01-01' b FROM t"
        " WHERE day >= DATE '2024-03-31' - INTERVAL 1 MONTH",
        "a,b / 2024-03-01,59",
    )


def test_integer_division() raises:
    """`//` and `%` round toward zero, and dividing by zero is an error unless
    a CASE or an earlier condition leaves the row out."""
    _gives(
        "SELECT -7 // 2 a, -7 % 3 b, 7 % -3 c, mod(7, 2) d, 7 // NULL e,"
        " (-7.5)::DOUBLE % 2 f, 7.5 % 2 g FROM t LIMIT 1",
        "a,b,c,d,e,f,g / -3,-1,1,1,,-1.5,1.5",
    )
    _gives(
        "SELECT j // 3 a, j % 3 b, j % i c FROM t",
        "a,b,c / 3,1,0 / -6,-2,0 / 10,0, / ,, / 1,2,1 / 1,2,5",
    )
    _gives(
        "SELECT CASE WHEN i <> 2 THEN 12 // (i - 2) END a FROM t",
        "a / -12 /  /  / 6 /  / 2",
    )
    _gives("SELECT i FROM t WHERE i <> 2 AND 12 % (i - 2) = 2", "i / 7")
    for query in [
        "SELECT i // 0 FROM t",
        "SELECT 5 % (i - 2) FROM t",
        "SELECT 1.5 % 0 FROM t",
    ]:
        var message = String()
        try:
            _ = sql(query, _frames()).collect()
        except error:
            message = String(error)
        assert_true("division by zero" in message, query + ": " + message)


def test_overflow_suggests_a_cast() raises:
    for query in [
        'SELECT "Mixed Name" * 100 FROM t',
        "SELECT sum(j + 9223372036854775000) FROM t",
    ]:
        var message = String()
        try:
            _ = sql(query, _frames()).collect()
        except error:
            message = String(error)
        assert_true("cast the input to a wider type" in message, message)


def test_errors_name_the_place() raises:
    _fails("SELECT nope FROM t", 8, "no column named 'nope'")
    _fails("SELECT i FROM u", 15, "no table named 'u'; the tables are t")
    _fails("SELECT x.i FROM t", 8, "no table named 'x'")
    _fails("SELECT i, sum(j) FROM t", 8, "must be in GROUP BY")
    _fails("SELECT i FROM t WHERE sum(i) > 1", 23, "with HAVING")
    _fails("SELECT sum(sum(i)) FROM t", 12, "another aggregate")
    _fails("SELECT i FROM t WHERE i", 23, "true or false condition")
    _fails("SELECT i FROM t WHERE day > 'soon'", 29, "not a valid date")
    _fails("SELECT i FROM t WHERE s > 1", 23, "CAST one of them")
    _fails("SELECT i FROM t GROUP BY 3", 26, "GROUP BY 3 is out of range")
    _fails("SELECT DISTINCT i FROM t ORDER BY j", 35, "selected expressions")
    _fails("SELECT frob(i) FROM t", 8, "the function FROB")
    _fails("SELECT left(s) FROM t", 8, "LEFT takes 2 arguments, got 1")


def test_forms_not_supported_yet_are_named() raises:
    _fails(
        "SELECT i FROM t FULL JOIN t u ON t.i < u.i", 17, "a FULL JOIN whose ON"
    )
    _fails("SELECT i FROM t JOIN t u ON t.i = u.i", 8, "both 't.i' and 'u.i'")
    _fails("SELECT t.i FROM t JOIN t ON true", 19, "give one an alias")
    _fails("SELECT i FROM t JOIN t u USING (k)", 17, "a column 'k' on both")
    _fails("SELECT i FROM t EXCEPT ALL SELECT i FROM t", 1, "EXCEPT ALL")
    _fails("SELECT i FROM t UNION SELECT i, j FROM t", 23, "got 1 and 2")
    _fails("SELECT i FROM t UNION SELECT s FROM t", 23, "CAST one of them")
    _fails("SELECT sum(i) OVER () FROM t", 8, "window functions")
    _fails(
        "SELECT i FROM t WHERE j < (SELECT sum(j) FROM t u WHERE u.i > t.i)",
        57,
        "other than by =",
    )
    _fails("SELECT i FROM t WHERE i = (SELECT i, j FROM t)", 27, "one column")
    _fails(
        "SELECT i FROM t WHERE i > ALL (SELECT j FROM t)", 23, "a subquery in"
    )
    _fails("SELECT f // 2 FROM t", 8, "// divides integers, not")
    _fails("SELECT day * 2 FROM t", 8, "cannot compute date * ")
    _fails("SELECT i + INTERVAL 1 DAY FROM t", 8, "a date or timestamp")
    _fails("SELECT g FROM t GROUP BY ROLLUP (g)", 1, "ROLLUP")
