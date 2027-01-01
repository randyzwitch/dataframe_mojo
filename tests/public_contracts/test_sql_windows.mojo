"""SQL window functions: OVER, frames, named windows, QUALIFY, and windows
over grouped queries.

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
    """Three partitions, one of them null; ties and a null in `v`."""
    return DataFrame(
        [
            Series("id", Column[Int64]([1, 2, 3, 4, 5, 6])),
            Series(
                "g",
                Column[String](
                    ["x", "x", "x", "y", "y", ""],
                    [True, True, True, True, True, False],
                ),
            ),
            Series(
                "v",
                Column[Int32](
                    [10, 20, 20, 0, 5, 7],
                    [True, True, True, False, True, True],
                ),
            ),
            Series(
                "f",
                Column[Float64](
                    [1.5, 0, 2.5, 4.0, 0.5, 3.0],
                    [True, False, True, True, True, True],
                ),
            ),
        ]
    )


def _days() raises -> DataFrame:
    """Dates a month apart around a leap day, timestamps hours apart, and a
    null of each."""
    var valid: List[Bool] = [True, True, True, False, True]
    return DataFrame(
        [
            Series("id", Column[Int64]([1, 2, 3, 4, 5])),
            Series(
                "d", Column[Int64]([19753, 19782, 19783, 0, 19813], valid)
            ).with_dtype(DataType.DATE),
            Series(
                "ts",
                Column[Int64](
                    [
                        1706695200000000,
                        1706778000000000,
                        1706824800000000,
                        0,
                        1706954400000000,
                    ],
                    valid,
                ),
            ).with_dtype(DataType.datetime("us")),
        ]
    )


def _frames() raises -> Dict[String, DataFrame]:
    var frames = Dict[String, DataFrame]()
    frames["t"] = _table()
    frames["e"] = _days()
    return frames^


def _gives(query: String, expected: String) raises:
    """The result as CSV, with rows separated by ` / `."""
    var text = to_csv_string(sql(query, _frames()).collect())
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


def test_ranking() raises:
    _gives(
        "SELECT id, row_number() OVER (PARTITION BY g ORDER BY id DESC) AS n"
        " FROM t ORDER BY id",
        "id,n / 1,3 / 2,2 / 3,1 / 4,2 / 5,1 / 6,1",
    )
    # Rows that tie share a rank, and nulls come last unless told otherwise.
    _gives(
        "SELECT id, rank() OVER (ORDER BY v) AS r, dense_rank() OVER (ORDER"
        " BY v) AS d FROM t ORDER BY id",
        "id,r,d / 1,3,3 / 2,4,4 / 3,4,4 / 4,6,5 / 5,1,1 / 6,2,2",
    )
    _gives(
        "SELECT id, rank() OVER (ORDER BY v DESC NULLS FIRST) AS r FROM t"
        " ORDER BY id",
        "id,r / 1,4 / 2,2 / 3,2 / 4,1 / 5,6 / 6,5",
    )
    _gives(
        "SELECT id, percent_rank() OVER (ORDER BY v) AS p, round(cume_dist()"
        " OVER (ORDER BY v), 3) AS c FROM t ORDER BY id",
        "id,p,c / 1,0.4,0.5 / 2,0.6,0.833 / 3,0.6,0.833 / 4,1.0,1.0"
        " / 5,0.0,0.167 / 6,0.2,0.333",
    )
    _gives(
        "SELECT id, ntile(4) OVER (ORDER BY id) AS q FROM t ORDER BY id",
        "id,q / 1,1 / 2,1 / 3,2 / 4,2 / 5,3 / 6,4",
    )


def test_offsets_and_values() raises:
    _gives(
        "SELECT id, lag(v) OVER (ORDER BY id) AS a, lead(v, 2, -1) OVER"
        " (ORDER BY id) AS b FROM t ORDER BY id",
        "id,a,b / 1,,20 / 2,10, / 3,20,5 / 4,20,7 / 5,,-1 / 6,5,-1",
    )
    # A shift stays inside its partition.
    _gives(
        "SELECT id, lag(g, 1, 'none') OVER (PARTITION BY g ORDER BY id) AS a"
        " FROM t ORDER BY id",
        "id,a / 1,none / 2,x / 3,x / 4,none / 5,y / 6,none",
    )
    # With ORDER BY and no frame, the frame ends at the current row.
    _gives(
        "SELECT id, first_value(v) OVER w AS a, last_value(v) OVER w AS b,"
        " nth_value(v, 2) OVER w AS c FROM t WINDOW w AS (PARTITION BY g"
        " ORDER BY id) ORDER BY id",
        "id,a,b,c / 1,10,10, / 2,10,20,20 / 3,10,20,20 / 4,,, / 5,,5,5"
        " / 6,7,7,",
    )
    _gives(
        "SELECT id, first_value(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING"
        " AND 1 FOLLOWING) AS a, last_value(v) OVER (ORDER BY id ROWS BETWEEN"
        " 1 FOLLOWING AND 2 FOLLOWING) AS b FROM t ORDER BY id",
        "id,a,b / 1,10,20 / 2,10, / 3,20,5 / 4,20,7 / 5,,7 / 6,5,",
    )


def test_aggregates_and_default_frames() raises:
    # Without ORDER BY the frame is the partition.
    _gives(
        "SELECT id, sum(v) OVER () AS s, count(*) OVER (PARTITION BY g) AS n,"
        " avg(f) OVER (PARTITION BY g) AS a FROM t ORDER BY id",
        "id,s,n,a / 1,62,3,2.0 / 2,62,3,2.0 / 3,62,3,2.0 / 4,62,2,2.25"
        " / 5,62,2,2.25 / 6,62,1,3.0",
    )
    # With ORDER BY it runs to the last row that ties with the current one.
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY v) AS s, count(*) OVER (ORDER BY v)"
        " AS n FROM t ORDER BY id",
        "id,s,n / 1,22,3 / 2,62,5 / 3,62,5 / 4,62,6 / 5,5,1 / 6,12,2",
    )
    _gives(
        "SELECT id, sum(v) FILTER (WHERE f > 1) OVER (ORDER BY id) AS s FROM"
        " t ORDER BY id",
        "id,s / 1,10 / 2,10 / 3,30 / 4,30 / 5,30 / 6,37",
    )
    _gives(
        "SELECT id, round(v - avg(v) OVER (PARTITION BY g), 2) AS d, CASE"
        " WHEN row_number() OVER (ORDER BY id) > 4 THEN 'late' ELSE 'early'"
        " END AS c FROM t ORDER BY id",
        "id,d,c / 1,-6.67,early / 2,3.33,early / 3,3.33,early / 4,,early"
        " / 5,0.0,late / 6,0.0,late",
    )


def test_frames() raises:
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY v ROWS UNBOUNDED PRECEDING) AS s"
        " FROM t ORDER BY v, id",
        "id,s / 5,5 / 6,12 / 1,22 / 2,42 / 3,62 / 4,62",
    )
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING"
        " AND CURRENT ROW) AS s, max(f) OVER (PARTITION BY g ORDER BY id ROWS"
        " BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS m FROM t ORDER BY"
        " id",
        "id,s,m / 1,10,1.5 / 2,30,1.5 / 3,50,2.5 / 4,50,4.0 / 5,55,4.0"
        " / 6,62,3.0",
    )
    # An empty frame sums to null and counts zero.
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1"
        " FOLLOWING) AS s, count(v) OVER (ORDER BY id ROWS BETWEEN 1"
        " PRECEDING AND 1 FOLLOWING) AS n, avg(v) OVER (ORDER BY id ROWS"
        " BETWEEN 2 PRECEDING AND 1 PRECEDING) AS a FROM t ORDER BY id",
        "id,s,n,a / 1,30,2, / 2,50,3,10.0 / 3,40,2,15.0 / 4,25,2,20.0"
        " / 5,12,2,20.0 / 6,12,2,5.0",
    )
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND"
        " UNBOUNDED FOLLOWING) AS s, min(v) OVER (ORDER BY id ROWS BETWEEN 1"
        " FOLLOWING AND UNBOUNDED FOLLOWING) AS m FROM t ORDER BY id",
        "id,s,m / 1,62,5 / 2,52,5 / 3,32,5 / 4,12,5 / 5,12,7 / 6,7,",
    )
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY v RANGE BETWEEN CURRENT ROW AND"
        " UNBOUNDED FOLLOWING) AS s, count(*) OVER (ORDER BY v RANGE BETWEEN"
        " CURRENT ROW AND CURRENT ROW) AS n FROM t ORDER BY id",
        "id,s,n / 1,50,1 / 2,40,2 / 3,40,2 / 4,,1 / 5,62,1 / 6,57,1",
    )


def test_aggregates_of_constants_over_frames() raises:
    """A constant has a value at every row of the frame (#2274)."""
    _gives(
        "SELECT id, sum(1) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND"
        " CURRENT ROW) AS s, count(1 + 1) OVER (ORDER BY id ROWS BETWEEN 1"
        " PRECEDING AND 1 FOLLOWING) AS c, avg(2) OVER (ORDER BY id ROWS"
        " BETWEEN 2 PRECEDING AND 1 PRECEDING) AS a FROM t ORDER BY id",
        "id,s,c,a / 1,1,2, / 2,2,3,2.0 / 3,2,3,2.0 / 4,2,3,2.0 / 5,2,3,2.0"
        " / 6,2,2,2.0",
    )
    _gives(
        "SELECT id, max(3) OVER (PARTITION BY g ORDER BY id) AS m, min(1 + 1)"
        " OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 1 FOLLOWING AND"
        " UNBOUNDED FOLLOWING) AS n, sum(1) OVER (PARTITION BY g ORDER BY id)"
        " AS s FROM t ORDER BY id",
        "id,m,n,s / 1,3,2,1 / 2,3,2,2 / 3,3,,3 / 4,3,2,1 / 5,3,,2 / 6,3,,1",
    )
    _gives(
        "SELECT id, sum(1) OVER (ORDER BY v RANGE BETWEEN CURRENT ROW AND"
        " UNBOUNDED FOLLOWING) AS s, max(2) OVER (ORDER BY v RANGE BETWEEN"
        " CURRENT ROW AND UNBOUNDED FOLLOWING) AS m FROM t ORDER BY id",
        "id,s,m / 1,4,2 / 2,3,2 / 3,3,2 / 4,1,2 / 5,6,2 / 6,5,2",
    )
    # A FILTER keeps some rows; a null constant is null at every row.
    _gives(
        "SELECT id, sum(1) FILTER (WHERE v > 5) OVER (ORDER BY id) AS s,"
        " sum(CAST(NULL AS INTEGER)) OVER (ORDER BY id ROWS 1 PRECEDING) AS"
        " n, count(NULL) OVER (ORDER BY id ROWS 1 PRECEDING) AS k, first(7)"
        " OVER (ORDER BY id ROWS 1 PRECEDING) AS fi, bool_or(true) OVER"
        " (ORDER BY id ROWS 1 PRECEDING) AS b FROM t ORDER BY id",
        "id,s,n,k,fi,b / 1,1,,0,7,true / 2,2,,0,7,true / 3,3,,0,7,true"
        " / 4,3,,0,7,true / 5,3,,0,7,true / 6,4,,0,7,true",
    )
    var schema = sql(
        "SELECT sum(1) OVER (ORDER BY id ROWS 1 PRECEDING) AS s FROM t",
        _frames(),
    ).schema()
    assert_true(schema["s"] == DataType.INT64)


def test_named_windows() raises:
    _gives(
        "SELECT id, sum(v) OVER w AS s, rank() OVER (w ORDER BY f) AS r FROM"
        " t WINDOW w AS (PARTITION BY g) ORDER BY id",
        "id,s,r / 1,50,1 / 2,50,3 / 3,50,2 / 4,5,2 / 5,5,1 / 6,7,1",
    )
    _gives(
        "SELECT id, row_number() OVER w2 AS n FROM t WINDOW w AS (PARTITION"
        " BY g), W2 AS (w ORDER BY id DESC) ORDER BY id",
        "id,n / 1,3 / 2,2 / 3,1 / 4,2 / 5,1 / 6,1",
    )


def test_qualify_and_order_by() raises:
    _gives(
        "SELECT id FROM t QUALIFY row_number() OVER (PARTITION BY g ORDER BY"
        " id) = 1 ORDER BY id",
        "id / 1 / 4 / 6",
    )
    _gives(
        "SELECT id, rank() OVER (ORDER BY f DESC) AS r FROM t QUALIFY r <= 2"
        " ORDER BY id",
        "id,r / 4,1 / 6,2",
    )
    _gives(
        "SELECT id FROM t ORDER BY rank() OVER (ORDER BY f DESC), id",
        "id / 4 / 6 / 3 / 1 / 5 / 2",
    )
    _gives(
        "SELECT x.id, x.n FROM (SELECT id, row_number() OVER (PARTITION BY g"
        " ORDER BY v DESC, id) AS n FROM t) x WHERE x.n = 2 ORDER BY 1",
        "id,n / 3,2 / 4,2",
    )


def test_windows_over_grouped_queries() raises:
    """A window is computed after grouping, over the groups."""
    _gives(
        "SELECT g, sum(v) AS s, sum(sum(v)) OVER () AS total, rank() OVER"
        " (ORDER BY sum(v) DESC) AS r FROM t GROUP BY g ORDER BY g",
        "g,s,total,r / x,50,62,1 / y,5,62,3 / ,7,62,2",
    )
    _gives(
        "SELECT g, round(sum(v) * 100 / sum(sum(v)) OVER (), 2) AS pct FROM t"
        " GROUP BY g ORDER BY g",
        "g,pct / x,80.65 / y,8.06 / ,11.29",
    )
    _gives(
        "SELECT g, v, count(*) AS c, sum(count(*)) OVER (PARTITION BY g) AS"
        " n, avg(sum(f)) OVER (PARTITION BY g) AS a FROM t GROUP BY g, v"
        " ORDER BY g, v",
        "g,v,c,n,a / x,10,1,3,2.0 / x,20,2,3,2.0 / y,5,1,2,2.25"
        " / y,,1,2,2.25 / ,7,1,1,3.0",
    )
    _gives(
        "SELECT g, sum(v) AS s FROM t GROUP BY g QUALIFY rank() OVER (ORDER"
        " BY sum(v)) = 1",
        "g,s / y,5",
    )
    _gives(
        "SELECT g, sum(sum(v)) OVER (ORDER BY g ROWS BETWEEN UNBOUNDED"
        " PRECEDING AND CURRENT ROW) AS s FROM t GROUP BY g ORDER BY g",
        "g,s / x,50 / y,55 / ,62",
    )


def test_lazy_frames() raises:
    var frames = Dict[String, LazyFrame]()
    frames["t"] = _table().lazy().filter(col("id") > 1)
    var plan = sql(
        "SELECT id, row_number() OVER (PARTITION BY g ORDER BY id) AS n,"
        " sum(v) OVER (PARTITION BY g) AS s FROM t ORDER BY id",
        frames,
    )
    assert_equal(
        to_csv_string(plan.collect()),
        "id,n,s\n2,1,40\n3,2,40\n4,1,5\n5,2,5\n6,1,7\n",
    )


def test_many_rows_in_shuffled_order() raises:
    """Row order and partitions hold over more rows than one batch."""
    var count = 300000
    var ids = List[Int64](capacity=count)
    var groups = List[Int64](capacity=count)
    for i in range(count):
        var id = Int64((i * 7919) % count)
        ids.append(id)
        groups.append(id % 7)
    var frames = Dict[String, DataFrame]()
    frames["big"] = DataFrame(
        [
            Series("id", Column[Int64](ids^)),
            Series("g", Column[Int64](groups^)),
        ]
    )
    var wrong = sql(
        "SELECT count(*) AS wrong, count(n) AS n FROM (SELECT id,"
        " row_number() OVER (PARTITION BY g ORDER BY id) AS n, sum(id) OVER"
        " (ORDER BY id) AS s, lag(id) OVER (ORDER BY id DESC) AS l,"
        " count(*) OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 2 PRECEDING"
        " AND 2 FOLLOWING) AS c FROM big) x WHERE n <> id // 7 + 1 OR s <>"
        " id * (id + 1) // 2 OR coalesce(l, id + 1) <> id + 1 OR (c <> 5 AND"
        " id BETWEEN 14 AND 299900)",
        frames,
    ).collect()
    assert_equal(to_csv_string(wrong), "wrong,n\n0,0\n")
    var kept = sql(
        "SELECT count(*) AS n, min(id) AS low FROM (SELECT id FROM big"
        " QUALIFY rank() OVER (PARTITION BY g ORDER BY id DESC) <= 2) x",
        frames,
    ).collect()
    assert_equal(to_csv_string(kept), "n,low\n14,299986\n")


def test_least_and_greatest_of_frames_bounded_on_both_sides() raises:
    """Frames near a partition's first or last row hold fewer rows, and a
    frame with only nulls, or outside the partition, gives null."""
    var around = " OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING)"
    _gives(
        "SELECT id, min(v)"
        + around
        + " AS a, max(f)"
        + around
        + " AS b, max(v) OVER (ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1"
        " PRECEDING) AS c, min(v) OVER (ORDER BY id ROWS BETWEEN 1 FOLLOWING"
        " AND 3 FOLLOWING) AS d FROM t ORDER BY id",
        "id,a,b,c,d / 1,10,1.5,,20 / 2,10,2.5,10,5 / 3,20,4.0,20,5"
        " / 4,5,4.0,20,5 / 5,5,4.0,20,7 / 6,5,3.0,5,",
    )
    # Inside partitions, of text, wider than the table, and of one row.
    _gives(
        "SELECT id, max(v) OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 1"
        " PRECEDING AND CURRENT ROW) AS a, min(g)"
        + around
        + " AS b, max(v) OVER (ORDER BY id ROWS BETWEEN 10 PRECEDING AND 10"
        " FOLLOWING) AS c, min(v) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW"
        " AND CURRENT ROW) AS d FROM t ORDER BY id",
        "id,a,b,c,d / 1,10,x,20,10 / 2,20,x,20,20 / 3,20,x,20,20 / 4,,x,20,"
        " / 5,5,y,20,5 / 6,7,y,20,7",
    )
    _gives(
        "SELECT id, bool_or(v > 10)"
        + around
        + " AS a, bool_and(v > 5)"
        + around
        + " AS b FROM t ORDER BY id",
        "id,a,b / 1,true,true / 2,true,true / 3,true,true / 4,true,false"
        " / 5,false,false / 6,false,false",
    )


def _nan_frames() raises -> Dict[String, DataFrame]:
    """Partitions of floats with NaN: among numbers, at the end, alone,
    beside nulls, and beside the infinities."""
    var nan = Float64(FloatLiteral.nan)
    var inf = Float64(FloatLiteral.infinity)
    var frames = Dict[String, DataFrame]()
    frames["n"] = DataFrame(
        [
            Series(
                "g",
                Column[String](
                    [
                        "a",
                        "a",
                        "a",
                        "a",
                        "b",
                        "b",
                        "b",
                        "c",
                        "c",
                        "c",
                        "d",
                        "d",
                        "d",
                        "d",
                        "d",
                        "f",
                        "f",
                        "f",
                        "f",
                    ]
                ),
            ),
            Series(
                "i",
                Column[Int64](
                    [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3]
                ),
            ),
            Series(
                "x",
                Column[Float64](
                    [
                        1,
                        nan,
                        2,
                        3,
                        1,
                        2,
                        nan,
                        nan,
                        nan,
                        nan,
                        0,
                        nan,
                        0,
                        1,
                        nan,
                        inf,
                        nan,
                        -inf,
                        1,
                    ],
                    [
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                        True,
                        False,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                    ],
                ),
            ),
        ]
    )
    return frames^


def _nan_gives(query: String, expected: String) raises:
    var text = to_csv_string(sql(query, _nan_frames()).collect())
    var rows = String(text[byte = 0 : text.byte_length() - 1]).replace(
        "\n", " / "
    )
    assert_equal(rows, expected, query)


def test_least_and_greatest_with_nan() raises:
    """NaN orders above every number: the least value is NaN only in a
    frame without numbers, and the greatest is NaN in any frame with a NaN,
    whichever way the frame is computed."""

    def over(frame: String) -> String:
        return " OVER (PARTITION BY g ORDER BY i ROWS BETWEEN " + frame + ")"

    var around = over("1 PRECEDING AND 1 FOLLOWING")
    _nan_gives(
        "SELECT g, i, min(x)"
        + around
        + " AS a, max(x)"
        + around
        + " AS b FROM n ORDER BY g, i",
        "g,i,a,b / a,0,1.0,NaN / a,1,1.0,NaN / a,2,2.0,NaN / a,3,2.0,3.0"
        " / b,0,1.0,2.0 / b,1,1.0,NaN / b,2,2.0,NaN / c,0,NaN,NaN"
        " / c,1,NaN,NaN / c,2,NaN,NaN / d,0,NaN,NaN / d,1,NaN,NaN"
        " / d,2,1.0,NaN / d,3,1.0,NaN / d,4,1.0,NaN / f,0,inf,NaN"
        " / f,1,-inf,NaN / f,2,-inf,NaN / f,3,-inf,1.0",
    )
    _nan_gives(
        "SELECT g, i, max(x)"
        + over("UNBOUNDED PRECEDING AND CURRENT ROW")
        + " AS a, min(x)"
        + over("1 FOLLOWING AND UNBOUNDED FOLLOWING")
        + " AS b, max(x)"
        + over("2 PRECEDING AND 1 PRECEDING")
        + " AS c, min(CAST(x AS FLOAT))"
        + over("CURRENT ROW AND 2 FOLLOWING")
        + " AS d FROM n ORDER BY g, i",
        "g,i,a,b,c,d / a,0,1.0,2.0,,1.0 / a,1,NaN,2.0,1.0,2.0"
        " / a,2,NaN,3.0,NaN,2.0 / a,3,NaN,,NaN,3.0 / b,0,1.0,2.0,,1.0"
        " / b,1,2.0,NaN,1.0,2.0 / b,2,NaN,,2.0,NaN / c,0,NaN,NaN,,NaN"
        " / c,1,NaN,NaN,NaN,NaN / c,2,NaN,,NaN,NaN / d,0,,1.0,,NaN"
        " / d,1,NaN,1.0,,1.0 / d,2,NaN,1.0,NaN,1.0 / d,3,NaN,NaN,NaN,1.0"
        " / d,4,NaN,,1.0,NaN / f,0,inf,-inf,,-inf / f,1,NaN,-inf,inf,-inf"
        " / f,2,NaN,1.0,NaN,-inf / f,3,NaN,,NaN,1.0",
    )


def test_aggregate_greatest_with_nan() raises:
    """The greatest value is NaN wherever a NaN is among the values: in a
    whole table, a group, a whole partition and a frame of peers."""
    _nan_gives(
        "SELECT g, max(x) a, min(x) b, max(CAST(x AS FLOAT)) c,"
        " max(DISTINCT x) d FROM n GROUP BY g ORDER BY g",
        "g,a,b,c,d / a,NaN,1.0,NaN,NaN / b,NaN,1.0,NaN,NaN"
        " / c,NaN,NaN,NaN,NaN / d,NaN,1.0,NaN,NaN / f,NaN,-inf,NaN,NaN",
    )
    _nan_gives(
        "SELECT max(x) a, max(x) FILTER (WHERE g = 'f' AND i <> 1) b FROM n",
        "a,b / NaN,inf",
    )
    _nan_gives(
        "SELECT g, i, max(x) OVER (PARTITION BY g) a, max(x) OVER (PARTITION"
        " BY g ORDER BY i % 2 RANGE BETWEEN CURRENT ROW AND CURRENT ROW) b"
        " FROM n ORDER BY g, i",
        "g,i,a,b / a,0,NaN,2.0 / a,1,NaN,NaN / a,2,NaN,2.0 / a,3,NaN,NaN"
        " / b,0,NaN,NaN / b,1,NaN,2.0 / b,2,NaN,NaN / c,0,NaN,NaN"
        " / c,1,NaN,NaN / c,2,NaN,NaN / d,0,NaN,NaN / d,1,NaN,NaN"
        " / d,2,NaN,NaN / d,3,NaN,NaN / d,4,NaN,NaN / f,0,NaN,inf"
        " / f,1,NaN,NaN / f,2,NaN,inf / f,3,NaN,NaN",
    )


def test_frames_without_rows() raises:
    """Offsets that leave nothing between them give every row an empty
    frame: its count is zero and everything else is null."""
    var before = " OVER (ORDER BY id ROWS BETWEEN 2 PRECEDING AND 3 PRECEDING)"
    _gives(
        "SELECT id, count(*)"
        + before
        + " AS n, count(v) OVER (ORDER BY id ROWS BETWEEN 3 FOLLOWING AND 2"
        " FOLLOWING) AS m, sum(v)"
        + before
        + " AS s, avg(v)"
        + before
        + " AS a, max(v)"
        + before
        + " AS x, first_value(v)"
        + before
        + " AS f, nth_value(v, 1)"
        + before
        + " AS h FROM t ORDER BY id",
        "id,n,m,s,a,x,f,h / 1,0,0,,,,, / 2,0,0,,,,, / 3,0,0,,,,, / 4,0,0,,,,,"
        " / 5,0,0,,,,, / 6,0,0,,,,,",
    )
    # A frame written to run backward is an error, whatever its offsets.
    _fails(
        "SELECT sum(v) OVER (ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 1"
        " PRECEDING) FROM t",
        20,
        "a frame that starts at a FOLLOWING row cannot end",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY id ROWS BETWEEN 1 FOLLOWING AND"
        " CURRENT ROW) FROM t",
        20,
        "a frame that starts at a FOLLOWING row cannot end",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND 1"
        " PRECEDING) FROM t",
        20,
        "a frame that starts at the current row cannot end",
    )


def test_ignore_nulls() raises:
    _gives(
        "SELECT id, lag(f IGNORE NULLS) OVER (ORDER BY id) AS a, lead(v, 1,"
        " -1 IGNORE NULLS) OVER (ORDER BY id) AS b, lag(v, 2 IGNORE NULLS)"
        " OVER (PARTITION BY g ORDER BY id) AS c, lag(v RESPECT NULLS) OVER"
        " (ORDER BY id) AS d FROM t ORDER BY id",
        "id,a,b,c,d / 1,,20,, / 2,1.5,20,,10 / 3,1.5,5,10,20 / 4,2.5,5,,20"
        " / 5,4.0,7,, / 6,0.5,-1,,5",
    )
    _gives(
        "SELECT id, first_value(v IGNORE NULLS) OVER (ORDER BY id DESC) AS a,"
        " last_value(f IGNORE NULLS) OVER (ORDER BY id) AS b, first_value(f"
        " IGNORE NULLS) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1"
        " FOLLOWING) AS c, last_value(v IGNORE NULLS) OVER (ORDER BY id ROWS"
        " BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS d FROM t ORDER BY id",
        "id,a,b,c,d / 1,7,1.5,1.5,20 / 2,7,1.5,1.5,20 / 3,7,2.5,2.5,20"
        " / 4,7,4.0,2.5,5 / 5,7,0.5,4.0,7 / 6,7,3.0,0.5,7",
    )
    # Frames that start or end away from the current row, and by peers.
    _gives(
        "SELECT id, last_value(v IGNORE NULLS) OVER (ORDER BY id ROWS BETWEEN"
        " 2 FOLLOWING AND UNBOUNDED FOLLOWING) AS a, first_value(v IGNORE"
        " NULLS) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND 3"
        " PRECEDING) AS b, first_value(v IGNORE NULLS) OVER (PARTITION BY g"
        " ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS c,"
        " last_value(v IGNORE NULLS) OVER (ORDER BY f RANGE BETWEEN UNBOUNDED"
        " PRECEDING AND CURRENT ROW) AS d FROM t ORDER BY id",
        "id,a,b,c,d / 1,7,,10,10 / 2,7,,20,20 / 3,7,,20,20 / 4,7,10,5,7"
        " / 5,,10,5,5 / 6,,10,7,7",
    )
    _gives(
        "SELECT id, last_value(f IGNORE NULLS) OVER (ORDER BY v RANGE BETWEEN"
        " CURRENT ROW AND CURRENT ROW) AS b FROM t ORDER BY id",
        "id,b / 1,1.5 / 2,2.5 / 3,2.5 / 4,4.0 / 5,0.5 / 6,3.0",
    )
    _fails(
        "SELECT sum(v IGNORE NULLS) OVER (ORDER BY id) FROM t",
        8,
        "IGNORE NULLS applies to LAG, LEAD, FIRST_VALUE and LAST_VALUE, not"
        " to SUM",
    )
    _fails(
        "SELECT rank(IGNORE NULLS) OVER (ORDER BY id) FROM t",
        8,
        "not to RANK",
    )
    _fails(
        "SELECT abs(v IGNORE NULLS) FROM t",
        14,
        "IGNORE NULLS and RESPECT NULLS need a window function",
    )


def test_nth_value_of_frames_that_start_at_a_row() raises:
    _gives(
        "SELECT id, nth_value(v, 2) OVER (ORDER BY id ROWS BETWEEN 1"
        " PRECEDING AND CURRENT ROW) AS a, nth_value(v, 2) OVER (ORDER BY id"
        " ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING) AS b, nth_value(v, 3) OVER"
        " (ORDER BY id ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING) AS c,"
        " nth_value(v, 1) OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 1"
        " PRECEDING AND 1 PRECEDING) AS d FROM t ORDER BY id",
        "id,a,b,c,d / 1,,20,, / 2,20,20,5,10 / 3,20,20,7,20 / 4,,20,,"
        " / 5,5,,, / 6,7,5,,",
    )
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND"
        " CURRENT ROW EXCLUDE NO OTHERS) AS s FROM t ORDER BY id",
        "id,s / 1,10 / 2,30 / 3,40 / 4,20 / 5,5 / 6,12",
    )


def test_window_errors_name_the_place() raises:
    _fails(
        "SELECT id FROM t WHERE row_number() OVER (ORDER BY id) = 1",
        24,
        "a window function is not allowed in WHERE; filter by it with QUALIFY",
    )
    _fails(
        "SELECT g FROM t GROUP BY rank() OVER (ORDER BY g)",
        26,
        "a window function is not allowed in GROUP BY",
    )
    _fails(
        "SELECT g FROM t GROUP BY g HAVING rank() OVER (ORDER BY g) = 1",
        35,
        "a window function is not allowed in HAVING",
    )
    _fails(
        "SELECT sum(rank() OVER (ORDER BY id)) FROM t",
        12,
        "not allowed in another aggregate",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY rank() OVER (ORDER BY id)) FROM t",
        30,
        "not allowed in a window function",
    )
    _fails("SELECT sum(v) OVER nope FROM t", 20, "no window named 'nope'")
    _fails(
        "SELECT sum(v) OVER (w PARTITION BY g) FROM t WINDOW w AS (ORDER BY"
        " id)",
        20,
        "cannot have its own PARTITION BY",
    )
    _fails(
        "SELECT v, sum(f) OVER (PARTITION BY id) FROM t GROUP BY v",
        37,
        "must be in GROUP BY",
    )
    _fails("SELECT frob(v) OVER () FROM t", 8, "FROB is not a window function")
    _fails(
        "SELECT rank(v) OVER (ORDER BY id) FROM t", 8, "RANK takes 0 arguments"
    )
    _fails("SELECT ntile(0) OVER (ORDER BY id) FROM t", 8, "1 or more buckets")


def test_range_frames_with_offsets() raises:
    # A null key's frame is its peers; other keys never reach it.
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY v RANGE BETWEEN 5 PRECEDING AND 5"
        " FOLLOWING) AS s, count(*) OVER (ORDER BY v RANGE BETWEEN 5"
        " PRECEDING AND 5 FOLLOWING) AS c, avg(v) OVER (ORDER BY v RANGE"
        " BETWEEN 3 FOLLOWING AND 10 FOLLOWING) AS a FROM t ORDER BY id",
        "id,s,c,a / 1,22,3,20.0 / 2,40,2, / 3,40,2, / 4,,1, / 5,22,3,10.0 /"
        " 6,22,3,10.0",
    )
    # Descending, PRECEDING means larger keys; an offset may be a fraction.
    _gives(
        "SELECT id, min(f) OVER (PARTITION BY g ORDER BY v DESC RANGE BETWEEN"
        " 10 PRECEDING AND CURRENT ROW) AS m, max(f) OVER (ORDER BY f RANGE"
        " BETWEEN 1.5 PRECEDING AND 0.5 PRECEDING) AS x FROM t ORDER BY id",
        "id,m,x / 1,1.5,0.5 / 2,2.5, / 3,2.5,1.5 / 4,4.0,3.0 / 5,0.5, /"
        " 6,3.0,2.5",
    )
    _gives(
        "SELECT id, nth_value(v, 2) OVER (ORDER BY v RANGE BETWEEN CURRENT"
        " ROW AND UNBOUNDED FOLLOWING) AS n, nth_value(f, 2 IGNORE NULLS) OVER"
        " (ORDER BY id) AS m, first_value(f IGNORE NULLS) OVER (ORDER BY v"
        " RANGE BETWEEN 10 PRECEDING AND 10 FOLLOWING) AS fv FROM t ORDER BY"
        " id",
        "id,n,m,fv / 1,20,,0.5 / 2,20,,1.5 / 3,20,2.5,1.5 / 4,,2.5,4.0 /"
        " 5,7,2.5,0.5 / 6,10,2.5,0.5",
    )


def test_range_frame_edges_overflow_as_their_key_would() raises:
    var found = String("no error")
    try:
        _ = sql(
            "SELECT sum(v) OVER (ORDER BY v RANGE BETWEEN 2147483647 FOLLOWING"
            " AND UNBOUNDED FOLLOWING) FROM t",
            _frames(),
        ).collect()
    except error:
        found = String(error)
    assert_true("the frame edge 5 + 2147483647 is outside" in found, found)


def test_range_frames_over_dates() raises:
    # A month before March 31 is February 29; a number is days.
    _gives(
        "SELECT id, count(*) OVER (ORDER BY d RANGE BETWEEN INTERVAL 1 MONTH"
        " PRECEDING AND CURRENT ROW) AS c, sum(id) OVER (ORDER BY d RANGE"
        " BETWEEN 1 PRECEDING AND 30 FOLLOWING) AS s, sum(id) OVER (ORDER BY"
        " ts DESC RANGE BETWEEN INTERVAL 13 HOUR PRECEDING AND CURRENT ROW)"
        " AS t FROM e ORDER BY id",
        "id,c,s,t / 1,1,6,1 / 2,2,5,5 / 3,2,10,3 / 4,1,4,4 / 5,3,5,5",
    )
    var lazy = sql(
        "SELECT id, sum(id) OVER (ORDER BY d RANGE BETWEEN INTERVAL 1 MONTH"
        " PRECEDING AND CURRENT ROW) AS s FROM e ORDER BY id",
        _frames(),
    )
    assert_equal(
        to_csv_string(lazy.collect()), "id,s\n1,1\n2,3\n3,5\n4,4\n5,10\n"
    )


def test_groups_frames() raises:
    # Rows whose ORDER BY is null are one group like any other.
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY g GROUPS BETWEEN 1 PRECEDING AND"
        " CURRENT ROW) AS s, count(v) OVER (ORDER BY g, v GROUPS BETWEEN"
        " CURRENT ROW AND 1 FOLLOWING) AS c FROM t ORDER BY id",
        "id,s,c / 1,50,3 / 2,50,3 / 3,50,3 / 4,55,1 / 5,55,1 / 6,12,1",
    )


def test_quantiles_and_moments_of_frames() raises:
    # Sample moments of one value are null, population moments 0; the
    # discrete quantile is one of the frame's values.
    _gives(
        "SELECT id, median(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND"
        " 1 FOLLOWING) AS m, quantile_disc(f, 0.5) OVER (PARTITION BY g ORDER"
        " BY id) AS q, round(stddev(v) OVER (ORDER BY v RANGE BETWEEN 10"
        " PRECEDING AND CURRENT ROW), 4) AS s, round(var_pop(f) OVER (ORDER BY"
        " g GROUPS BETWEEN CURRENT ROW AND 1 FOLLOWING), 4) AS p FROM t ORDER"
        " BY id",
        "id,m,q,s,p / 1,15.0,1.5,2.5166,1.6719 / 2,20.0,1.5,5.7735,1.6719 /"
        " 3,20.0,1.5,5.7735,1.6719 / 4,12.5,4.0,,2.1667 / 5,6.0,0.5,,2.1667 /"
        " 6,6.0,3.0,1.4142,0.0",
    )


def test_window_forms_not_supported_yet_are_named() raises:
    _fails(
        "SELECT sum(v) OVER (ORDER BY id, v RANGE BETWEEN 1 PRECEDING AND"
        " CURRENT ROW) FROM t",
        20,
        "needs exactly one ORDER BY expression",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY g RANGE BETWEEN 1 PRECEDING AND"
        " CURRENT ROW) FROM t",
        30,
        "needs a number, date or timestamp to order by",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY v RANGE BETWEEN INTERVAL 1 DAY"
        " PRECEDING AND CURRENT ROW) FROM t",
        46,
        "an INTERVAL frame offset needs a date or timestamp",
    )
    _fails(
        "SELECT sum(id) OVER (ORDER BY ts RANGE BETWEEN 1 PRECEDING AND"
        " CURRENT ROW) FROM e",
        48,
        "a RANGE frame over timestamps needs INTERVAL offsets",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY v RANGE BETWEEN v PRECEDING AND"
        " CURRENT ROW) FROM t",
        46,
        "a frame offset that reads a column (a different offset for each"
        " row) is not supported yet",
    )
    _fails(
        "SELECT product(v) OVER (ORDER BY id) FROM t",
        8,
        "PRODUCT over a frame that is part of the partition is not supported",
    )
    _fails(
        "SELECT quantile_disc(g, 0.5) FROM t",
        8,
        "QUANTILE_DISC of string values is not supported yet",
    )
    _fails(
        "SELECT median(d) OVER (ORDER BY id) FROM e",
        8,
        "MEDIAN of date values over a frame that is part of the partition is"
        " not supported yet",
    )
    _fails(
        "SELECT count(DISTINCT v) OVER (ORDER BY id) FROM t",
        8,
        "COUNT(DISTINCT ...) over a frame that is part of the partition",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND"
        " CURRENT ROW EXCLUDE CURRENT ROW) FROM t",
        74,
        "EXCLUDE in a window is not supported yet",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY id ROWS BETWEEN id PRECEDING AND"
        " CURRENT ROW) FROM t",
        46,
        "a frame offset that reads a column (a different offset for each"
        " row) is not supported yet",
    )


def test_frame_offsets_from_constant_expressions() raises:
    # A fraction of rows or groups rounds to the nearest whole number.
    _gives(
        "SELECT id, sum(v) OVER (ORDER BY id ROWS BETWEEN 1 + 1 PRECEDING AND"
        " CURRENT ROW) AS a, count(*) OVER (ORDER BY id ROWS BETWEEN 0.5"
        " PRECEDING AND CURRENT ROW) AS b, sum(v) OVER (ORDER BY v RANGE"
        " BETWEEN 2 * 5 PRECEDING AND CURRENT ROW) AS c, count(*) OVER (ORDER"
        " BY g GROUPS BETWEEN 1.5 PRECEDING AND CURRENT ROW) AS d FROM t"
        " ORDER BY id",
        "id,a,b,c,d / 1,10,1,22,3 / 2,30,2,50,3 / 3,50,2,50,3 / 4,40,2,,5 /"
        " 5,25,2,5,5 / 6,12,2,12,6",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY id ROWS BETWEEN 0 - 1 PRECEDING AND"
        " CURRENT ROW) FROM t",
        46,
        "a frame's offset cannot be negative",
    )
    _fails(
        "SELECT sum(v) OVER (ORDER BY id ROWS BETWEEN NULL PRECEDING AND"
        " CURRENT ROW) FROM t",
        46,
        "a frame's offset cannot be NULL",
    )
