"""A join on paired keys drops its right key, so a later join on a column
of that name reads the left input's own column; a shared name that is not
a key pair keeps both columns, the right one suffixed. Eager, lazy over
in-memory tables (which the cost-based join order reorders) and lazy over
Parquet files give the same rows. The expected rows were checked against
Polars 2.0."""
# contract-group: planner.relational
from std.os import getenv
from std.testing import assert_true
from dataframe import (
    Column,
    DataFrame,
    LazyFrame,
    Series,
    scan_parquet,
    write_parquet,
)
from tests.support.coverage_compare import assert_frame_unordered

comptime ROWS = 400


def _ints(name: String, values: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](values.copy()))


def _tables() raises -> List[DataFrame]:
    """`t0` (k, a), `t2` keyed by t0's `a` and holding a `k` of its own,
    `t2s` keyed by `b` with a `k` that is no key, a small `t1` and `t3` on
    `k`, and `t4` on `y`. The small tables make joining them first
    cheapest, so the written order is not the chosen one."""
    var k = List[Int64]()
    var a = List[Int64]()
    var t2_k = List[Int64]()
    var t2s_k = List[Int64]()
    var b = List[Int64]()
    var w = List[Int64]()
    for i in range(ROWS):
        k.append(Int64(i))
        a.append(Int64(1000 + (i * 37) % ROWS))
        t2_k.append(Int64(1000 + i))
        t2s_k.append(Int64(5000 + i))
        b.append(Int64(1000 + i))
        w.append(Int64(i))
    return [
        DataFrame([_ints("k", k), _ints("a", a)]),
        DataFrame(
            [
                _ints("k", [0, 5, 10, 15, 20]),
                _ints("v", [100, 105, 110, 115, 120]),
            ]
        ),
        DataFrame([_ints("k", t2_k), _ints("w", w)]),
        DataFrame([_ints("k", t2s_k), _ints("b", b), _ints("w", w)]),
        DataFrame([_ints("k", [0, 10, 20, 30]), _ints("z", [7, 8, 9, 10])]),
        DataFrame([_ints("y", [0, 10, 15, 99]), _ints("q", [1, 2, 3, 4])]),
    ]


def _sources(tables: List[DataFrame], name: String) raises -> List[LazyFrame]:
    """The tables as Parquet scans."""
    var directory = getenv("COVERAGE_TEST_TMP")
    assert_true(Bool(directory))
    var out = List[LazyFrame]()
    for i in range(len(tables)):
        var path = directory + "/shared-key-" + name + String(i) + ".parquet"
        write_parquet(tables[i], path)
        out.append(scan_parquet(path))
    return out^


def _expected(
    keys: List[Int64], suffixed: Bool, three: Bool, through_y: Bool
) raises -> DataFrame:
    """The rows Polars gives for t0's `keys`: a = 1000 + w,
    w = k * 37 % 400, k_right = 5000 + w, v = 100 + k, z and q by key."""
    var a = List[Int64]()
    var w = List[Int64]()
    var right = List[Int64]()
    var v = List[Int64]()
    var z = List[Int64]()
    var q = List[Int64]()
    for key in keys:
        var x = Int64((Int(key) * 37) % ROWS)
        a.append(1000 + x)
        w.append(x)
        right.append(5000 + x)
        v.append(100 + key)
        z.append(7 + key // 10)
        q.append(Int64(1 if key == 0 else (2 if key == 10 else 3)))
    var columns: List[Series] = [_ints("k", keys), _ints("a", a)]
    if suffixed:
        columns.append(_ints("k_right", right))
    if not through_y:
        columns.append(_ints("w", w))
    columns.append(_ints("v", v))
    if three:
        columns.append(_ints("z", z))
    if through_y:
        columns.append(_ints("q", q))
    return DataFrame(columns^)


def _check(lazy: LazyFrame, eager: DataFrame, expected: DataFrame) raises:
    assert_frame_unordered(eager, expected)
    assert_frame_unordered(lazy.collect(), expected)
    assert_frame_unordered(lazy.collect(optimize=False), expected)


def test_a_join_on_a_dropped_right_keys_name_reads_the_left_column() raises:
    var t = _tables()
    var f = _sources(t, "dropped")
    var expected = _expected([0, 5, 10, 15, 20], False, False, False)
    var eager = (
        t[0].join(t[2], left_on=["a"], right_on=["k"]).join(t[1], on="k")
    )
    for files in [False, True]:
        var t0 = f[0].copy() if files else t[0].lazy()
        var t1 = f[1].copy() if files else t[1].lazy()
        var t2 = f[2].copy() if files else t[2].lazy()
        _check(
            t0.join(t2, left_on=["a"], right_on=["k"]).join(t1, on="k"),
            eager,
            expected,
        )


def test_a_join_on_a_name_the_suffix_renamed_reads_the_left_column() raises:
    var t = _tables()
    var f = _sources(t, "suffix")
    var expected = _expected([0, 5, 10, 15, 20], True, False, False)
    var eager = (
        t[0].join(t[3], left_on=["a"], right_on=["b"]).join(t[1], on="k")
    )
    for files in [False, True]:
        var t0 = f[0].copy() if files else t[0].lazy()
        var t1 = f[1].copy() if files else t[1].lazy()
        var t2s = f[3].copy() if files else t[3].lazy()
        _check(
            t0.join(t2s, left_on=["a"], right_on=["b"]).join(t1, on="k"),
            eager,
            expected,
        )


def test_three_joins_on_a_dropped_right_keys_name() raises:
    var t = _tables()
    var f = _sources(t, "three")
    var expected = _expected([0, 10, 20], False, True, False)
    var eager = (
        t[0]
        .join(t[2], left_on=["a"], right_on=["k"])
        .join(t[1], on="k")
        .join(t[4], on="k")
    )
    for files in [False, True]:
        var t0 = f[0].copy() if files else t[0].lazy()
        var t1 = f[1].copy() if files else t[1].lazy()
        var t2 = f[2].copy() if files else t[2].lazy()
        var t3 = f[4].copy() if files else t[4].lazy()
        _check(
            t0.join(t2, left_on=["a"], right_on=["k"])
            .join(t1, on="k")
            .join(t3, on="k"),
            eager,
            expected,
        )


def test_a_shared_name_matched_to_another_name_keeps_its_rows() raises:
    # t0 and t1 share `k`, joined on it; `k` then matches t4's `y`.
    var t = _tables()
    var f = _sources(t, "other")
    var expected = _expected([0, 10, 15], False, False, True)
    var eager = (
        t[0].join(t[1], on="k").join(t[5], left_on=["k"], right_on=["y"])
    )
    for files in [False, True]:
        var t0 = f[0].copy() if files else t[0].lazy()
        var t1 = f[1].copy() if files else t[1].lazy()
        var t4 = f[5].copy() if files else t[5].lazy()
        _check(
            t0.join(t1, on="k").join(t4, left_on=["k"], right_on=["y"]),
            eager,
            expected,
        )


def test_one_row_tables_keep_the_left_key_found_by_the_fuzzer() raises:
    # #1618: UInt8 keys, one row each; Polars gives (k_uint8=12, t0c2=2).
    var t0 = DataFrame(
        [
            Series("k_uint8", Column[UInt8]([12])),
            Series("t0c2_uint8", Column[UInt8]([2])),
        ]
    )
    var t1 = DataFrame([Series("k_uint8", Column[UInt8]([12]))])
    var t2 = DataFrame([Series("k_uint8", Column[UInt8]([2]))])
    var expected = t0.copy()
    var eager = t0.join(t2, left_on=["t0c2_uint8"], right_on=["k_uint8"]).join(
        t1, on="k_uint8"
    )
    var lazy = (
        t0.lazy()
        .join(t2.lazy(), left_on=["t0c2_uint8"], right_on=["k_uint8"])
        .join(t1.lazy(), on="k_uint8")
    )
    _check(lazy, eager, expected)


def test_a_shared_name_matched_to_another_name_from_its_probe_side() raises:
    # t0 and t1 share `c`, joined on it; `c` then matches t2's `y`. The
    # small t0 joins the larger t2 first, as its build side, so t2's `y`
    # stays and t0's `c` goes; t1's `c` must still be read as `c`.
    var c0 = List[Int64]()
    var p = List[Int64]()
    for i in range(10):
        c0.append(Int64(i))
        p.append(Int64(i * 3))
    var c1 = List[Int64]()
    var v = List[Int64]()
    for i in range(20_000):
        c1.append(Int64(i % 10_000))
        v.append(Int64(i))
    var y = List[Int64]()
    var q = List[Int64]()
    for i in range(5000):
        y.append(Int64(i))
        q.append(Int64(i + 7))
    var t: List[DataFrame] = [
        DataFrame([_ints("c", c0), _ints("p", p)]),
        DataFrame([_ints("c", c1), _ints("v", v)]),
        DataFrame([_ints("y", y), _ints("q", q)]),
    ]
    var f = _sources(t, "probe")
    var keys = List[Int64]()
    var ps = List[Int64]()
    var vs = List[Int64]()
    var qs = List[Int64]()
    for i in range(10):
        for row in [i, i + 10_000]:
            keys.append(Int64(i))
            ps.append(Int64(i * 3))
            vs.append(Int64(row))
            qs.append(Int64(i + 7))
    var expected = DataFrame(
        [_ints("c", keys), _ints("p", ps), _ints("v", vs), _ints("q", qs)]
    )
    var eager = (
        t[0].join(t[1], on="c").join(t[2], left_on=["c"], right_on=["y"])
    )
    for files in [False, True]:
        var t0 = f[0].copy() if files else t[0].lazy()
        var t1 = f[1].copy() if files else t[1].lazy()
        var t2 = f[2].copy() if files else t[2].lazy()
        _check(
            t0.join(t1, on="c").join(t2, left_on=["c"], right_on=["y"]),
            eager,
            expected,
        )
