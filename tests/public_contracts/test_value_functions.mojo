"""hash, is_close, nan_max/nan_min and entropy, eager and lazy."""
# contract-group: expr.value_functions
from std.math import log
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    as_struct,
    col,
    lit,
)
from tests.support.coverage_generators import chunk_layout, offset_layout


def _floats(series: Series) raises -> List[Float64]:
    """The series as Float64 values; a null row reads as -1e300."""
    var wide = series.cast(DataType.FLOAT64).rechunk()
    ref column = wide._data[Column[Float64]]
    var out = List[Float64]()
    for i in range(len(column)):
        out.append(column._get(i) if column._valid(i) else -1e300)
    return out^


def _check_floats(
    frame: DataFrame, name: String, dtype: DataType, expected: List[Float64]
) raises:
    var column = frame.column(name)
    assert_equal(column.dtype(), dtype, name)
    var got = _floats(column)
    assert_equal(len(got), len(expected), name)
    for i in range(len(got)):
        if expected[i] != expected[i]:
            assert_true(got[i] != got[i], name + " row " + String(i))
        else:
            assert_almost_equal(
                got[i], expected[i], name + " row " + String(i), rtol=1e-12
            )


def _hashes(series: Series) raises -> List[UInt64]:
    assert_equal(series.dtype(), DataType.UINT64)
    assert_equal(series.null_count(), 0)
    ref column = series.rechunk()._data[Column[UInt64]]
    var out = List[UInt64]()
    for i in range(len(column)):
        out.append(column._get(i))
    return out^


def test_hash_equal_values_hash_equal_and_seeds_differ() raises:
    var nan = Float64(0) / Float64(0)
    var frame = DataFrame(
        [
            Series("i", Column[Int64]([1, 2, 1, 0], [True, True, True, False])),
            Series("s", Column[String](["a", "bc", "a", ""])),
            Series("f", Column[Float64]([0.0, -0.0, nan, -nan])),
            Series("b", Column[Bool]([True, False, True, True])),
        ]
    )
    var exprs: List[Expr] = [
        col("i").hash().alias("i"),
        col("i").hash(seed=7).alias("i7"),
        col("s").hash().alias("s"),
        col("f").hash().alias("f"),
        col("b").hash().alias("b"),
    ]
    for source in [frame.copy(), offset_layout(frame), chunk_layout(frame)]:
        for result in [
            source.select_exprs(exprs),
            source.lazy().select_exprs(exprs).collect(batch_size=2),
        ]:
            var i = _hashes(result.column("i"))
            assert_equal(i[0], i[2])
            assert_true(i[0] != i[1])
            assert_true(i[3] != i[0] and i[3] != i[1])
            var i7 = _hashes(result.column("i7"))
            assert_equal(i7[0], i7[2])
            assert_true(i7[0] != i[0])
            var s = _hashes(result.column("s"))
            assert_equal(s[0], s[2])
            assert_true(s[0] != s[1] and s[3] != s[0])
            var f = _hashes(result.column("f"))
            assert_equal(f[0], f[1])
            assert_equal(f[2], f[3])
            assert_true(f[0] != f[2])
            var b = _hashes(result.column("b"))
            assert_equal(b[0], b[2])
            assert_true(b[0] != b[1])
    # A struct hashes its fields together: rows 0 and 2 repeat (i, s).
    var pairs = _hashes(
        frame.select(as_struct([col("i"), col("s")]).hash().alias("h")).column(
            "h"
        )
    )
    assert_equal(pairs[0], pairs[2])
    assert_true(pairs[0] != pairs[1] and pairs[0] != pairs[3])
    # Bucketing: every row lands in one of 4 buckets, and grouping by the
    # hash keeps equal values together.
    var buckets = frame.select((col("s").hash() % 4).alias("k"))
    assert_equal(buckets.column("k").dtype(), DataType.UINT64)
    var grouped = frame.group_by("s").agg(col("i").hash().first().alias("h"))
    assert_equal(grouped.height(), 3)


def test_is_close_tolerances_infinities_and_nans() raises:
    var nan = Float64(0) / Float64(0)
    var inf = Float64(1) / Float64(0)
    var frame = DataFrame(
        [
            Series(
                "a",
                Column[Float64](
                    [1.0, nan, inf, inf, 1.0, 1e10, 0.0, -0.0],
                    [True, True, True, True, False, True, True, True],
                ),
            ),
            Series(
                "b",
                Column[Float64](
                    [1.0 + 1e-12, nan, inf, -inf, 1.0, 1e10 + 1, 1e-300, 0.0]
                ),
            ),
            Series("i", Column[Int32]([1, 2, 3, 4, 5, 6, 7, 8])),
        ]
    )
    var exprs: List[Expr] = [
        col("a").is_close(col("b")).alias("d"),
        col("a").is_close(col("b"), nans_equal=True).alias("ne"),
        col("a").is_close(col("b"), abs_tol=1.0).alias("abs"),
        col("a").is_close(col("b"), rel_tol=0.0).alias("r0"),
        col("i").is_close(3).alias("int"),
    ]
    for source in [frame.copy(), chunk_layout(frame)]:
        for result in [
            source.select_exprs(exprs),
            source.lazy().select_exprs(exprs).collect(batch_size=3),
        ]:
            _check_floats(
                result, "d", DataType.BOOL, [1, 0, 1, 0, -1e300, 1, 0, 1]
            )
            _check_floats(
                result, "ne", DataType.BOOL, [1, 1, 1, 0, -1e300, 1, 0, 1]
            )
            _check_floats(
                result, "abs", DataType.BOOL, [1, 0, 1, 0, -1e300, 1, 1, 1]
            )
            _check_floats(
                result, "r0", DataType.BOOL, [0, 0, 1, 0, -1e300, 0, 0, 1]
            )
            _check_floats(
                result, "int", DataType.BOOL, [0, 0, 1, 0, 0, 0, 0, 0]
            )
    with assert_raises(contains="abs_tol must be nonnegative"):
        _ = frame.select(col("a").is_close(col("b"), abs_tol=-1.0))
    with assert_raises(contains="rel_tol must be in"):
        _ = frame.select(col("a").is_close(col("b"), rel_tol=1.0))
    with assert_raises(contains="is_close requires numeric"):
        _ = frame.select(col("a").is_close(lit("x")))


def test_is_close_mixed_types_across_chunks() raises:
    # Float32 against Int64 and UInt8 against Float64, over more rows than
    # one block of the kernel, with nulls on both sides: the same answers
    # whole, cut into chunks at different rows per column, and as a window
    # that starts inside a bitmap byte.
    var n = 2600
    var f = List[Float32]()
    var i = List[Int64]()
    var u = List[UInt8]()
    var d = List[Float64]()
    var f_valid = List[Bool]()
    var d_valid = List[Bool]()
    var near = List[Float64]()
    var small = List[Float64]()
    var lit3 = List[Float64]()
    for row in range(n):
        var whole = row % 50
        # Float32 a quarter above the whole number on every third row.
        f.append(
            Float32(whole) + (Float32(0.25) if row % 3 == 0 else Float32(0))
        )
        i.append(Int64(whole))
        u.append(UInt8(whole))
        d.append(Float64(whole) + (1e-12 if row % 4 == 0 else 0.5))
        f_valid.append(row % 7 != 2)
        d_valid.append(row % 11 != 5)
        near.append(-1e300 if row % 7 == 2 else (0.0 if row % 3 == 0 else 1.0))
        # 1e-12 is inside the default relative tolerance except at 0.
        small.append(
            -1e300 if row % 11
            == 5 else (1.0 if row % 4 == 0 and whole != 0 else 0.0)
        )
        lit3.append(1.0 if abs(whole - 3) <= 1 else 0.0)
    var frame = DataFrame(
        [
            Series("f", Column[Float32](f^, f_valid)),
            Series("i", Column[Int64](i^)),
            Series("u", Column[UInt8](u^)),
            Series("d", Column[Float64](d^, d_valid)),
        ]
    )
    var exprs: List[Expr] = [
        col("f").is_close(col("i")).alias("near"),
        col("u").is_close(col("d")).alias("small"),
        col("u").is_close(3, abs_tol=1.0).alias("lit3"),
    ]
    for source in [frame.copy(), chunk_layout(frame), offset_layout(frame)]:
        for result in [
            source.select_exprs(exprs),
            source.select_exprs(exprs, batch_size=n),
            source.lazy().select_exprs(exprs).collect(),
            source.lazy().select_exprs(exprs).collect(batch_size=1000),
        ]:
            _check_floats(result, "near", DataType.BOOL, near)
            _check_floats(result, "small", DataType.BOOL, small)
            _check_floats(result, "lit3", DataType.BOOL, lit3)
            assert_equal(result.column("lit3").null_count(), 0)
    for result in [
        frame.clear().select_exprs(exprs),
        frame.clear().lazy().select_exprs(exprs).collect(),
    ]:
        assert_equal(result.height(), 0)
        assert_equal(result.column("near").dtype(), DataType.BOOL)


def _grouped_frame() raises -> DataFrame:
    var nan = Float64(0) / Float64(0)
    return DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 1, 2, 2, 3])),
            Series(
                "p",
                Column[Float64](
                    [1.0, 2.0, 9.0, 0.0, 3.0, 5.0],
                    [True, True, False, True, True, False],
                ),
            ),
            Series(
                "f",
                Column[Float64](
                    [1.0, nan, 0.0, 2.0, -1.0, 5.0],
                    [True, True, False, True, True, False],
                ),
            ),
            Series(
                "i",
                Column[Int32](
                    [1, 2, 0, 0, 3, 0], [True, True, False, True, True, False]
                ),
            ),
        ]
    )


def _reductions() -> List[Expr]:
    return [
        col("p").entropy().alias("e"),
        col("p").entropy(base=2.0, normalize=False).alias("e2"),
        col("i").entropy().alias("ei"),
        col("f").nan_max().alias("nmax"),
        col("f").nan_min().alias("nmin"),
        col("i").nan_max().alias("imax"),
    ]


def test_entropy_and_nan_extremes_select_agg_and_over() raises:
    var nan = Float64(0) / Float64(0)
    var frame = _grouped_frame()
    # Group 1: [1, 2] -> p = [1/3, 2/3]; group 2: [0, 3] -> one value.
    var h1 = -(1.0 / 3.0 * log(1.0 / 3.0) + 2.0 / 3.0 * log(2.0 / 3.0))
    var raw2 = -(3.0 * log(3.0)) / log(2.0)
    var raw1 = -(2.0 * log(2.0)) / log(2.0)
    for source in [frame.copy(), offset_layout(frame), chunk_layout(frame)]:
        for result in [
            source.group_by("g").agg(_reductions()).sort("g"),
            source.lazy()
            .group_by("g")
            .agg(_reductions())
            .sort("g")
            .collect(batch_size=2),
        ]:
            _check_floats(result, "e", DataType.FLOAT64, [h1, 0.0, 0.0])
            _check_floats(result, "e2", DataType.FLOAT64, [raw1, raw2, 0.0])
            _check_floats(result, "ei", DataType.FLOAT64, [h1, 0.0, 0.0])
            _check_floats(result, "nmax", DataType.FLOAT64, [nan, 2.0, -1e300])
            _check_floats(result, "nmin", DataType.FLOAT64, [nan, -1.0, -1e300])
            _check_floats(result, "imax", DataType.INT32, [2, 3, -1e300])
        # Whole column: [1, 2, 0, 3] -> p = [1/6, 2/6, 3/6].
        var whole = -(
            1.0 / 6.0 * log(1.0 / 6.0)
            + 2.0 / 6.0 * log(2.0 / 6.0)
            + 3.0 / 6.0 * log(3.0 / 6.0)
        )
        for result in [
            source.select_exprs(_reductions()),
            source.lazy().select_exprs(_reductions()).collect(batch_size=2),
        ]:
            _check_floats(result, "e", DataType.FLOAT64, [whole])
            _check_floats(result, "nmax", DataType.FLOAT64, [nan])
            _check_floats(result, "imax", DataType.INT32, [3])
        var window = (
            source.lazy()
            .select(col("p").entropy().over("g").alias("w"))
            .collect(batch_size=2)
        )
        _check_floats(window, "w", DataType.FLOAT64, [h1, h1, h1, 0, 0, 0])
        _check_floats(
            source.select(col("f").nan_min().over("g").alias("w")),
            "w",
            DataType.FLOAT64,
            [nan, nan, nan, -1.0, -1.0, -1e300],
        )
    var single = DataFrame(
        [Series("x", Column[Float32]([0.25, 0.25, 0.5]))]
    ).select_exprs(
        [col("x").entropy(base=2.0).alias("e"), col("x").nan_max().alias("m")]
    )
    _check_floats(single, "e", DataType.FLOAT32, [1.5])
    _check_floats(single, "m", DataType.FLOAT32, [0.5])
    var negative = DataFrame([Series("x", Column[Float64]([-1.0, 2.0]))])
    _check_floats(
        negative.select(col("x").entropy().alias("e")),
        "e",
        DataType.FLOAT64,
        [nan],
    )
    with assert_raises(contains="entropy requires a numeric"):
        _ = DataFrame([Series("s", Column[String](["a"]))]).select(
            col("s").entropy()
        )


def test_value_reductions_merge_across_workers() raises:
    var values = List[Float64]()
    var groups = List[Int64]()
    for row in range(30000):
        values.append(Float64((row * 7919) % 1000 + 1))
        groups.append(Int64(row % 5))
    var frame = DataFrame(
        [
            Series("g", Column[Int64](groups^)),
            Series("x", Column[Float64](values^)),
        ]
    )
    var exprs: List[Expr] = [
        col("x").entropy().alias("e"),
        col("x").nan_max().alias("m"),
    ]
    var lazy = (
        frame.lazy().group_by("g").agg(exprs).sort("g").collect(batch_size=777)
    )
    var eager = frame.group_by("g").agg(exprs).sort("g")
    for name in ["e", "m"]:
        var a = _floats(lazy.column(name))
        var b = _floats(eager.column(name))
        for k in range(5):
            assert_almost_equal(a[k], b[k], rtol=1e-12)


def test_entropy_of_one_value_is_exactly_zero() raises:
    """A group's one nonzero value is its whole total, whose share is 1."""
    var keys = List[Int64]()
    var values = List[Float64]()
    for g in range(200):
        for value in [0.0, Float64(g) * 3.7 + 1, 0.0]:
            keys.append(Int64(g))
            values.append(value)
    var frame = DataFrame(
        [
            Series("g", Column[Int64](keys^)),
            Series("x", Column[Float64](values^)),
        ]
    )
    var grouped = (
        frame.lazy()
        .group_by(["g"])
        .agg([col("x").entropy().alias("h")])
        .collect()
    )
    assert_equal(grouped.height(), 200)
    for row in range(200):
        assert_equal(grouped.item(row, "h").float64(), 0)
    var one = frame.head(3).select_exprs([col("x").entropy().alias("h")])
    assert_equal(one.item(0, "h").float64(), 0)
