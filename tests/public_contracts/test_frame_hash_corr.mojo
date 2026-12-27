"""DataFrame.hash_rows and the correlation matrix DataFrame.corr (#1686):
empty frames, nulls, chunked inputs and the errors, with pandas' answers
for the matrix."""
# contract-group: table.frame_ops
from std.math import isnan
from std.testing import assert_almost_equal, assert_equal, assert_raises
from std.testing import assert_true
from dataframe import Column, DataFrame, DataType, Expr, Series, as_struct
from dataframe import col
from dataframe import concat
from tests.support.coverage_generators import chunk_layout, offset_layout


def _ints(name: String, values: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](values.copy()))


def _nullable_ints(
    name: String, values: List[Int64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Int64](values.copy(), valid.copy()))


def _floats(name: String, values: List[Float64]) raises -> Series:
    return Series(name, Column[Float64](values.copy()))


def _strings(name: String, values: List[String]) raises -> Series:
    return Series(name, Column[String](values.copy()))


# hash_rows
# ===----------------------------------------------------------------------=== #


def test_hash_rows_equal_rows_hash_equal() raises:
    var frame = DataFrame(
        [
            _nullable_ints(
                "a", [1, 2, 1, 0, 0], [True, True, True, False, False]
            ),
            _strings("s", ["x", "y", "x", "z", "z"]),
        ]
    )
    var hashes = frame.hash_rows()
    assert_equal(hashes.name(), "")
    assert_true(hashes.dtype() == DataType.UINT64)
    assert_equal(len(hashes), 5)
    assert_equal(hashes.null_count(), 0)
    assert_true(hashes.get(0) == hashes.get(2))
    assert_true(hashes.get(3) == hashes.get(4))
    assert_true(not (hashes.get(0) == hashes.get(1)))
    assert_true(not (hashes.get(0) == hashes.get(3)))
    # The same as hashing a struct of every column.
    var packed = frame.select(as_struct([col("a"), col("s")]).hash(7))
    var seeded = frame.hash_rows(seed=7)
    for i in range(5):
        assert_true(seeded.get(i) == packed.item(i, "a"))
    assert_true(not (seeded.get(0) == hashes.get(0)))


def test_hash_rows_chunked_and_empty() raises:
    var one = DataFrame([_ints("a", [1, 2]), _strings("s", ["x", "y"])])
    var two = DataFrame([_ints("a", [1]), _strings("s", ["x"])])
    var hashes = concat([one.copy(), two^]).hash_rows()
    assert_equal(len(hashes), 3)
    assert_true(hashes.get(0) == hashes.get(2))
    assert_true(hashes.get(0) == one.hash_rows().get(0))
    assert_equal(len(one.clear().hash_rows()), 0)
    with assert_raises(contains="at least one column"):
        _ = DataFrame(List[Series]()).hash_rows()


def test_hash_rows_values_do_not_depend_on_layout() raises:
    # Strings shorter and longer than a hash word, a null in each column,
    # NaN and both zeros. The values are those of the release that hashed
    # every row's stored key bytes: eager and lazy, contiguous, offset and
    # chunked columns all give them.
    var nan = Float64(0) / Float64(0)
    var frame = DataFrame(
        [
            _nullable_ints(
                "a", [1, 2, 1, 0, -5, 2], [True, True, True, False, True, True]
            ),
            _strings(
                "s",
                ["x", "", "x", "longer than eight bytes", "exactly8", ""],
            ),
            Series(
                "f",
                Column[Float64](
                    [0.0, -0.0, nan, 1.5, 2.5, 0.0],
                    [True, True, True, True, False, True],
                ),
            ),
        ]
    )
    var recorded: List[UInt64] = [
        UInt64(3809332212930673791),
        UInt64(18337211379887186764),
        UInt64(3004642530290611463),
        UInt64(7613214004805188341),
        UInt64(14947749742087654922),
        UInt64(18337211379887186764),
    ]
    var fields: List[Expr] = [col("a"), col("s"), col("f")]
    for source in [frame.copy(), offset_layout(frame), chunk_layout(frame)]:
        var eager = source.hash_rows(seed=7)
        var lazy = (
            source.lazy()
            .select_exprs([as_struct(fields).hash(7).alias("h")])
            .collect(batch_size=4)
            .column("h")
        )
        assert_equal(len(eager), 6)
        assert_equal(len(lazy), 6)
        for i in range(6):
            assert_equal(eager.get(i).numeric[DType.uint64](), recorded[i])
            assert_equal(lazy.get(i).numeric[DType.uint64](), recorded[i])
    # Rows 1 and 5 are equal (-0.0 is 0.0); no other pair is.
    assert_equal(recorded[1], recorded[5])
    assert_true(recorded[0] != recorded[2])


# corr
# ===----------------------------------------------------------------------=== #


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            _floats("x", [1.0, 2.0, 3.0, 4.0, 5.0]),
            _nullable_ints(
                "y", [2, 1, 4, 0, 3], [True, True, True, False, True]
            ),
            _ints("z", [1, 1, 1, 1, 1]),
        ]
    )


def test_corr_matrix_pairwise_complete() raises:
    # pandas: DataFrame.corr() of the same data.
    var matrix = _frame().corr()
    assert_equal(matrix.columns(), ["x", "y", "z"])
    assert_equal(matrix.height(), 3)
    assert_almost_equal(matrix.item(0, "x").float64(), 1.0)
    assert_almost_equal(matrix.item(1, "x").float64(), 0.5291502622129182)
    assert_almost_equal(matrix.item(0, "y").float64(), 0.5291502622129182)
    assert_almost_equal(matrix.item(1, "y").float64(), 1.0)
    for i in range(3):
        assert_true(isnan(matrix.item(i, "z").float64()))
        assert_true(isnan(matrix.item(2, matrix.columns()[i]).float64()))


def test_corr_spearman_and_label() raises:
    # pandas: DataFrame.corr(method="spearman")
    var matrix = _frame().corr(label="column", method="spearman")
    assert_equal(matrix.columns(), ["column", "x", "y", "z"])
    assert_equal(matrix.item(1, "column").string(), "y")
    assert_almost_equal(matrix.item(1, "x").float64(), 0.6)
    assert_almost_equal(matrix.item(0, "y").float64(), 0.6)


def test_corr_chunked_matches_whole() raises:
    var whole = _frame()
    var chunked = concat([whole.head(2), whole.slice(2)])
    var a = whole.corr()
    var b = chunked.corr()
    assert_almost_equal(a.item(1, "x").float64(), b.item(1, "x").float64())


def test_corr_empty_and_errors() raises:
    var empty = _frame().clear().corr()
    assert_equal(empty.height(), 3)
    assert_true(isnan(empty.item(0, "x").float64()))
    assert_equal(DataFrame(List[Series]()).corr().width(), 0)
    with assert_raises(contains="corr: column s is"):
        _ = DataFrame([_ints("a", [1]), _strings("s", ["x"])]).corr()
    with assert_raises(contains="method must be"):
        _ = _frame().corr(method="kendall")
    with assert_raises(contains="label collides"):
        _ = _frame().corr(label="x")


def _ranked_frame() raises -> DataFrame:
    """Ties, -0.0 beside 0.0, two columns null in the same rows (b, d),
    one null in others (c), two with no nulls and one constant."""
    var shared: List[Bool] = [
        True,
        True,
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    return DataFrame(
        [
            _floats("a", [3.0, 1.0, 2.0, 2.0, 5.0, 4.0, 4.0, 0.0, 7.0, 6.0]),
            _nullable_ints("b", [1, 2, 0, 2, 3, 3, 0, 5, 4, 0], shared),
            Series(
                "c",
                Column[Float64](
                    [0.0, 9.5, 1.5, 1.5, 0.0, 2.0, 8.0, 8.0, -0.0, 0.0],
                    [
                        False,
                        True,
                        True,
                        True,
                        False,
                        True,
                        True,
                        True,
                        True,
                        True,
                    ],
                ),
            ),
            _nullable_ints("d", [5, 4, 0, 4, 1, 1, 0, 0, 2, 9], shared),
            _floats("e", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        ]
    )


def test_corr_spearman_ties_and_null_patterns() raises:
    # pandas 3.1.1: DataFrame.corr(method="spearman"); Polars 2.1.0 gives
    # the same for pl.corr(x, y, method="spearman") after dropping each
    # pair's null rows.
    var expected: List[List[Float64]] = [
        [1.0, -0.12049067317796996, -0.7178049194865026, 0.24098134635593993],
        [-0.12049067317796996, 1.0, 0.23529411764705882, -0.926829268292683],
        [-0.7178049194865026, 0.23529411764705882, 1.0, -0.38235294117647056],
        [0.24098134635593993, -0.926829268292683, -0.38235294117647056, 1.0],
    ]
    var whole = _ranked_frame()
    var names = ["a", "b", "c", "d"]
    for frame in [
        whole.copy(),
        concat([whole.head(3), whole.slice(3, 4), whole.slice(7)]),
    ]:
        var matrix = frame.corr(method="spearman")
        assert_equal(matrix.columns(), ["a", "b", "c", "d", "e"])
        assert_equal(matrix.height(), 5)
        for i in range(4):
            for j in range(4):
                assert_almost_equal(
                    matrix.item(i, names[j]).float64(), expected[i][j]
                )
            # A column against itself is exactly 1.
            assert_equal(matrix.item(i, names[i]).float64(), 1.0)
            # A constant column has no rank order: NaN, its diagonal too.
            assert_true(isnan(matrix.item(i, "e").float64()))
            assert_true(isnan(matrix.item(4, names[i]).float64()))
        assert_true(isnan(matrix.item(4, "e").float64()))


def test_corr_spearman_nan_counts_only_in_shared_rows() raises:
    var nan = Float64(0) / Float64(0)
    var frame = DataFrame(
        [
            _floats("x", [1.0, nan, 3.0, 2.0, 5.0]),
            # Null in the NaN's row: the pair never reads it.
            _nullable_ints(
                "y", [5, 0, 3, 4, 1], [True, False, True, True, True]
            ),
            _ints("z", [1, 2, 3, 4, 5]),
        ]
    )
    var matrix = frame.corr(method="spearman")
    assert_true(isnan(matrix.item(0, "x").float64()))
    assert_true(isnan(matrix.item(2, "x").float64()))
    assert_true(isnan(matrix.item(0, "z").float64()))
    # x on y's rows is 1, 3, 2, 5 against 5, 3, 4, 1.
    assert_equal(matrix.item(1, "x").float64(), -1.0)
    assert_equal(matrix.item(0, "y").float64(), -1.0)
    # y against z on y's rows: ranks 4, 2, 3, 1 against 1, 2, 3, 4.
    assert_almost_equal(matrix.item(1, "z").float64(), -0.8)
    assert_equal(matrix.item(2, "z").float64(), 1.0)


def test_corr_spearman_too_few_rows() raises:
    # One shared row, and none: no rank order to correlate.
    var frame = DataFrame(
        [
            _nullable_ints("p", [1, 2, 3], [True, True, False]),
            _nullable_ints("q", [4, 5, 6], [False, True, True]),
            _nullable_ints("r", [7, 8, 9], [True, False, False]),
        ]
    )
    var matrix = frame.corr(method="spearman")
    assert_equal(matrix.item(0, "p").float64(), 1.0)
    assert_true(isnan(matrix.item(1, "p").float64()))
    assert_true(isnan(matrix.item(2, "p").float64()))
    assert_true(isnan(matrix.item(2, "q").float64()))
    assert_true(isnan(matrix.item(2, "r").float64()))
    var empty = frame.clear().corr(method="spearman")
    assert_equal(empty.height(), 3)
    assert_true(isnan(empty.item(0, "p").float64()))
