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
