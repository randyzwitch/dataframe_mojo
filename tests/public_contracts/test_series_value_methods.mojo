"""Series bit operations, hash, entropy, nan_max/nan_min and approx_quantile
equal the matching expression over the same column."""
# contract-group: series.value_methods
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    AnyValue,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
)
from tests.support.coverage_compare import assert_frame


def _ints() raises -> Series:
    return Series(
        "i",
        Column[Int64](
            [12, -1, 5, 0, 7, 255], [True, True, True, False, True, True]
        ),
    )


def _floats() raises -> Series:
    var nan = Float64(0) / Float64(0)
    return Series("f", Column[Float64]([0.5, 2.0, nan, 1.0, 0.25]))


def _same(got: Series, expr: Expr, source: Series) raises:
    var frame = DataFrame([source.copy()])
    var expected = frame.select_exprs([expr.alias(source.name())])
    assert_frame(DataFrame([got.copy()]), expected)


def test_series_bit_operations_match_expressions() raises:
    var s = _ints()
    var other = Series("j", Column[Int64]([10, 3, 1, 4, 0, 15]))
    _same(s & 6, col("i") & 6, s)
    _same(s | 1, col("i") | 1, s)
    _same(s ^ 3, col("i") ^ 3, s)
    _same(s << 2, col("i") << 2, s)
    _same(s >> 1, col("i") >> 1, s)
    _same(s.shift_left(3), col("i").shift_left(3), s)
    _same(s.shift_right(2), col("i").shift_right(2), s)
    _same(s.bitwise_count_ones(), col("i").bitwise_count_ones(), s)
    _same(s.bitwise_count_zeros(), col("i").bitwise_count_zeros(), s)
    _same(s.bitwise_leading_zeros(), col("i").bitwise_leading_zeros(), s)
    _same(s.bitwise_trailing_zeros(), col("i").bitwise_trailing_zeros(), s)
    _same(s.bitwise_leading_ones(), col("i").bitwise_leading_ones(), s)
    _same(s.bitwise_trailing_ones(), col("i").bitwise_trailing_ones(), s)
    # Series operands pair rows by position.
    var paired = s & other
    assert_equal(paired.dtype(), DataType.INT64)
    assert_equal(paired.get(0).int64(), 12 & 10)
    assert_true(paired.get(3).is_null())
    assert_equal((s << other.rename("k")).get(2).int64(), 5 << 1)
    assert_equal((s >> other).get(0).int64(), 0)
    with assert_raises():
        _ = s & Series("j", Column[Int64]([1, 2]))
    # Mixing Bool and integers raises.
    with assert_raises():
        _ = s & Series(
            "b", Column[Bool]([True, False, True, True, False, True])
        )


def test_series_bitwise_reductions() raises:
    var s = _ints()
    assert_equal(s.bitwise_and().int64(), Int64(12 & -1 & 5 & 7 & 255))
    assert_equal(s.bitwise_or().int64(), Int64(12 | -1 | 5 | 7 | 255))
    assert_equal(s.bitwise_xor().int64(), Int64(12 ^ -1 ^ 5 ^ 7 ^ 255))
    var empty = Series("e", Column[Int64](List[Int64]()))
    assert_true(empty.bitwise_and().is_null())


def test_series_hash_and_value_reductions() raises:
    var s = _ints()
    _same(s.hash(), col("i").hash(), s)
    _same(s.hash(7), col("i").hash(7), s)
    assert_equal(s.hash(1).dtype(), DataType.UINT64)
    var f = _floats()
    assert_true(f.nan_max().float64() != f.nan_max().float64())
    assert_true(f.nan_min().float64() != f.nan_min().float64())
    var plain = Series("p", Column[Float64]([0.5, 2.0, 1.0]))
    assert_equal(plain.nan_max().float64(), 2.0)
    assert_equal(plain.nan_min().float64(), 0.5)
    var frame = DataFrame([plain.copy()])
    var expected = frame.select_exprs(
        [col("p").entropy(base=2.0).alias("p")]
    ).item()
    assert_equal(plain.entropy(base=2.0).float64(), expected.float64())
    assert_equal(
        plain.entropy(normalize=False).float64(),
        frame.select_exprs([col("p").entropy(normalize=False).alias("p")])
        .item()
        .float64(),
    )
    var many = List[Int64]()
    for i in range(1001):
        many.append(Int64(i))
    var ints = Series("n", Column[Int64](many^))
    var median = ints.approx_quantile(0.5).int64()
    # Within the documented rank bound (1.6% of the count at the median).
    assert_true(median >= 484 and median <= 516)
    assert_equal(ints.approx_quantile(0.0).int64(), 0)
