"""Bare and typed scalar literals cast to every target family, eager and lazy.
Expected values were checked against DuckDB and Polars."""
# contract-group: types.cast
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Expr, Series, col, lit, null


def _frame() raises -> DataFrame:
    return DataFrame([Series("i", Column[Int64]([1, 2]))])


def _both(expression: Expr) raises -> List[Series]:
    """The expression's column from an eager and a lazy select."""
    var frame = _frame()
    var eager = frame.select(expression.alias("x"))
    var lazy = frame.lazy().select(expression.alias("x")).collect()
    return [eager["x"].copy(), lazy["x"].copy()]


def _expect(expression: Expr, dtype: DataType, text: String) raises:
    for result in _both(expression):
        assert_true(result.dtype() == dtype, result.dtype().name())
        # A lone literal is one row, as in Polars.
        assert_true(len(result) >= 1)
        for row in range(len(result)):
            assert_equal(String(result.get(row)), text)


def test_bare_integer_lit_is_int64() raises:
    _expect(lit(15), DataType.INT64, "15")
    _expect(lit(UInt(7)), DataType.UINT64, "7")
    for result in _both(col("i") + lit(-3)):
        assert_true(result.dtype() == DataType.INT64)
        assert_equal(String(result.get(0)), "-2")
        assert_equal(String(result.get(1)), "-1")


def test_bare_integer_lit_casts_to_every_scalar_family() raises:
    # DuckDB: 15::DECIMAL(4,1) = 15.0, 15::HUGEINT = 15, 15::BOOLEAN = true;
    # Polars: lit(15).cast(Date) = 1970-01-16, to Duration(ms) = 15 ms.
    _expect(
        lit(15).cast(DataType.decimal(4, 1)), DataType.decimal(4, 1), "15.0"
    )
    _expect(
        lit(15).cast(DataType.decimal(9, 2, 32)),
        DataType.decimal(9, 2, 32),
        "15.00",
    )
    _expect(
        lit(15).cast(DataType.decimal(18, 2, 64)),
        DataType.decimal(18, 2, 64),
        "15.00",
    )
    _expect(lit(15).cast(DataType.INT128), DataType.INT128, "15")
    _expect(lit(15).cast(DataType.FLOAT16), DataType.FLOAT16, "15.0")
    _expect(lit(15).cast(DataType.FLOAT32), DataType.FLOAT32, "15.0")
    _expect(lit(15).cast(DataType.INT8), DataType.INT8, "15")
    _expect(lit(15).cast(DataType.UINT64), DataType.UINT64, "15")
    _expect(lit(15).cast(DataType.BOOL), DataType.BOOL, "true")
    _expect(lit(15).cast(DataType.STRING), DataType.STRING, "15")
    _expect(lit(15).cast(DataType.DATE), DataType.DATE, "1970-01-16")
    _expect(
        lit(15).cast(DataType.datetime("us")),
        DataType.datetime("us"),
        "1970-01-01 00:00:00.000015",
    )
    _expect(
        lit(15).cast(DataType.duration("ms")),
        DataType.duration("ms"),
        "0.015s",
    )
    _expect(lit(15).cast(DataType.TIME), DataType.TIME, "00:00:00.000000015")


def test_bare_integer_lit_matches_untyped_and_int64_literals() raises:
    var target = DataType.decimal(4, 1)
    for expression in [
        lit(15).cast(target),
        Expr(15).cast(target),
        lit(Int64(15)).cast(target),
    ]:
        _expect(expression, target, "15.0")


def test_bare_integer_decimal_cast_beside_a_column() raises:
    # DuckDB: i + 15::DECIMAL(4,1) over BIGINT 1, 2 gives 16.0, 17.0.
    var expression = col("i") + lit(15).cast(DataType.decimal(4, 1))
    for result in _both(expression):
        assert_true(result.dtype().is_decimal())
        assert_equal(result.dtype().scale(), 1)
        assert_equal(String(result.get(0)), "16.0")
        assert_equal(String(result.get(1)), "17.0")


def test_bare_integer_casts_keep_the_cast_errors() raises:
    var frame = _frame()
    # DuckDB: 1000::DECIMAL(4,1) is a conversion error.
    with assert_raises():
        _ = frame.select(lit(1000).cast(DataType.decimal(4, 1)).alias("x"))
    with assert_raises():
        _ = (
            frame.lazy()
            .select(lit(1000).cast(DataType.decimal(4, 1)).alias("x"))
            .collect()
        )
    # Polars: an integer does not cast to an enum.
    var enum_type = DataType.enum(["a", "b"])
    with assert_raises(contains="categories"):
        _ = frame.select(lit(15).cast(enum_type).alias("x"))
    with assert_raises(contains="categories"):
        _ = frame.lazy().select(lit(15).cast(enum_type).alias("x")).collect()
    with assert_raises(contains="lists and arrays"):
        _ = frame.select(lit(15).cast(DataType.list(DataType.INT64)))


def test_null_literal_casts_to_temporal_and_nested_types() raises:
    # DuckDB NULL::DATE, NULL::BIGINT[2], ... and Polars
    # lit(None).cast(...) are typed nulls.
    for target in [
        DataType.DATE,
        DataType.datetime("us"),
        DataType.duration("ms"),
        DataType.TIME,
        DataType.list(DataType.INT64),
        DataType.array(DataType.INT64, 2),
        DataType.decimal(4, 1),
        DataType.enum(["a", "b"]),
    ]:
        for result in _both(null(DataType.NULL).cast(target)):
            assert_true(result.dtype() == target, result.dtype().name())
            assert_true(len(result) >= 1)
            for row in range(len(result)):
                assert_true(result.get(row).is_null())
