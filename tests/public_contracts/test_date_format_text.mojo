"""Public Date strftime/to_string format behavior."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Series, col


def test_date_strftime_and_to_string_fixed_formats_and_nulls() raises:
    var dates = Series(
        "d",
        Column[Int64]([0, 11016, 0], [True, True, False]),
    ).with_dtype(DataType.DATE)
    var frame = DataFrame([dates^])
    var formatted = frame.select(
        col("d").dt().strftime("%Y/%m/%d").alias("label")
    )
    assert_equal(formatted.item(0, "label").string(), "1970/01/01")
    assert_equal(formatted.item(1, "label").string(), "2000/02/29")
    assert_true(formatted.item(2, "label").is_null())
    var ordinal = frame.select(
        col("d").dt().to_string("%Y-%j %u").alias("ordinal")
    )
    assert_equal(ordinal.item(0, "ordinal").string(), "1970-001 4")
    assert_equal(ordinal.item(1, "ordinal").string(), "2000-060 2")
    assert_true(ordinal.item(2, "ordinal").is_null())
