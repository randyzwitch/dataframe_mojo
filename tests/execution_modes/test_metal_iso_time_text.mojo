# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import DataFrame, DataType, Series, StringColumn, col
from dataframe_metal.text_integer import execute_text_integer, plan_text_integer


# requires: metal
def test_metal_iso_time_strings_fraction_null_and_lenient() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "text",
                StringColumn(
                    [
                        "23:59",
                        "01:02:03",
                        "12:34:56.1",
                        "12:34:56.123456789",
                        "24:00",
                        "12:34Z",
                        "12:34:56.",
                        "00:00",
                    ],
                    [True, True, True, True, True, True, True, False],
                ),
            )
        ]
    )
    var query = frame.lazy().select(
        col("text").str().strptime("time", "", False).alias("clock")
    )
    assert_true(Bool(plan_text_integer(query)))
    var actual = execute_text_integer(query)[0].copy()
    var physical = actual.column("clock").with_dtype(DataType.INT64).int64()
    assert_equal(physical.value(0), Int64(86340000000000))
    assert_equal(physical.value(1), Int64(3723000000000))
    assert_equal(physical.value(2), Int64(45296100000000))
    assert_equal(physical.value(3), Int64(45296123456789))
    assert_true(actual.item(4, "clock").is_null())
    assert_true(actual.item(5, "clock").is_null())
    assert_true(actual.item(6, "clock").is_null())
    assert_true(actual.item(7, "clock").is_null())
    assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_iso_time_strict_ranges_and_format_fallback() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var invalid = (
        DataFrame([Series("text", StringColumn(["24:00"]))])
        .lazy()
        .select(col("text").str().to_time())
    )
    assert_true(Bool(plan_text_integer(invalid)))
    with assert_raises(contains="time of day out of range"):
        _ = execute_text_integer(invalid)
    var zoned = (
        DataFrame([Series("text", StringColumn(["12:34Z"]))])
        .lazy()
        .select(col("text").str().to_time())
    )
    with assert_raises(contains="unexpected trailing text"):
        _ = execute_text_integer(zoned)
    var custom = (
        DataFrame([Series("text", StringColumn(["12:34"]))])
        .lazy()
        .select(col("text").str().strptime("time", "%H:%M"))
    )
    assert_true(not Bool(plan_text_integer(custom)))
