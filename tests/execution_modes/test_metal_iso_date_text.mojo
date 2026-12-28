"""ISO dates retain proleptic Gregorian years, strict errors and nulls."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import DataFrame, DataType, Series, StringColumn, col
from dataframe_metal.text_integer import execute_text_integer, plan_text_integer
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_iso_date_leap_days_nulls_signed_and_expanded_years() raises:
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    [
                        "ignored",
                        "1970-01-01",
                        "2000-02-29",
                        "1900-02-29",
                        "-0400-02-29",
                        "0000-01-01",
                        "+2020-01-01",
                        "10000-01-01",
                        "-999999-01-01",
                        "999999-12-31",
                        "1000000-01-01",
                        "２０２５-01-01",
                        "",
                        "bad",
                        "2020-20-01",
                        "2000-01-00",
                        "2001-01-01",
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
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                    ],
                ),
            ).slice(1, 16)
        ]
    )
    var query = frame.lazy().select(
        col("s").str().strptime(DataType.DATE, "", False).alias("day")
    )
    assert_true(plan_text_integer(query).value().date)
    query._plan._device_memory_limit = 65
    var actual = execute_text_integer(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    var days = actual.column("day").with_dtype(DataType.INT64)
    assert_equal(days.int64().value(0), Int64(0))
    assert_equal(days.int64().value(1), Int64(11016))
    assert_true(days.get(2).is_null())
    assert_true(days.get(15).is_null())
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(actual))
    assert_true(
        routed[1].item(routed[1].height() - 1, "result_device").string()
        == "metal"
    )


# requires: metal
def test_metal_iso_date_strict_format_and_memory_boundary() raises:
    var frame = DataFrame(
        [Series("s", StringColumn(["2023-02-29", "2024-02-29"]))]
    )
    var query = frame.lazy().select(col("s").str().to_date())
    with assert_raises(contains="day out of range"):
        _ = execute_text_integer(query)
    with assert_raises(contains="day out of range"):
        _ = query.collect(accelerator=require_metal())
    query._plan._device_memory_limit = 47
    with assert_raises(contains="budget"):
        _ = execute_text_integer(query)
    assert_false(
        Bool(
            plan_text_integer(
                frame.lazy().select(col("s").str().to_date("%Y-%m-%d"))
            )
        )
    )
