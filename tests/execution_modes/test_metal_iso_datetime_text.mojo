# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import DataFrame, DataType, Series, StringColumn, col
from dataframe_metal.text_integer import execute_text_integer, plan_text_integer


# requires: metal
def test_metal_iso_datetime_us_date_time_fraction_and_lenient() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "text",
                StringColumn(
                    [
                        "1970-01-01",
                        "2000-02-29T12:34:56.123456789",
                        "2024-02-29 00:00",
                        "2023-02-29",
                        "2022-01-01T01:02:03.1",
                    ],
                    [True, True, True, True, False],
                ),
            )
        ]
    )
    var query = frame.lazy().select(
        col("text").str().strptime("datetime[us]", "", False).alias("timestamp")
    )
    assert_true(Bool(plan_text_integer(query)))
    var actual = execute_text_integer(query)[0].copy()
    var physical = actual.column("timestamp").with_dtype(DataType.INT64).int64()
    assert_equal(physical.value(0), Int64(0))
    assert_true(actual.item(3, "timestamp").is_null())
    assert_true(actual.item(4, "timestamp").is_null())
    assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_iso_datetime_offsets_expanded_years_and_endpoints() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "text",
                StringColumn(
                    [
                        "-290308-12-21T19:59:05.224192",
                        "294247-01-10T04:00:54.775807",
                        "-290308-12-21T19:59:05.224191",
                        "294247-01-10T04:00:54.775808",
                        "-290308-12-21T19:59:05.224192+00:01",
                        "294247-01-10T04:00:54.775807-01",
                        "2020-01-01T12:34:56+01:00",
                        "2020-01-01T12:34:56Z",
                        "1969-12-31 23:59:59.999999999z",
                        "2020-01-01T12:34-0430",
                        "10000-01-01T00:00",
                        "1970-01-01T00:00+24:00",
                        "1970-01-01T00:00-09",
                        "20a0-01-01",
                        "2000x01-01",
                        "2000-01x01",
                        "0000-02-29",
                    ]
                ),
            )
        ]
    )
    var query = frame.lazy().select(
        col("text").str().strptime("datetime[us]", "", False).alias("timestamp")
    )
    var actual = execute_text_integer(query)[0].copy()
    var physical = actual.column("timestamp").with_dtype(DataType.INT64).int64()
    assert_equal(physical.value(0), Int64.min)
    assert_equal(physical.value(1), Int64.max)
    for i in range(2, 6):
        assert_true(actual.item(i, "timestamp").is_null())
    assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_iso_datetime_strict_and_format_boundaries() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([Series("text", StringColumn(["2023-02-29T12:00"]))])
    var x = col("text").str()
    var invalid = frame.lazy().select(x.to_datetime())
    assert_true(Bool(plan_text_integer(invalid)))
    with assert_raises(contains="day out of range"):
        _ = execute_text_integer(invalid)
    for expr in [
        x.to_datetime(time_zone="UTC"),
        x.to_datetime("%Y"),
    ]:
        var other = frame.lazy().select(expr)
        assert_true(not Bool(plan_text_integer(other)))


# requires: metal
def test_metal_iso_datetime_ms_ns_bounds_and_scale() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "text",
                StringColumn(
                    [
                        "1677-09-21T00:12:43.145224192Z",
                        "2262-04-11T23:47:16.854775807Z",
                        "1677-09-21T00:12:43.145224191Z",
                        "2262-04-11T23:47:16.854775808Z",
                        "1970-01-01T01:00:00.123456789+01:00",
                        "1969-12-31T23:59:59.999999999",
                        "0001-01-01",
                        "+999999-11-30",
                        "not a date",
                    ]
                ),
            )
        ]
    )
    for unit in ["ms", "us", "ns"]:
        var dtype = DataType.datetime(unit)
        var query = frame.lazy().select(
            col("text").str().strptime(dtype, "", False).alias("timestamp")
        )
        assert_true(Bool(plan_text_integer(query)))
        var actual = execute_text_integer(query)[0].copy()
        assert_true(actual.column("timestamp").dtype() == dtype)
        assert_true(actual.equals(query.collect(engine="cpu")))
        if unit == "ns":
            var values = (
                actual.column("timestamp").with_dtype(DataType.INT64).int64()
            )
            assert_equal(values.value(0), Int64.min)
            assert_equal(values.value(1), Int64.max)
            assert_true(actual.item(2, "timestamp").is_null())
            assert_true(actual.item(3, "timestamp").is_null())
        var strict = frame.lazy().select(
            col("text").str().to_datetime(unit=unit)
        )
        with assert_raises():
            _ = execute_text_integer(strict)
