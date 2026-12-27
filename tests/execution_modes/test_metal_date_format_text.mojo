# contract-group: execution.backends
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.time.calendar import days_from_civil
from dataframe_metal.date_format import execute_date_format, plan_date_format


# requires: metal
def test_metal_date_format_fixed_direct_gpu_patterns_slices_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var days = Series(
        "d",
        Column[Int64](
            [
                0,
                days_from_civil(0, 1, 1),
                days_from_civil(2000, 2, 29),
                days_from_civil(9999, 12, 31),
                0,
            ],
            [True, True, True, True, False],
        ),
    ).with_dtype(DataType.DATE)
    var frame = DataFrame([days.slice(1, 4)])
    var default_query = frame.lazy().select(
        col("d").dt().strftime("").alias("iso")
    )
    var default_plan = plan_date_format(default_query)
    assert_true(Bool(default_plan))
    var default_result = execute_date_format(default_query, False)[0].copy()
    assert_true(default_result.equals(default_query.collect(engine="cpu")))
    assert_equal(default_result.item(0, "iso").string(), "0000-01-01")
    assert_equal(default_result.item(1, "iso").string(), "2000-02-29")
    assert_equal(default_result.item(2, "iso").string(), "9999-12-31")
    assert_true(default_result.item(3, "iso").is_null())
    var custom_query = frame.lazy().select(
        col("d").dt().to_string("%e/%m/%Y %j %u").alias("custom")
    )
    var custom_plan = plan_date_format(custom_query)
    assert_true(Bool(custom_plan))
    var custom_result = execute_date_format(custom_query)[0].copy()
    assert_true(custom_result.equals(custom_query.collect(engine="cpu")))
    assert_equal(custom_result.item(1, "custom").string(), "29/02/2000 060 2")


# requires: metal
def test_metal_date_format_declines_unsupported_years_directives_and_budget() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var wide_days = Series(
        "d",
        Column[Int64](
            [days_from_civil(-1, 1, 1), days_from_civil(10000, 1, 1)]
        ),
    ).with_dtype(DataType.DATE)
    var wide_frame = DataFrame([wide_days^])
    var wide = wide_frame.lazy().select(col("d").dt().strftime("%Y-%m-%d"))
    assert_true(not Bool(plan_date_format(wide)))
    var epoch = DataFrame(
        [Series("d", Column[Int64]([0])).with_dtype(DataType.DATE)]
    )
    var unsupported = epoch.lazy().select(col("d").dt().strftime("%B %d, %Y"))
    assert_true(not Bool(plan_date_format(unsupported)))
    var limited = epoch.lazy().select(col("d").dt().strftime("%Y-%m-%d"))
    limited._plan._device_memory_limit = 1
    assert_true(not Bool(plan_date_format(limited)))
    assert_true(
        limited.collect(engine="cpu").item(0, "d").string() == "1970-01-01"
    )
