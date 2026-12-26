"""Fixed-period temporal truncate and round on Metal."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.time_buckets import execute_time_bucket, plan_time_bucket


# requires: metal
def test_metal_date_week_buckets_floor_negative_days_and_keep_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var dates = Series(
        "d",
        Column[Int64](
            [-12, -5, -4, -3, 0, 3, 4, 10],
            [True, True, True, True, True, True, True, False],
        ),
    ).with_dtype(DataType.DATE)
    var frame = DataFrame([dates^])
    for rounding in [False, True]:
        var query = frame.lazy().select(
            col("d")
            .dt()
            .round("1w") if rounding else col("d")
            .dt()
            .truncate("1w")
        )
        var plan = plan_time_bucket(query)
        assert_true(Bool(plan))
        var actual = execute_time_bucket(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("d").dtype() == DataType.DATE)


# requires: metal
def test_metal_naive_datetime_fixed_buckets_match_cpu_near_signed_boundaries() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var dtype = DataType.datetime("ms")
    var frame = DataFrame(
        [
            Series(
                "ts",
                Column[Int64](
                    [
                        -(Int64(1) << 62),
                        -900001,
                        -900000,
                        -899999,
                        -1,
                        0,
                        449999,
                        450000,
                        899999,
                        900000,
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
                        False,
                    ],
                ),
            ).with_dtype(dtype)
        ]
    )
    for rounding in [False, True]:
        var query = frame.lazy().select(
            col("ts")
            .dt()
            .round("15m") if rounding else col("ts")
            .dt()
            .truncate("15m")
        )
        var plan = plan_time_bucket(query)
        assert_true(Bool(plan))
        query._plan._device_memory_limit = 100
        var actual = execute_time_bucket(query, False)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("ts").dtype() == dtype)


# requires: metal
def test_metal_temporal_buckets_decline_calendar_and_zoned_periods() raises:
    var date = Series("d", Column[Int64]([0, 1])).with_dtype(DataType.DATE)
    var month = (
        DataFrame([date.copy()]).lazy().select(col("d").dt().truncate("1mo"))
    )
    assert_false(Bool(plan_time_bucket(month)))
    var zone = DataType.datetime("us", "UTC")
    var zoned = Series("ts", Column[Int64]([0, 1])).with_dtype(zone)
    var query = DataFrame([zoned^]).lazy().select(col("ts").dt().round("1h"))
    assert_false(Bool(plan_time_bucket(query)))
