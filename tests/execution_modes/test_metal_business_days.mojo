"""Direct Metal business-day membership and aligned date counts."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Series,
    business_day_count,
    col,
)
from dataframe_metal.business_days_plan import plan_business_day
from dataframe_metal.business_days import execute_business_day


# requires: metal
def test_metal_business_day_membership_masks_holidays_and_pre_epoch() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var days = Series(
        "d",
        Column[Int64](
            [19727, 19728, 19730, -1, -4, 19730],
            [True, True, True, True, True, False],
        ),
    ).with_dtype(DataType.DATE)
    var frame = DataFrame([days^])
    var query = frame.lazy().select(
        col("d").dt().is_business_day(holidays=["2024-01-08"]).alias("business")
    )
    assert_true(Bool(plan_business_day(query)))
    query._plan._device_memory_limit = 128
    var expected = query.collect(engine="cpu")
    for mapped in [True, False]:
        var actual = execute_business_day(query, mapped)[0].copy()
        assert_true(actual.equals(expected))
    assert_equal(expected.item(0, "business").bool(), True)
    assert_equal(expected.item(1, "business").bool(), False)
    assert_equal(expected.item(2, "business").bool(), False)
    assert_equal(expected.item(3, "business").bool(), True)
    assert_equal(expected.item(4, "business").bool(), False)
    assert_true(expected.item(5, "business").is_null())
    var weekend_mask = frame.lazy().select(
        col("d")
        .dt()
        .is_business_day(
            week_mask=[False, False, False, False, False, True, True]
        )
        .alias("weekend")
    )
    assert_true(Bool(plan_business_day(weekend_mask)))
    assert_true(
        execute_business_day(weekend_mask)[0].equals(
            weekend_mask.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_business_day_count_direction_holidays_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var starts = Series(
        "start",
        Column[Int64](
            [19727, 19730, 19730, 19728, -4, 19731, 19727],
            [True, True, True, True, True, True, False],
        ),
    ).with_dtype(DataType.DATE)
    var ends = Series(
        "end", Column[Int64]([19730, 19727, 19730, 19727, -1, 19727, 19730])
    ).with_dtype(DataType.DATE)
    var frame = DataFrame([starts^, ends^])
    var query = frame.lazy().select(
        business_day_count(
            col("start"), col("end"), holidays=["2024-01-08", "2024-01-08"]
        ).alias("count")
    )
    assert_true(Bool(plan_business_day(query)))
    query._plan._device_memory_limit = 128
    var expected = query.collect(engine="cpu")
    for mapped in [True, False]:
        var actual = execute_business_day(query, mapped)[0].copy()
        assert_true(actual.equals(expected))
    assert_equal(expected.item(0, "count").int64(), Int64(1))
    assert_equal(expected.item(1, "count").int64(), Int64(0))
    assert_equal(expected.item(2, "count").int64(), Int64(0))
    assert_equal(expected.item(3, "count").int64(), Int64(0))
    assert_equal(expected.item(4, "count").int64(), Int64(2))
    assert_equal(expected.item(5, "count").int64(), Int64(-1))
    assert_true(expected.item(6, "count").is_null())
    var edge_frame = DataFrame(
        [
            Series("start", Column[Int64]([Int64.min, Int64.max])).with_dtype(
                DataType.DATE
            ),
            Series("end", Column[Int64]([Int64.max, Int64.min])).with_dtype(
                DataType.DATE
            ),
        ]
    )
    var edge_query = edge_frame.lazy().select(
        business_day_count(col("start"), col("end")).alias("count")
    )
    assert_true(Bool(plan_business_day(edge_query)))
    with assert_raises(contains="overflows"):
        _ = execute_business_day(edge_query)
    with assert_raises(contains="overflows"):
        _ = edge_query.collect(engine="cpu")


# requires: metal
def test_metal_business_day_datetime_floor_and_zone_rejection() raises:
    var ticks = Series("d", Column[Int64]([-1, 0, 172800000, 259200000]))
    var dt = DataFrame([ticks.with_dtype(DataType.datetime("ms"))])
    var query = dt.lazy().select(col("d").dt().is_business_day().alias("open"))
    var actual = execute_business_day(query, False)[0].copy()
    assert_true(actual.item(0, "open").bool())
    assert_true(actual.item(1, "open").bool())
    assert_false(actual.item(2, "open").bool())
    assert_false(actual.item(3, "open").bool())
    assert_true(actual.equals(query.collect(engine="cpu")))
    var zoned = DataFrame([ticks.with_dtype(DataType.datetime("ms", "UTC"))])
    assert_false(
        Bool(
            plan_business_day(
                zoned.lazy().select(col("d").dt().is_business_day())
            )
        )
    )


# requires: metal
def test_metal_add_business_days() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "d",
                Column[Int64](
                    [-4, 2, 3, 1, 4, 0], [True, True, True, True, False, True]
                ),
            ).with_dtype(DataType.DATE),
            Series(
                "n",
                Column[Int64](
                    [-6, 0, 11, 1, 2, 3], [True, True, True, True, True, False]
                ),
            ),
        ]
    )
    for roll in ["forward", "backward"]:
        var expr = col("d").dt().add_business_days(col("n"), roll=roll)
        var query = frame.lazy().select(expr.alias("out"))
        assert_true(Bool(plan_business_day(query)))
        var expected = query.collect(engine="cpu")
        assert_true(execute_business_day(query)[0].equals(expected))
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        query._plan._device_memory_limit = 128
        assert_true(execute_business_day(query, False)[0].equals(expected))
        var blank = frame.slice(0, 0)
        var empty = blank.lazy().select(expr.alias("out"))
        assert_true(
            execute_business_day(empty)[0].equals(empty.collect(engine="cpu"))
        )
    assert_false(
        Bool(
            plan_business_day(
                frame.lazy().select(col("d").dt().add_business_days(col("n")))
            )
        )
    )
    assert_false(
        Bool(
            plan_business_day(
                frame.lazy().select(
                    col("d")
                    .dt()
                    .add_business_days(
                        col("n"), holidays=["2024-01-01"], roll="forward"
                    )
                )
            )
        )
    )
