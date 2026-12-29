"""Float32 exponential weighting across chunks and gaps."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false
from dataframe import Column, DataType, DataFrame, Series, col
from dataframe_metal.clock_ewm import plan_clock_ewm, execute_clock_ewm
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_clock_ewm() raises:
    var runtime = require_metal()
    var source = Series(
        "x", Column[Float32]([1, 2, 0, 4, 8], [True, True, False, True, True])
    )
    var frame = DataFrame(
        [
            Series._from_chunks([source.slice(0, 2), source.slice(2, 3)]),
            Series("t", Column[Int64]([0, 1, 2, 3, 3])).with_dtype(
                DataType.DATE
            ),
        ]
    )
    for expr in [
        col("x").ewm_mean_by("t", "2d").alias("m"),
        col("x").ewm_sum_by("t", "2d"),
    ]:
        var q = frame.lazy().select(expr)
        var offered = plan_clock_ewm(q)
        assert_true(Bool(offered))
        var cpu = q.collect(engine="cpu")
        var routed = q.profile(accelerator=runtime)
        assert_true(routed[0].equals(cpu))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 1)
        assert_true(execute_clock_ewm(q, offered.value())[0].equals(cpu))
        var blank = frame.slice(0, 0)
        var empty = blank.lazy().select(expr)
        var no_rows = plan_clock_ewm(empty)
        assert_true(Bool(no_rows))
        assert_true(
            execute_clock_ewm(empty, no_rows.value())[0].equals(
                empty.collect(engine="cpu")
            )
        )


def test_metal_clock_ewm_declines() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Float32]([1, 2])),
            Series("t", Column[Int64]([2, 1])).with_dtype(DataType.DATE),
        ]
    )
    for expr in [
        col("x").ewm_sum_by("t", "1mo"),
        col("x").ewm_mean_by("x", "2d"),
    ]:
        assert_false(Bool(plan_clock_ewm(frame.lazy().select(expr))))

    var extremes = DataFrame(
        [
            frame.column("x"),
            Series("t", Column[Int64]([Int64.min, Int64.max])).with_dtype(
                DataType.datetime("ns")
            ),
        ]
    )
    assert_false(
        Bool(
            plan_clock_ewm(
                extremes.lazy().select(col("x").ewm_sum_by("t", "1ns"))
            )
        )
    )


# requires: metal
def test_metal_clock_ewm_timestamp_order_and_chunks() raises:
    from std.testing import assert_equal, assert_raises
    from dataframe_metal.handoff import region_key

    var runtime = require_metal()
    var values = Series(
        "x",
        Column[Float32](
            [2, 4, 0, 16, 8, 1, 3, 2, 6, 1, 2],
            [True, True, False, True, True, True, True, True, True, True, True],
        ),
    )
    var x = Series._from_chunks([values.slice(0, 4), values.slice(4, 7)])
    for unit in ["ms", "us", "ns"]:
        for zone in ["", "America/New_York"]:
            var dtype = DataType.datetime(unit, zone)
            # 01:30 EDT and 01:30 EST are one elapsed hour apart.
            var start = Int64(1730611800) * dtype.per_second() + 1
            var step = Int64(3600) * dtype.per_second()
            var ticks = List[Int64]()
            for hour in [-1, 0, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 11]:
                ticks.append(start + Int64(hour) * step)
            var times = Series(
                "t",
                Column[Int64](
                    ticks^,
                    [
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                    ],
                ),
            ).with_dtype(dtype)
            var frame = DataFrame(
                [
                    x.copy(),
                    Series._from_chunks([times.slice(1, 6), times.slice(7, 5)]),
                ]
            )
            # Preserve the order of rows 2 and 3 with the same time.
            var scrambled = frame.take([7, 0, 4, 2, 3, 5, 8, 1, 6, 10, 9])
            for expr in [
                col("x").ewm_mean_by("t", "1h").alias("m"),
                col("x").ewm_sum_by(col("t"), "1h").alias("s"),
            ]:
                var direct = frame.lazy().select(expr)
                var sorted = scrambled.lazy().select(expr)
                assert_true(region_key(direct) != region_key(sorted))
                for q in [direct.copy(), sorted.copy()]:
                    var cpu = q.collect(engine="cpu")
                    var profile = q.profile(accelerator=runtime)
                    assert_true(profile[0].equals(cpu))
                    ref report = profile[1]
                    var last = report.height() - 1
                    assert_equal(
                        report.item(last, "result_device").string(), "metal"
                    )
                    var launches = report.item(
                        last, "gpu_completed_launches"
                    ).int64()
                    var plan = plan_clock_ewm(q)
                    assert_true(Bool(plan))
                    if plan.value().order:
                        assert_true(launches > 1)
                    else:
                        assert_equal(launches, Int64(1))
                    var small = q.copy()
                    small._plan._device_memory_limit = 64
                    with assert_raises(contains="budget"):
                        _ = execute_clock_ewm(small, plan.value())
                    small._plan._device_memory_limit = 4096
                    assert_true(
                        execute_clock_ewm(small, plan.value())[0].equals(cpu)
                    )
            var mean = (
                frame.lazy()
                .select(col("x").ewm_mean_by("t", "1h").alias("m"))
                .collect(accelerator=runtime)
            )
            assert_equal(mean.column("m").float32().value(1), Float32(3))


# requires: metal
def test_metal_clock_ewm_shuffled_dates_and_close_ticks() raises:
    var runtime = require_metal()
    for dtype in [DataType.DATE, DataType.datetime("ns")]:
        var top = Int64.max
        var stamps = Series(
            "t", Column[Int64]([top, top - 2, top - 2, top - 1])
        ).with_dtype(dtype)
        var frame = DataFrame(
            [Series("x", Column[Float32]([2, 4, 8, 16])), stamps^]
        )
        var span = String("1d" if dtype.is_date() else "1ns")
        for expr in [
            col("x").ewm_mean_by("t", span),
            col("x").ewm_sum_by("t", span),
        ]:
            var q = frame.lazy().select(expr)
            var report = q.profile(accelerator=runtime)
            assert_true(report[0].equals(q.collect(engine="cpu")))
            assert_true(
                report[1]
                .item(report[1].height() - 1, "gpu_completed_launches")
                .int64()
                > 1
            )
