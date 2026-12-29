"""Floating time-window reductions, including non-monotone time order."""
# contract-group: execution.backends
from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.float_clock import execute_float_clock, plan_float_clock
from dataframe_metal.metal import MetalRuntime
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_float_clock_ties_nulls_and_source_order() raises:
    var runtime = require_metal()
    var ticks = Series(
        "t", Column[Int64]([99, 1, 0, -1, 1, 0, 3, -1, 3])
    ).with_dtype(DataType.DATE)
    var clock = Series._from_chunks([ticks.slice(1, 3), ticks.slice(4, 5)])
    var mask: List[Bool] = [True, False, True, True, False, False, True, True]
    for source in [
        Series("x", Column[Float16]([1, 2, 3, 4, 5, 6, 7, 8], mask)),
        Series("x", Column[Float32]([1, 2, 3, 4, 5, 6, 7, 8], mask)),
        Series("x", Column[Float64]([1, 2, 3, 4, 5, 6, 7, 8], mask)),
    ]:
        var frame = DataFrame(
            [
                clock.copy(),
                Series._from_chunks([source.slice(0, 5), source.slice(5, 3)]),
            ]
        )
        for closed in ["left", "right", "both", "none"]:
            var q = frame.lazy().select_exprs(
                [
                    col("x")
                    .rolling_sum_by("t", "1d", closed, 0)
                    .alias("total"),
                    col("x").rolling_mean_by("t", "1d", closed, 1).alias("avg"),
                    col("x").rolling_sum_by("t", "1d", closed, 2).alias("two"),
                ]
            )
            var expected = q.collect(engine="cpu")
            var result = q.profile(accelerator=runtime)
            assert_true(
                result[0].equals(expected),
                String(closed) + source.dtype().name(),
            )
            assert_equal(result[0].column("total").dtype(), source.dtype())
            assert_equal(result[0].column("avg").dtype(), DataType.FLOAT64)
            var last = result[1].height() - 1
            assert_equal(
                result[1].item(last, "result_device").string(), "metal"
            )
            # Three expressions share one range query. Eight inputs
            # cannot form a complete group of sixteen.
            assert_equal(
                result[1].item(last, "gpu_completed_launches").int64(), Int64(1)
            )
            if closed == "none":
                assert_equal(result[0].column("avg").null_count(), 8)
                assert_equal(result[0].column("total").null_count(), 0)
                assert_equal(result[0].column("two").null_count(), 8)
        var empty = (
            frame.clear().lazy().select(col("x").rolling_sum_by("t", "1d"))
        )
        assert_true(
            empty.collect(accelerator=runtime).equals(
                empty.collect(engine="cpu")
            )
        )
    var invalid_clock = DataFrame(
        [
            Series("x", Column[Float32]([1, 2])),
            Series("t", Column[Int64]([0, 1], [True, False])).with_dtype(
                DataType.DATE
            ),
        ]
    )
    var bad = invalid_clock.lazy().select(col("x").rolling_sum_by("t", "1d"))
    assert_false(Bool(plan_float_clock(bad)))
    with assert_raises(contains="null"):
        _ = bad.collect(accelerator=runtime)


# requires: metal
def test_metal_float_clock_tree_levels_and_late_budget() raises:
    var runtime = require_metal()
    var ticks = List[Int64]()
    var values = List[Float64]()
    var valid = List[Bool]()
    for i in range(4917):
        ticks.append(Int64(i * 1000))
        var value = Float64((i % 17) - 7) / Float64(3)
        if i % 37 == 6:
            value = 1e26
        elif i % 37 == 18:
            value = -1e26
        elif i % 19 == 17:
            value = bitcast[DType.float64](UInt64(1))
        values.append(value)
        valid.append(i % 7 != 2 and i >= 11)
    var clock = Series("t", Column[Int64](ticks^)).with_dtype(
        DataType.datetime("ms")
    )
    var data = Series("x", Column[Float64](values^, valid))
    var chunks = Series._from_chunks(
        [data.slice(3, 251), data.slice(254, 286), data.slice(540, 4377)]
    )
    var frame = DataFrame([clock.slice(3, 4914), chunks.copy()])
    var q = frame.lazy().with_columns(
        [
            col("x").rolling_sum_by("t", "4321s", "both", 0).alias("s"),
            col("x").rolling_mean_by("t", "4321s", "both", 23).alias("m"),
        ]
    )
    var expected = q.collect(engine="cpu")
    var profile = q.profile(accelerator=MetalRuntime(memory_limit_bytes=180000))
    assert_true(profile[0].equals(expected))
    var end = profile[1].height() - 1
    assert_equal(profile[1].item(end, "result_device").string(), "metal")
    assert_true(profile[1].item(end, "peak_reserved_bytes").int64() <= 180000)
    assert_true(profile[1].item(end, "gpu_completed_launches").int64() > 4)
    # The first rows fit, but later windows need several thousand values.
    var plan = plan_float_clock(q)
    var stats = ArcPointer(DeviceObservation())
    q._plan._device_observation = stats
    q._plan._device_memory_limit = 4096
    with assert_raises(contains="budget"):
        _ = execute_float_clock(q, plan.value())
    assert_equal(stats[].launches.load(), Int64(0))
    var nonfinite = DataFrame(
        [
            Series("t", Column[Int64]([0, 1, 2, 3, 4])).with_dtype(
                DataType.datetime("ms", "UTC")
            ),
            Series(
                "x",
                Column[Float64](
                    [
                        1,
                        Float64(1) / Float64(0),
                        -Float64(1) / Float64(0),
                        Float64(FloatLiteral.nan),
                        4,
                    ]
                ),
            ),
        ]
    )
    var monthly = nonfinite.lazy().select(col("x").rolling_mean_by("t", "1mo"))
    var got = monthly.profile(accelerator=runtime)
    assert_true(got[0].equals(monthly.collect(engine="cpu")))
    assert_equal(
        got[1].item(got[1].height() - 1, "result_device").string(), "metal"
    )
