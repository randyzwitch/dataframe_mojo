"""Count integer bits at their input width and preserve nulls."""
# contract-group: execution.backends
from std.sys import size_of
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import DataFrame, Series, Column, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.integer_bits import (
    plan_bit_counts,
    execute_bit_counts,
    WIDTHS,
)


# requires: metal
def test_metal_integer_bit_counts_all_widths_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var x = col("x")
    var exprs = [
        x.bitwise_count_ones(),
        x.bitwise_count_zeros(),
        x.bitwise_leading_ones(),
        x.bitwise_leading_zeros(),
        x.bitwise_trailing_ones(),
        x.bitwise_trailing_zeros(),
    ]
    comptime for j in range(len(WIDTHS)):
        comptime D = WIDTHS[j]
        var w = UInt32(size_of[Scalar[D]]() * 8)
        var valid: List[Bool] = [True, True, True, False]
        var input = Series(
            "x",
            Column[Scalar[D]](
                [0, 0, ~Scalar[D](0), 12, 7], [True, True, True, True, False]
            ),
        ).slice(1, 4)
        var frame = DataFrame([input^])
        var zero: List[UInt32] = [0, w, 0, w, 0, w]
        var ones: List[UInt32] = [w, 0, w, 0, w, 0]
        var twelve: List[UInt32] = [2, w - 2, 0, w - 4, 0, 2]
        for i in range(len(exprs)):
            var query = frame.lazy().select(exprs[i].alias("bits"))
            if i == 0:
                var routed = query.profile(accelerator=require_metal())
                ref report = routed[1]
                var last = report.height() - 1
                assert_true(report.item(last, "result_used").bool())
                assert_true(
                    report.item(last, "result_device").string() == "metal"
                )
                assert_true(
                    report.item(last, "gpu_completed_launches").int64() > 0
                )
            var accepted = plan_bit_counts(query)
            assert_true(Bool(accepted))
            var obs = ArcPointer(DeviceObservation())
            query._plan._device_observation = obs
            var actual = execute_bit_counts(
                query, accepted.value(), i % 2 == 0
            )[0].copy()
            assert_equal(obs[].completed_launches.load(), Int64(1))
            var expected = Series(
                "bits", Column[UInt32]([zero[i], ones[i], twelve[i], 0], valid)
            )
            assert_true(actual.column("bits").equals(expected))
            assert_true(actual.equals(query.collect(engine="cpu")))
    var floats = DataFrame([Series("x", Column[Float32]([1]))])
    assert_true(
        not plan_bit_counts(floats.lazy().select(x.bitwise_count_ones()))
    )
    var fixed = DataFrame([Series("x", Column[Int32]([1, 2]))])
    var limited = fixed.lazy().select(x.bitwise_count_zeros())
    limited._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_bit_counts(limited, plan_bit_counts(limited).value())
