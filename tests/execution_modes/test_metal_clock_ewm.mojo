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
        col("x").ewm_sum_by("t", "2d"),
        col("x").ewm_mean_by("x", "2d"),
    ]:
        assert_false(Bool(plan_clock_ewm(frame.lazy().select(expr))))
