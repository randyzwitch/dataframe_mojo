"""Float32 exponential weighting across chunks and gaps."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.ewm import plan_ewm, execute_ewm
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_ewm() raises:
    var runtime = require_metal()
    var source = Series(
        "x", Column[Float32]([1, 2, 0, 4, 8], [True, True, False, True, True])
    )
    var frame = DataFrame(
        [Series._from_chunks([source.slice(0, 2), source.slice(2, 3)])]
    )
    for expr in [
        col("x").ewm_mean(alpha=0.5, min_samples=2).alias("m"),
        col("x").ewm_mean(com=1, adjust=False, ignore_nulls=True),
        col("x").ewm_var(alpha=0.5).alias("v"),
        col("x").ewm_std(alpha=0.5, bias=True, adjust=False),
        col("x").ewm_var(alpha=0.5, ignore_nulls=True, min_samples=3),
        col("x").ewm_sum(alpha=0.5),
        col("x").ewm_sum(alpha=1, ignore_nulls=True),
    ]:
        var q = frame.lazy().select(expr)
        var offered = plan_ewm(q)
        assert_true(Bool(offered))
        var cpu = q.collect(engine="cpu")
        var routed = q.profile(accelerator=runtime)
        assert_true(routed[0].equals(cpu))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 1)
        assert_true(execute_ewm(q, offered.value())[0].equals(cpu))
        var blank = frame.slice(0, 0)
        var empty = blank.lazy().select(expr)
        var no_rows = plan_ewm(empty)
        assert_true(Bool(no_rows))
        assert_true(
            execute_ewm(empty, no_rows.value())[0].equals(
                empty.collect(engine="cpu")
            )
        )


def test_metal_ewm_declines() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 2]))])
    assert_false(
        Bool(plan_ewm(frame.lazy().select(col("x").ewm_sum(alpha=0.5))))
    )
    var floats = DataFrame([Series("x", Column[Float32]([1, 2]))])
    for expr in [
        col("x").ewm_mean(alpha=0.5, min_samples=-1),
        col("x").ewm_mean(),
        col("x").ewm_var(alpha=0.5, min_samples=-1),
    ]:
        assert_false(Bool(plan_ewm(floats.lazy().select(expr))))
