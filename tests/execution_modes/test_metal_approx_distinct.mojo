"""Compare Metal register updates with the public CPU estimator."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import DataFrame, Series, Column, col
from dataframe_metal.approx_distinct import (
    plan_approx_distinct,
    execute_approx_distinct,
)


# requires: metal
def test_metal_approx_distinct() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Int32]()
    var valid = List[Bool]()
    for i in range(1025):
        values.append(Int32(i % 701 - 350))
        valid.append(i > 8 and i % 7 != 0)
    var frame = DataFrame([Series("x", Column[Int32](values^, valid))])
    var expr = col("x").approx_n_unique().alias("estimate")
    for n in [1024, 8, 0]:
        var portion = frame.slice(1, n)
        var q = portion.lazy().select(expr)
        var expected = q.collect(engine="cpu")
        var plan = plan_approx_distinct(q)
        for mapped in [True, False]:
            var actual = execute_approx_distinct(q, plan.value(), mapped)
            assert_true(actual[0].equals(expected))
        if n == 1024:
            var routed = q.profile(accelerator=require_metal())
            assert_true(routed[0].equals(expected))
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var wide = DataFrame([Series("x", Column[Int64]([1]))])
    assert_true(not plan_approx_distinct(wide.lazy().select(expr)))
    assert_true(not plan_approx_distinct(frame.lazy().select(col("x").sum())))
