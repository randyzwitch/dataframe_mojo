# contract-group: execution.backends
from std.testing import assert_true, assert_false
from dataframe import col, element, lit
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)
from dataframe_metal.list_reverse_plan import plan_list_reverse
from dataframe_metal.list_reverse_reduce import execute_list_reverse
from tests.execution_modes.test_metal_list_compact import _sliced_payload
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_element_comparison_and_sum() raises:
    var device = require_metal()
    var frame = _sliced_payload()
    var xs = col("xs").list()
    var predicate = element() > lit(Int64(3))
    for expr in [
        xs.filter(predicate),
        xs.eval(predicate),
        xs.agg(element().sum()),
    ]:
        var query = frame.lazy().select(expr.alias("result"))
        var expected = query.collect(engine="cpu")
        if plan_list_position(query):
            assert_true(execute_list_position(query)[0].equals(expected))
        else:
            assert_true(Bool(plan_list_reverse(query)))
            for mapped in [False, True]:
                assert_true(
                    execute_list_reverse(query, mapped)[0].equals(expected)
                )
        var routed = query.profile(accelerator=device)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


def test_metal_list_element_declines() raises:
    var frame = _sliced_payload()
    var xs = col("xs").list()
    for expr in [
        xs.eval(element() + lit(Int64(1))),
        xs.filter(element() > lit(Int64(2147483648))),
        xs.eval(element() > lit(2.5)),
    ]:
        assert_false(Bool(plan_list_reverse(frame.lazy().select(expr))))
