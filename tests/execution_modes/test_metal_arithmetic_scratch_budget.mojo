"""Check the exact device budget for arithmetic scratch."""

# contract-group: execution.backends
from std.testing import assert_equal, assert_raises
from dataframe import Column, DataFrame, DataType, Series
from dataframe_metal.arithmetic_sum import _run
from dataframe_metal.filter_plan import FilterSum
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from dataframe.expr import ADD
from dataframe_metal.arithmetic_plan import ArithmeticSum


# requires: metal
def test_metal_arithmetic_scratch_budget() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 2, 3]))])
    var pred = FilterSum("x", "result", DataType.INT32)
    var plan = ArithmeticSum(pred^, "x", "x", ADD, 0, 0, 0)
    # One UInt8 dummy, three Int32 inputs and 32 bytes for one partial.
    var budget = 1 + 12 + 32
    var timings = HandoffTimings()
    var limited = Scope(budget=budget - 1)
    with assert_raises(contains="memory budget"):
        _ = _run(plan, frame, limited, False, timings)
    assert_equal(limited.transfers()[2], 0)
    assert_equal(limited.info()[0], 0)

    var exact = Scope(budget=budget)
    var result = _run(plan, frame, exact, False, timings)
    assert_equal(result[0], Int128(12))
    assert_equal(exact.transfers()[2], 1)
    assert_equal(exact.info()[0], 0)
    assert_equal(exact.info()[1], budget)
    exact.mark_success()
