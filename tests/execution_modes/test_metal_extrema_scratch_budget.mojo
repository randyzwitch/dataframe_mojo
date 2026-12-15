"""Check the exact device budget for extrema scratch."""

# contract-group: execution.backends
from std.testing import assert_equal, assert_raises
from dataframe import Column, DataFrame, DataType, Series
from dataframe_metal.extrema_reduce import _run
from dataframe_metal.filter_plan import FilterSum
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from dataframe_metal.extrema_plan import ExtremaBundle
from dataframe_metal.multi_plan import ReductionField
from dataframe_metal.accelerator.gpu.extrema_reduce import EXTREMA_WORDS


# requires: metal
def test_metal_extrema_scratch_budget() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 2, 3]))])
    var pred = FilterSum("x", "result", DataType.INT32)
    var plan = ExtremaBundle(
        pred^, [ReductionField("x", DataType.INT32, False)], []
    )
    # One UInt8 dummy, three Int32 inputs, a partial and one descriptor.
    var budget = 1 + 12 + 24 + 8 * EXTREMA_WORDS
    var timings = HandoffTimings()
    var limited = Scope(budget=budget - 1)
    with assert_raises(contains="memory budget"):
        _ = _run[1](plan, frame, limited, False, timings)
    assert_equal(limited.transfers()[2], 0)
    assert_equal(limited.info()[0], 0)

    var exact = Scope(budget=budget)
    var result = _run[1](plan, frame, exact, False, timings)
    assert_equal(result[0][0], Int64(1))
    assert_equal(result[1][0], Int64(3))
    assert_equal(exact.transfers()[2], 1)
    assert_equal(exact.info()[0], 0)
    assert_equal(exact.info()[1], budget)
    exact.mark_success()
