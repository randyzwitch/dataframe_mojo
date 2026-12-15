"""Check the exact device budget for bundle scratch."""

# contract-group: execution.backends
from std.testing import assert_equal, assert_raises
from dataframe import Column, DataFrame, DataType, Series
from dataframe_metal.multi_reduce import _run
from dataframe_metal.filter_plan import FilterSum
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from dataframe_metal.multi_plan import ReductionBundle, ReductionField


# requires: metal
def test_metal_bundle_scratch_budget() raises:
    var frame = DataFrame([Series("x", Column[Float32]([1, 2, 3]))])
    var pred = FilterSum("x", "result", DataType.FLOAT32)
    var plan = ReductionBundle(
        pred^, [ReductionField("x", DataType.FLOAT32, True)], [], True
    )
    # One UInt8 dummy, three Float32 inputs, 28 bytes of basic partials,
    # three Int64 bins and six UInt32 special-state words.
    var budget = 1 + 12 + 28 + 24 + 24
    var timings = HandoffTimings()
    var limited = Scope(budget=budget - 1)
    with assert_raises(contains="memory budget"):
        _ = _run[True, False, 1, 1](plan, frame, limited, False, timings)
    assert_equal(limited.transfers()[2], 0)
    assert_equal(limited.info()[0], 0)

    var exact = Scope(budget=budget)
    var result = _run[True, False, 1, 1](plan, frame, exact, False, timings)
    assert_equal(result[1][0], Float64(6))
    assert_equal(exact.transfers()[2], 1)
    assert_equal(exact.info()[0], 0)
    assert_equal(exact.info()[1], budget)
    exact.mark_success()
