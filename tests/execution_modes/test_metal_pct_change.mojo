"""Integer relative change uses a checked device delta and host division."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true
from std.math import isinf, isnan
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.row_shift_plan import plan_row_shift
from dataframe_metal.row_shift_reduce import execute_row_shift
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_pct_change_signed_lags_and_aliases() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [0, 4, 6, 7, 3, 9, 8],
                    [True, True, True, False, True, True, True],
                ),
            ).slice(1, 6)
        ]
    )
    var x = col("x")
    for n in [-10, -1, 0, 1, 2, 12]:
        var query = frame.lazy().select(x.pct_change(n).alias("rate"))
        var plan = plan_row_shift(query)
        assert_true(Bool(plan) and plan.value().relative)
        var expected = query.collect(engine="cpu")
        for mapped in [False, True]:
            var result = execute_row_shift(query, mapped)[0].copy()
            assert_true(result.column("rate").dtype() == DataType.FLOAT64)
            assert_true(result.equals(expected))
            if n == 1:
                assert_true(result.item(1, "rate").float64() == 0.5)
                assert_true(result.item(3, "rate").is_null())
                assert_true(result.item(4, "rate").float64() == 2)
        assert_true(query.collect(accelerator=runtime).equals(expected))
    var empty = frame.clear().lazy().select(x.pct_change())
    assert_true(execute_row_shift(empty)[0].equals(empty.collect(engine="cpu")))
    assert_true(not plan_row_shift(frame.lazy().select(x.diff(2) / x.shift(1))))
    assert_true(
        not plan_row_shift(
            frame.lazy().select(x.diff(1) / x.shift(1, ignore_nulls=True))
        )
    )


# requires: metal
def test_metal_pct_change_zero_overflow_and_budget() raises:
    _ = require_metal()
    var frame = DataFrame([Series("x", Column[Int64]([0, 0, 2, 0, -2]))])
    var query = frame.lazy().select(col("x").pct_change())
    var output = execute_row_shift(query)[0].copy()
    assert_true(isnan(output.item(1, "x").float64()))
    assert_true(isinf(output.item(2, "x").float64()))
    assert_true(output.item(4, "x").float64() < 0)
    assert_true(output.equals(query.collect(engine="cpu")))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_row_shift(query, False)
    var wide = DataFrame([Series("x", Column[Int64]([Int64.min, Int64.max]))])
    var overflow = wide.lazy().select(col("x").pct_change())
    with assert_raises(contains="overflow"):
        _ = execute_row_shift(overflow)
    with assert_raises(contains="overflow"):
        _ = overflow.collect(engine="cpu")
