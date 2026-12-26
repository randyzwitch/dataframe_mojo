"""Column tolerance comparisons retain Float64 CPU decisions."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true
from std.memory import bitcast
from std.math import nan, inf
from dataframe import Column, DataFrame, Series, col
from dataframe.kernels.closeness import is_close
from dataframe_metal.close_columns import plan_close, execute_close
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_close_columns_exceptional_and_tolerance_boundaries() raises:
    var runtime = require_metal()
    var q = nan[DType.float32]()
    var infinity = inf[DType.float32]()
    var tiny = bitcast[DType.float32](UInt32(1))
    var adjacent = bitcast[DType.float32](UInt32(0x3F80_0001))
    var x = Series(
        "x",
        Column[Float32](
            [5, 1, 1, 0, tiny, q, q, infinity, infinity, 3e38, 10, 2, 0],
            [
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                False,
                True,
            ],
        ),
    ).slice(1, 12)
    var y = Series(
        "y",
        Column[Float32](
            [adjacent, 2, 0, 0, q, 1, infinity, -infinity, -3e38, 9, 1, 3],
            [
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                False,
            ],
        ),
    )
    var frame = DataFrame([x.copy(), y.copy()])
    for same in [True, False]:
        for tol in [
            Float64(1e-9),
            Float64(0.1),
            Float64(0.09999999999999),
            Float64(0.5),
        ]:
            var query = frame.lazy().select(
                col("x")
                .is_close(col("y"), rel_tol=tol, nans_equal=same)
                .alias("hit")
            )
            var plan = plan_close(query)
            assert_true(Bool(plan))
            var expected = DataFrame(
                [is_close(x, y, 0, tol, same).rename("hit")]
            )
            for mapped in [False, True]:
                assert_true(
                    execute_close(query, plan.value(), mapped)[0].equals(
                        expected
                    )
                )
            assert_true(query.collect(engine="cpu").equals(expected))
            assert_true(query.collect(accelerator=runtime).equals(expected))


# requires: metal
def test_metal_close_integer_widening_and_budget() raises:
    _ = require_metal()
    var x = Series("x", Column[Int32]([Int32.max, Int32.min, 10, 50, 0, 1]))
    var y = Series("y", Column[Int32]([Int32.max - 1, Int32.max, 9, 54, 2, -1]))
    var frame = DataFrame([x.copy(), y.copy()])
    for tol in [
        Float64(0),
        Float64(0.9999999999),
        Float64(1),
        Float64(2),
        Float64(4294967294),
    ]:
        var query = frame.lazy().select(
            col("x").is_close(col("y"), abs_tol=tol, rel_tol=0)
        )
        var plan = plan_close(query)
        assert_true(Bool(plan))
        var expected = DataFrame([is_close(x, y, tol, 0, False).rename("x")])
        assert_true(
            execute_close(query, plan.value(), False)[0].equals(expected)
        )
        assert_true(query.collect(engine="cpu").equals(expected))
        query._plan._device_memory_limit = 1
        with assert_raises(contains="budget"):
            _ = execute_close(query, plan.value(), False)
    assert_true(
        not plan_close(
            frame.lazy().select(col("x").is_close(col("y"), rel_tol=1))
        )
    )
    assert_true(
        not plan_close(frame.lazy().select(col("x").is_close(col("y") + 1)))
    )
