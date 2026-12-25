"""Checked integer powers in direct Metal projections."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.integer_power_plan import plan_integer_power
from dataframe_metal.integer_power_reduce import execute_integer_power


# requires: metal
def test_metal_integer_power_pow_and_reverse_pow_match_cpu() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [-2, 0, 2, 3, 99], [True, True, True, True, False]
                ),
            ),
            Series(
                "e",
                Column[Int32](
                    [3, 0, 3, 2, 99], [True, True, True, True, False]
                ),
            ),
        ]
    )
    var expressions = [
        col("x").pow(3).alias("out"),
        (2 ** col("e")).alias("out"),
        col("x").pow(col("e")).alias("out"),
    ]
    for i in range(len(expressions)):
        ref expression = expressions[i]
        var query = frame.lazy().select(expression)
        var offered = plan_integer_power(query)
        assert_true(Bool(offered))
        var actual = execute_integer_power(query, True)[0].copy()
        var expected = query.collect(engine="cpu")
        assert_true(actual.equals(expected))
        assert_true(actual.column("out").dtype() == DataType.INT32)
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(expected))
        assert_true(
            routed[1].item(routed[1].height() - 1, "result_device").string()
            == "metal"
        )


# requires: metal
def test_metal_integer_power_checks_negative_exponents_and_overflow() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var negative = DataFrame([Series("x", Column[Int64]([2, 3]))])
    var negative_query = negative.lazy().select(col("x").pow(-1))
    var negative_plan = plan_integer_power(negative_query)
    assert_true(Bool(negative_plan))
    with assert_raises():
        _ = execute_integer_power(negative_query, True)
    with assert_raises():
        _ = negative_query.collect(engine="cpu")

    var overflow = DataFrame([Series("x", Column[Int64]([2, 3]))])
    var overflow_query = overflow.lazy().select(col("x").pow(63))
    var overflow_plan = plan_integer_power(overflow_query)
    assert_true(Bool(overflow_plan))
    with assert_raises():
        _ = execute_integer_power(overflow_query, True)
    with assert_raises():
        _ = overflow_query.collect(engine="cpu")


# requires: metal
def test_metal_integer_power_extreme_exponents_nulls_and_budget() raises:
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int64](
                    [0, -1, 1, -2, 17], [True, True, True, True, False]
                ),
            ),
            Series("e", Column[Int64]([0, Int64.max, Int64.max, 63, -1])),
        ]
    )
    var query = frame.lazy().select((col("x") ** col("e")).alias("out"))
    query._plan._device_memory_limit = 90
    var expected = DataFrame(
        [
            Series(
                "out",
                Column[Int64](
                    [1, -1, 1, Int64.min, 0], [True, True, True, True, False]
                ),
            )
        ]
    )
    var actual = execute_integer_power(query, False)[0].copy()
    assert_true(actual.equals(expected))
    assert_true(actual.equals(query.collect(engine="cpu")))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_integer_power(query, False)
