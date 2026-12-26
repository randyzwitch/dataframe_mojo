"""Checked integer cumulative products on Metal."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.cum_product_plan import plan_cum_product
from dataframe_metal.cum_product_reduce import execute_cum_product


# requires: metal
def test_metal_cum_product_int32_forward_reverse_and_nulls_match_cpu() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [2, 3, 99, 4, 5], [True, True, False, True, True]
                ),
            )
        ]
    )
    var expressions = [
        col("x").cum_prod().alias("out"),
        col("x").cum_prod(reverse=True).alias("out"),
    ]
    for expression in expressions:
        var query = frame.lazy().select(expression)
        var offered = plan_cum_product(query)
        assert_true(Bool(offered))
        var actual = execute_cum_product(query, True)[0].copy()
        var expected = query.collect(engine="cpu")
        assert_true(actual.equals(expected))
        assert_true(actual.column("out").dtype() == DataType.INT64)


# requires: metal
def test_metal_cum_product_int64_overflow_matches_cpu_error() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [Series("x", Column[Int64]([Int64(1) << 40, Int64(1) << 40]))]
    )
    var query = frame.lazy().select(col("x").cum_prod())
    assert_true(Bool(plan_cum_product(query)))
    with assert_raises(contains="Int64 product overflow"):
        _ = execute_cum_product(query, True)
    with assert_raises(contains="Int64 product overflow"):
        _ = query.collect(engine="cpu")


# requires: metal
def test_metal_cum_product_carries_over_zero_and_tiles() raises:
    var values = List[Int64](length=65537, fill=1)
    values[0] = 2
    values[128] = 3
    values[65536] = -1
    var frame = DataFrame([Series("x", Column[Int64](values^))])
    for reverse in [False, True]:
        var q = frame.lazy().select(col("x").cum_prod(reverse=reverse))
        var actual = execute_cum_product(q, False)[0].copy()
        var data = actual.column("x").int64()
        assert_true(data.value(0) == Int64(-6 if reverse else 2))
        assert_true(data.value(128) == Int64(-3 if reverse else 6))
        assert_true(data.value(65536) == Int64(-1 if reverse else -6))
        assert_true(actual.equals(q.collect(engine="cpu")))
        q._plan._device_memory_limit = 8
        with assert_raises(contains="budget"):
            _ = execute_cum_product(q, False)
    var zeros = List[Int64](length=130, fill=1)
    zeros[0] = 0
    zeros[128] = Int64.max
    zeros[129] = 2
    var masked = DataFrame([Series("x", Column[Int64](zeros^))])
    var query = masked.lazy().select(col("x").cum_prod())
    var result = execute_cum_product(query)[0].copy()
    assert_true(result.column("x").int64().value(129) == 0)
    assert_true(result.equals(query.collect(engine="cpu")))
