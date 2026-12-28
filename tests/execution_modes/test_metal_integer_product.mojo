# contract-group: execution.backends
from std.testing import assert_raises, assert_true, assert_equal
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.product import accepts_product, execute_product


# requires: metal
def test_metal_product_alias_nulls_empty_and_order() raises:
    from tests.support.metal_outcomes import require_metal

    var frame = DataFrame(
        [
            Series("x", Column[Int32]([2, 8, -3], [True, False, True])),
            Series("y", Column[Int64]([3, 4, 5], [False, False, False])),
        ]
    )
    var query = frame.lazy().select(
        col("y").product().alias("empty"), col("x").product().alias("result")
    )
    assert_true(accepts_product(query))
    var result = execute_product(query)[0].copy()
    var expected = DataFrame(
        [
            Series("empty", Column[Int64]([1])),
            Series("result", Column[Int64]([-6])),
        ]
    )
    assert_true(result.equals(expected))
    assert_true(result.equals(query.collect(engine="cpu")))
    var empty = DataFrame([Series("x", Column[Int32](List[Int32]()))])
    var q = empty.lazy().select(col("x").product())
    var identity = execute_product(q)[0].copy()
    assert_equal(identity.column("x").int64().value(0), Int64(1))
    assert_true(identity.equals(q.collect(engine="cpu")))
    var routed = frame.lazy().product().profile(accelerator=require_metal())
    assert_true(routed[0].equals(frame.lazy().product().collect(engine="cpu")))
    assert_true(
        routed[1].item(routed[1].height() - 1, "result_device").string()
        == "metal"
    )


# requires: metal
def test_metal_product_budget_and_cross_run_carry() raises:
    var input = List[Int64](length=65537, fill=1)
    input[0] = -2
    input[128] = -1
    input[65536] = 3
    var frame = DataFrame([Series("x", Column[Int64](input^))])
    var q = frame.lazy().select(col("x").product())
    var actual = execute_product(q, False)[0].copy()
    assert_equal(actual.column("x").int64().value(0), Int64(6))
    assert_true(actual.equals(q.collect(engine="cpu")))
    q._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_product(q, False)


# requires: metal
def test_metal_product_checks_overflow_before_zero_and_signed_boundary() raises:
    from tests.support.metal_outcomes import require_metal

    var values = List[Int64](length=130, fill=1)
    values[0] = Int64.max
    values[128] = 2
    values[129] = 0
    var frame = DataFrame([Series("x", Column[Int64](values^))])
    var q = frame.lazy().select(col("x").product())
    with assert_raises():
        _ = execute_product(q)
    with assert_raises(contains="Int64 product overflow"):
        _ = q.collect(accelerator=require_metal())
    var cases: List[List[Int64]] = [[Int64.min, 1], [0, Int64.max, 2]]
    for seq in cases:
        var boundary = DataFrame([Series("x", Column[Int64](seq.copy()))])
        var query = boundary.lazy().select(col("x").product())
        assert_true(
            query.collect(accelerator=require_metal()).equals(
                query.collect(engine="cpu")
            )
        )
