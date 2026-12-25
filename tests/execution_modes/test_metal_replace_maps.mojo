"""Bounded Metal Int32 replace and replace_strict mappings."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col, lit, null
from dataframe_metal.replace_maps import execute_replace_map, plan_replace_map


# requires: metal
def test_metal_int32_replace_preserves_unmapped_and_maps_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([1, 2, 3, 4, 0], [True, True, True, True, False]),
            )
        ]
    )
    var query = frame.lazy().select(
        col("x").replace(
            [null(DataType.INT32), lit(Int64(1)), lit(Int64(3))],
            [lit(Int64(99))],
        )
    )
    var plan = plan_replace_map(query)
    assert_true(Bool(plan))
    var actual = execute_replace_map(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_true(actual.item(1, "x").int32() == 2)
    assert_true(actual.item(0, "x").int32() == 99)
    assert_true(actual.item(4, "x").int32() == 99)


# requires: metal
def test_metal_int32_replace_strict_uses_default_for_unmapped_and_null() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([1, 2, 3, 4, 0], [True, True, True, True, False]),
            )
        ]
    )
    var query = frame.lazy().select(
        col("x").replace_strict(
            [lit(Int64(1)), lit(Int64(3))],
            [lit(Int64(10)), lit(Int64(30))],
            default=lit(Int64(-7)),
            return_dtype=DataType.INT32,
        )
    )
    var plan = plan_replace_map(query)
    assert_true(Bool(plan))
    query._plan._device_memory_limit = 115
    var actual = execute_replace_map(query, False)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_true(actual.item(0, "x").int32() == 10)
    assert_true(actual.item(2, "x").int32() == 30)
    assert_true(actual.item(1, "x").int32() == -7)
    assert_true(actual.item(4, "x").int32() == -7)


# requires: metal
def test_metal_replace_map_declines_duplicate_and_unbounded_shapes() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 2, 3]))])
    var duplicate = frame.lazy().select(
        col("x").replace(
            [lit(Int64(1)), lit(Int64(1))],
            [lit(Int64(5)), lit(Int64(6))],
        )
    )
    assert_false(Bool(plan_replace_map(duplicate)))
    assert_false(
        Bool(
            plan_replace_map(
                frame.lazy().select(
                    (col("x") + 1).replace([lit(Int64(1))], [lit(Int64(2))])
                )
            )
        )
    )
    assert_false(
        Bool(
            plan_replace_map(
                frame.lazy().select(
                    col("x").replace_strict([lit(Int64(1))], [lit(Int64(2))])
                )
            )
        )
    )
