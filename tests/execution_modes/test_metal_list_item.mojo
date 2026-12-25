"""Single-element gathers validate visible list lengths in row order."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true
from dataframe import Column, DataFrame, ListColumn, Series, StringColumn, col
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_item_slices_empty_hidden_and_null_children() raises:
    var runtime = require_metal()
    var child = Series(
        "item",
        StringColumn(
            ["before", "a", "x", "y", "b", "after"],
            [True, True, True, True, False, True],
        ),
    )
    var lists = ListColumn([0, 1, 2, 4, 4, 5, 6], child^, [UInt8(0x3B)])
    var frame = DataFrame([Series("l", lists^).slice(1, 4)])
    var query = frame.lazy().select(
        col("l").list().item(allow_empty=True).alias("picked")
    )
    assert_true(Bool(plan_list_position(query)))
    var expected = DataFrame(
        [
            Series(
                "picked",
                StringColumn(["a", "", "", ""], [True, False, False, False]),
            )
        ]
    )
    assert_true(execute_list_position(query)[0].equals(expected))
    assert_true(query.collect(engine="cpu").equals(expected))
    assert_true(query.collect(accelerator=runtime).equals(expected))
    var strict = frame.lazy().select(col("l").list().item())
    with assert_raises(contains="found 0 at row 2"):
        _ = execute_list_position(strict)
    with assert_raises(contains="found 0 at row 2"):
        _ = strict.collect(engine="cpu")


# requires: metal
def test_metal_list_item_multiple_elements_and_budget() raises:
    _ = require_metal()
    var child = Series("item", Column[Int32]([2, 7, 9, 5, 6]))
    var frame = DataFrame([Series("l", ListColumn([0, 1, 2, 3, 5], child^))])
    var query = frame.lazy().select(col("l").list().item(allow_empty=True))
    query._plan._device_memory_limit = 64
    with assert_raises(contains="found 2 at row 3"):
        _ = execute_list_position(query)
    with assert_raises(contains="found 2 at row 3"):
        _ = query.collect(engine="cpu")
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_list_position(query)
