"""Pairwise bounded Int32 list sets."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe_metal.list_sets_plan import plan_list_sets
from dataframe_metal.list_sets_reduce import execute_list_sets
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_sets() raises:
    var device = require_metal()
    var left: List[Series] = [
        Series("item", Column[Int32]([3, 1, 3, 0], [True, True, True, False])),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([4])),
        Series("item", Column[Int32]([5])),
    ]
    var right: List[Series] = [
        Series("item", Column[Int32]([1, 2, 0, 2], [True, True, False, True])),
        Series("item", Column[Int32]([9])),
        Series("item", Column[Int32]([8])),
        Series("item", Column[Int32]([7])),
    ]
    var frame = DataFrame(
        [
            Series(
                "x",
                ListColumn.from_lists(
                    left, DataType.INT32, [True, True, False, True]
                ),
            ),
            Series(
                "y",
                ListColumn.from_lists(
                    right, DataType.INT32, [True, True, True, False]
                ),
            ),
        ]
    )
    for expr in [
        col("x").list().set_union(col("y")),
        col("x").list().set_intersection(col("y")),
        col("x").list().set_difference(col("y")),
        col("x").list().set_symmetric_difference(col("y")),
    ]:
        var query = frame.lazy().select(expr.alias("s"))
        var expected = query.collect(engine="cpu")
        assert_true(execute_list_sets(query, False)[0].equals(expected))
        var profile = query.profile(accelerator=device)
        assert_true(profile[0].equals(expected))
        var last = profile[1].height() - 1
        assert_true(profile[1].item(last, "result_used").bool())
        assert_true(profile[1].item(last, "result_device").string() == "metal")
        assert_true(profile[1].item(last, "gpu_completed_launches").int64() > 0)
        query._plan._device_memory_limit = 16
        with assert_raises(contains="budget"):
            _ = execute_list_sets(query)


def test_metal_list_sets_pair_width() raises:
    for width in [32, 33]:
        var rows: List[Series] = [
            Series("item", Column[Int32](List[Int32](length=width, fill=1)))
        ]
        var frame = DataFrame(
            [Series("x", ListColumn.from_lists(rows, DataType.INT32))]
        )
        var query = frame.lazy().select(col("x").list().set_union(col("x")))
        assert_true(Bool(plan_list_sets(query)) == (width == 32))
