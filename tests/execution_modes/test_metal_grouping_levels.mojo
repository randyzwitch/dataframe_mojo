"""Grouping levels share CPU subtotal semantics."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, col, grouping, grouping_id
from dataframe_metal.grouping_levels import grouping_levels, execute_levels


# requires: metal
def test_metal_grouping_levels() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("a", Column[Int32]([1, 1, 2, 0], [True, True, True, False])),
            Series("b", Column[Int32]([2, 2, 1, 1])),
            Series("v", Column[Int32]([4, 5, 6, 7])),
        ]
    )
    var scan = frame.lazy()
    var keys: List[String] = ["a", "b"]
    var sets: List[List[String]] = [
        keys.copy(),
        [String("b")],
        List[String](),
        [String("b")],
    ]
    for request in [
        scan.group_by_rollup(keys),
        scan.group_by_cube(keys),
        scan.group_by_grouping_sets(sets),
    ]:
        for reduction in [col("v").sum(), col("v").count()]:
            var query = request.agg(
                grouping("a").alias("ga"),
                reduction.alias("value"),
                grouping_id(keys).alias("gid"),
            )
            var levels = grouping_levels(query)
            assert_true(len(levels) > 0)
            var order: List[String] = ["gid", "a", "b"]
            var expected = query.collect(engine="cpu").sort(order)
            var actual = execute_levels(query, levels, False)[0].copy()
            assert_true(actual.sort(order).equals(expected))
            var profiled = query.profile(accelerator=runtime)
            assert_true(profiled[0].sort(order).equals(expected))
            var last = profiled[1].height() - 1
            assert_true(profiled[1].item(last, "result_used").bool())
            assert_true(
                profiled[1].item(last, "result_device").string() == "metal"
            )
            assert_true(
                profiled[1].item(last, "gpu_completed_launches").int64() > 0
            )
        assert_false(Bool(len(grouping_levels(request.agg(col("v").mean())))))
        assert_false(
            Bool(
                len(
                    grouping_levels(
                        request.agg(
                            col("v").sum().alias("s"),
                            col("v").count().alias("n"),
                        )
                    )
                )
            )
        )
