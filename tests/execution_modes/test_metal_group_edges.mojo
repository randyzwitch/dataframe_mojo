"""Stable Metal group head/tail selection through stable sort tickets."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.group_edges import plan_group_edges, execute_group_edges


# requires: metal
def test_metal_group_edge_rows_match_eager_for_head_tail_nulls_and_counts() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "g",
                Column[Int32](
                    [2, 1, 2, 0, 1, 0, 9],
                    [True, True, True, True, True, True, False],
                ),
            ),
            Series("v", Column[Int64]([10, 11, 12, 13, 14, 15, 16])),
        ]
    )
    for tail in [False, True]:
        for n in [0, 1, 2, 8]:
            var query = (
                frame.lazy()
                .group_by("g", maintain_order=True)
                .tail(n) if tail else frame.lazy()
                .group_by("g", maintain_order=True)
                .head(n)
            )
            var accepted = plan_group_edges(query)
            assert_true(Bool(accepted))
            var actual = execute_group_edges(query, accepted.value(), False)[
                0
            ].copy()
            var expected = (
                frame.group_by("g", maintain_order=True)
                .tail(n) if tail else frame.group_by("g", maintain_order=True)
                .head(n)
            )
            assert_true(actual.equals(expected))
            assert_true(actual.equals(query.collect(engine="cpu")))
            if n == 1:
                var profiled = query.profile(accelerator=runtime)
                assert_true(profiled[0].equals(expected))
                ref report = profiled[1]
                var last = report.height() - 1
                assert_true(report.item(last, "result_used").bool())
                assert_true(
                    report.item(last, "result_device").string() == "metal"
                )
                assert_true(
                    report.item(last, "gpu_completed_launches").int64() > 0
                )
    var paired = frame.lazy().group_by(["g", "v"]).tail(1)
    var multi = plan_group_edges(paired)
    assert_true(Bool(multi))
    assert_true(execute_group_edges(paired, multi.value())[0].equals(frame))
    var changed = frame.lazy().group_by("g").head(1)
    changed._plan._nodes[1].offset = 5
    assert_false(Bool(plan_group_edges(changed)))


# requires: metal
def test_metal_group_edges_decline_computed_keys_and_modified_plans() raises:
    var frame = DataFrame(
        [
            Series("g", Column[Int32]([1, 2, 1])),
            Series("v", Column[Int64]([4, 5, 6])),
        ]
    )
    assert_false(
        Bool(
            plan_group_edges(
                frame.lazy().group_by([(col("g") + 1).alias("k")]).head(1)
            )
        )
    )
    assert_false(
        Bool(
            plan_group_edges(
                frame.lazy().group_by("g").head(1).filter(col("v") > 0)
            )
        )
    )
