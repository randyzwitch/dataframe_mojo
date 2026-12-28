"""Stable two-input integer merge tickets for LazyFrame.merge_sorted."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true
from dataframe import Column, DataFrame, Series
from dataframe_metal.merge_ordered_plan import plan_merge_ordered
from dataframe_metal.merge_ordered_reduce import execute_merge_ordered


# requires: metal
def test_metal_merge_sorted_uses_both_runs_and_left_first_ties() raises:
    from tests.support.metal_outcomes import require_metal

    var metal = require_metal()
    var left = DataFrame(
        [
            Series("k", Column[Int32]([0, 1, 3, 3], [False, True, True, True])),
            Series("v", Column[Int32]([10, 11, 13, 14])),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int32]([0, 1, 2, 3], [False, True, True, True])),
            Series("v", Column[Int32]([20, 21, 22, 23])),
        ]
    )
    var query = left.lazy().merge_sorted(right.lazy(), "k")
    assert_true(Bool(plan_merge_ordered(query)))
    var direct = execute_merge_ordered(query, True)[0].copy()
    var expected = query.collect(engine="cpu")
    assert_true(direct.equals(expected))
    var profile = query.profile(accelerator=metal)
    assert_true(profile[0].equals(expected))
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(
        report.item(last, "algorithm").string()
        == "stable sorted two-input merge"
    )
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() == 1)
    var one_empty = left.clear().lazy().merge_sorted(right.lazy(), "k")
    assert_true(not plan_merge_ordered(one_empty))

    var limited = query.copy()
    limited._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_merge_ordered(limited, True)


# requires: metal
def test_metal_merge_sorted_declines_unsorted_runs_for_full_sort() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var left = DataFrame([Series("k", Column[Int32]([3, 1]))])
    var right = DataFrame([Series("k", Column[Int32]([2, 0]))])
    var query = left.lazy().merge_sorted(right.lazy(), "k")
    assert_true(not plan_merge_ordered(query))
    var reversed = (
        left.lazy()
        .concat(right.lazy())
        .sort(["k"], descending=True, nulls_last=True, maintain_order=True)
    )
    assert_true(not plan_merge_ordered(reversed))
    var actual = query.collect(engine="cpu")
    assert_true(actual.column("k").numeric[DType.int32]()._get(0) == 0)
    assert_true(actual.column("k").numeric[DType.int32]()._get(3) == 3)
