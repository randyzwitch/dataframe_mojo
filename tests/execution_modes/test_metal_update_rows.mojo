"""Bounded Int32 positional updates gather nullable payloads on Metal."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import Column, DataFrame, Series
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.update_rows import execute_update_rows, plan_update_rows
from std.memory import ArcPointer
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_update_rows_preserves_null_policy_and_order() raises:
    _ = require_metal()
    var left = DataFrame(
        [Series("a", Column[Int32]([10, 20, 30], [True, False, True]))]
    )
    var right = DataFrame([Series("a", Column[Int32]([7, 8], [False, True]))])
    for overwrite in [True, False]:
        var query = left.lazy().update(right.lazy(), include_nulls=overwrite)
        assert_true(Bool(plan_update_rows(query)))
        var expected = query.collect(engine="cpu")
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        assert_true(execute_update_rows(query)[0].equals(expected))
        assert_true(obs[].completed_launches.load() == 1)
        assert_true(execute_update_rows(query, False)[0].equals(expected))
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
    var blank = left.slice(0, 0)
    var empty = blank.lazy().update(right.lazy())
    assert_true(execute_update_rows(empty)[0].equals(blank))
    var longer = right.lazy().update(left.lazy())
    assert_true(execute_update_rows(longer)[0].equals(longer.collect()))
    assert_true(
        not plan_update_rows(left.lazy().update(right.lazy(), how="inner"))
    )
    assert_true(
        not plan_update_rows(left.lazy().update(right.lazy(), how="full"))
    )
    var wide = DataFrame([Series("a", Column[Int64]([1, 2]))])
    assert_true(not plan_update_rows(wide.lazy().update(wide.lazy())))


# requires: metal
def test_metal_keyed_update() raises:
    _ = require_metal()
    var left = DataFrame(
        [
            Series("k", Column[Int32]([3, 1, 2, 1])),
            Series("a", Column[Int32]([10, 20, 30, 40])),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int32]([2, 1, 9])),
            Series("a", Column[Int32]([7, 8, 9], [False, True, True])),
        ]
    )
    for overwrite in [True, False]:
        var query = left.lazy().update(
            right.lazy(), on="k", include_nulls=overwrite
        )
        var expected = query.collect(engine="cpu")
        assert_true(execute_update_rows(query)[0].equals(expected))
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
    var renamed = DataFrame(
        [
            Series("id", Column[Int32]([1])),
            Series("a", Column[Int32]([5])),
        ]
    )
    var named = left.lazy().update(
        renamed.lazy(), left_on=["k"], right_on=["id"]
    )
    assert_true(
        execute_update_rows(named)[0].equals(named.collect(engine="cpu"))
    )
    assert_true(not plan_update_rows(left.lazy().update(left.lazy(), on="k")))
    assert_true(
        not plan_update_rows(
            left.lazy().update(right.lazy(), on="k", how="inner")
        )
    )
    var nullable = DataFrame(
        [
            Series("k", Column[Int32]([1], [False])),
            Series("a", Column[Int32]([5])),
        ]
    )
    assert_true(
        not plan_update_rows(left.lazy().update(nullable.lazy(), on="k"))
    )
