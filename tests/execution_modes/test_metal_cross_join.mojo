"""Bounded Int32 cross joins gather nullable payloads on Metal."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, Series
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.cross_join import execute_cross_join, plan_cross_join
from std.memory import ArcPointer
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_cross_join_gathers_nullable_int32_payloads_in_pair_order() raises:
    _ = require_metal()
    var left = DataFrame(
        [
            Series("a", Column[Int32]([10, 20], [True, False])),
            Series("same", Column[Int32]([1, 2])),
        ]
    )
    var right = DataFrame(
        [
            Series("b", Column[Int32]([7, 8, 9], [False, True, True])),
            Series("same", Column[Int32]([3, 4, 5])),
        ]
    )
    var query = left.lazy().join(right.lazy(), how="cross")
    var planned = plan_cross_join(query)
    assert_true(Bool(planned))
    assert_true(planned.value().output_rows == 6)
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var actual = execute_cross_join(query)[0].copy()
    var expected = left.join(right, how="cross")
    var names: List[String] = ["a", "same", "b", "same_right"]
    assert_true(actual.columns() == names)
    assert_true(actual.equals(expected))
    assert_true(obs[].completed_launches.load() == 4)
    var limited = query.copy()
    limited._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_cross_join(limited, False)
    assert_true(execute_cross_join(query, False)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    var empty = left.clear().lazy().join(right.lazy(), how="cross")
    var empty_plan = plan_cross_join(empty)
    assert_true(Bool(empty_plan))
    assert_true(empty_plan.value().output_rows == 0)
    var empty_result = execute_cross_join(empty)[0].copy()
    assert_true(empty_result.height() == 0)
    assert_true(empty_result.columns() == expected.columns())


# requires: metal
def test_metal_cross_join_declines_non_int32_and_oversized_shapes() raises:
    _ = require_metal()
    var left = DataFrame([Series("a", Column[Int64]([1, 2]))])
    var right = DataFrame([Series("b", Column[Int32]([3, 4]))])
    assert_true(
        not plan_cross_join(left.lazy().join(right.lazy(), how="cross"))
    )
    var large_left = DataFrame(
        [Series("a", Column[Int32](List[Int32](length=1001, fill=1)))]
    )
    var large_right = DataFrame(
        [Series("b", Column[Int32](List[Int32](length=1000, fill=2)))]
    )
    assert_true(
        not plan_cross_join(
            large_left.lazy().join(large_right.lazy(), how="cross")
        )
    )
