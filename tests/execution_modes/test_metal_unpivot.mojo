"""Metal index expansion retains measure order, nulls and logical names."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series, StringColumn, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.unpivot import plan_unpivot, execute_unpivot


# requires: metal
def test_metal_unpivot_index_expansion_and_custom_names() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "id", Column[Int32]([3, 1, 0, 2], [True, True, False, True])
            ).slice(1, 3),
            Series("a", Column[Float64]([1, 2, 3])),
            Series("b", Column[Float64]([4, 5, 6], [True, False, True])),
        ]
    )
    var query = frame.lazy().unpivot(
        ["b", "a"], index=["id"], variable_name="test", value_name="reading"
    )
    var expected = DataFrame(
        [
            Series(
                "id",
                Column[Int32](
                    [1, 0, 2, 1, 0, 2], [True, False, True, True, False, True]
                ),
            ),
            Series("test", StringColumn(["b", "b", "b", "a", "a", "a"])),
            Series(
                "reading",
                Column[Float64](
                    [4, 0, 6, 1, 2, 3], [True, False, True, True, True, True]
                ),
            ),
        ]
    )
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    for mapped in [True, False]:
        assert_true(execute_unpivot(query, mapped)[0].equals(expected))
    assert_true(obs[].completed_launches.load() == 2)
    assert_true(query.collect(engine="cpu").equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_unpivot_budget_and_rejections() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("id", Column[Int32]([3, 4])),
            Series("a", Column[Int64]([1, 2])),
            Series("b", Column[Int64]([5, 6])),
        ]
    )
    var query = frame.lazy().unpivot(index=["id"])
    assert_true(Bool(plan_unpivot(query)))
    assert_true(execute_unpivot(query)[0].height() == 4)
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_unpivot(query)
    assert_false(
        Bool(plan_unpivot(frame.lazy().unpivot(["a", "id"], index=["id"])))
    )
    assert_false(Bool(plan_unpivot(frame.lazy().unpivot(["a"], index=["b"]))))
    assert_false(Bool(plan_unpivot(frame.lazy().unpivot(["a", "b"]))))
    var empty = frame.slice(0, 0)
    var q = empty.lazy().unpivot(index=["id"])
    assert_true(execute_unpivot(q)[0].height() == 0)
