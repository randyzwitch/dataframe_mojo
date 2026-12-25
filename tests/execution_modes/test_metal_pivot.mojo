"""Explicit first pivot retains missing cells and first nulls."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series
from dataframe_metal.pivot import execute_pivot, plan_pivot


# requires: metal
def test_metal_pivot_first() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("id", Column[Int32]([4, 2, 4, 4, 3])),
            Series("k", Column[Int32]([1, 2, 1, 2, 9])),
            Series(
                "v",
                Column[Int32]([0, 7, 5, 8, 1], [False, True, True, True, True]),
            ),
        ]
    )
    var query = frame.lazy().pivot(
        "k",
        ["2", "1", "6"],
        index=["id"],
        values="v",
        aggregate_function="first",
    )
    var expected = query.collect(engine="cpu")
    assert_true(expected.height() == 3)
    assert_true(expected.item(0, "1").is_null())
    assert_true(expected.item(1, "6").is_null())
    for mapped in [True, False]:
        assert_true(execute_pivot(query, mapped)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_pivot(query)
    for function in ["", "last", "sum"]:
        var other = frame.lazy().pivot(
            "k", ["1"], index=["id"], values="v", aggregate_function=function
        )
        assert_false(plan_pivot(other))
