"""Bounded two-column UTF8 concatenation on Metal."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_raises
from dataframe import DataFrame, Series, StringColumn, col, concat_str
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.string_concat import (
    execute_string_concat,
    plan_string_concat,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_string_concat_sliced_nulls_separator_and_ignore_modes() raises:
    _ = require_metal()
    var left = Series(
        "left",
        StringColumn(
            ["skip", "A", "", "C", "tail"],
            [True, True, False, True, True],
        ),
    ).slice(1, 3)
    var right = Series(
        "right",
        StringColumn(
            ["skip", "é", "", "", "tail"],
            [True, True, False, False, True],
        ),
    ).slice(1, 3)
    var frame = DataFrame([left^, right^])
    for ignore in [False, True]:
        var query = frame.lazy().select(
            concat_str(
                [col("left"), col("right")],
                separator="·",
                ignore_nulls=ignore,
            ).alias("joined")
        )
        var offered = plan_string_concat(query)
        assert_true(Bool(offered))
        var observation = ArcPointer(DeviceObservation())
        query._plan._device_observation = observation
        var actual = execute_string_concat(query, offered.value())[0].copy()
        var expected = query.collect(engine="cpu")
        assert_true(actual.equals(expected))
        assert_true(observation[].completed_launches.load() == 1)
        if not ignore:
            var routed = query.profile(accelerator=require_metal())
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
    var schema = (
        frame.slice(0, 0)
        .lazy()
        .select(concat_str([col("left"), col("right")]).alias("joined"))
    )
    var empty_plan = plan_string_concat(schema)
    assert_true(Bool(empty_plan))
    assert_true(
        execute_string_concat(schema, empty_plan.value())[0].equals(
            schema.collect(engine="cpu")
        )
    )
    var budget = frame.lazy().select(
        concat_str([col("left"), col("right")], separator="·").alias("joined")
    )
    budget._plan._device_memory_limit = 1
    var planned = plan_string_concat(budget)
    assert_true(Bool(planned))
    with assert_raises(contains="budget"):
        _ = execute_string_concat(budget, planned.value())
