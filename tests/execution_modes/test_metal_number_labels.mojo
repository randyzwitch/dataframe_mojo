"""Int32 replace_strict maps can gather UTF8 labels on Metal."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, Series, col, lit
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.number_labels import (
    execute_number_labels,
    plan_number_labels,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_number_labels_sliced_nulls_default_and_placement() raises:
    var runtime = require_metal()
    var mapping = Dict[Int, String]()
    mapping[1] = "one"
    mapping[2] = "二🙂"
    var source = Series(
        "code",
        Column[Int32]([99, 1, 2, 7, 99], [True, True, True, False, True]),
    ).slice(1, 3)
    var frame = DataFrame([source^])
    var query = frame.lazy().select(
        col("code").replace_strict(mapping, default="other").alias("label")
    )
    var offered = plan_number_labels(query)
    assert_true(Bool(offered))
    var observation = ArcPointer(DeviceObservation())
    query._plan._device_observation = observation
    var actual = execute_number_labels(query, offered.value())[0].copy()
    var expected = query.collect(engine="cpu")
    assert_true(actual.equals(expected))
    assert_true(observation[].completed_launches.load() > 0)
    var routed = query.profile(accelerator=runtime)
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    var with_null = DataFrame(
        [Series("code", Column[Int32]([1, 0, 2], [True, False, True]))]
    )
    var null_query = with_null.lazy().select(
        col("code").replace_strict(mapping, default="missing").alias("label")
    )
    assert_true(
        execute_number_labels(
            null_query, plan_number_labels(null_query).value()
        )[0].equals(null_query.collect(engine="cpu"))
    )


# requires: metal
def test_metal_number_labels_without_default_and_unmapped_error() raises:
    _ = require_metal()
    var mapping = Dict[Int, String]()
    mapping[1] = "one"
    mapping[2] = "two"
    var complete = DataFrame(
        [Series("code", Column[Int32]([0, 1, 2, 9]))]
    ).slice(1, 2)
    var query = complete.lazy().select(
        col("code").replace_strict(mapping).alias("label")
    )
    var offered = plan_number_labels(query)
    assert_true(Bool(offered))
    assert_true(
        execute_number_labels(query, offered.value())[0].equals(
            query.collect(engine="cpu")
        )
    )
    var missing = (
        DataFrame([Series("code", Column[Int32]([1, 3]))])
        .lazy()
        .select(col("code").replace_strict(mapping).alias("label"))
    )
    with assert_raises(
        contains="incomplete mapping specified for replace_strict"
    ):
        _ = execute_number_labels(missing, plan_number_labels(missing).value())


# requires: metal
def test_metal_number_labels_broadcast_and_empty_public_collect() raises:
    var runtime = require_metal()
    var frame = DataFrame([Series("code", Column[Int32]([1, 8, 2]))])
    var query = frame.lazy().select(
        col("code")
        .replace_strict([lit(1), lit(2)], ["known"], default="missing")
        .alias("label")
    )
    var offered = plan_number_labels(query)
    assert_true(Bool(offered))
    var routed = query.collect(accelerator=runtime)
    var expected = query.collect(engine="cpu")
    assert_true(routed.equals(expected))

    var empty = (
        frame.clear()
        .lazy()
        .select(
            col("code")
            .replace_strict([lit(1), lit(2)], ["known"], default="missing")
            .alias("label")
        )
    )
    var empty_offered = plan_number_labels(empty)
    assert_true(Bool(empty_offered))
    var empty_result = empty.collect(accelerator=runtime)
    assert_true(empty_result.equals(empty.collect(engine="cpu")))
