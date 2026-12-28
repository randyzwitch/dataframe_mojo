# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true
from dataframe import DataFrame, Series, StringColumn, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.parse_decimal import (
    plan_parse_decimal,
    execute_parse_decimal,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_parse_decimal() raises:
    _ = require_metal()
    var source = Series(
        "price",
        StringColumn(
            ["skip", "-2.3", "", "+12", "9999999999999999.99"],
            [True, True, False, True, True],
        ),
    ).slice(1, 4)
    var frame = DataFrame([source^])
    var expr = col("price").str().to_decimal(scale=2).alias("parsed")
    var query = frame.lazy().select(expr)
    var offered = plan_parse_decimal(query)
    assert_true(Bool(offered))
    var observation = ArcPointer(DeviceObservation())
    query._plan._device_observation = observation
    var actual = execute_parse_decimal(query, offered.value())[0].copy()
    var expected = query.collect(engine="cpu")
    assert_true(actual.equals(expected))
    assert_true(observation[].completed_launches.load() == 1)
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var blank = frame.slice(0, 0)
    var schema = blank.lazy().select(expr)
    var empty = plan_parse_decimal(schema)
    assert_true(Bool(empty))
    assert_true(
        execute_parse_decimal(schema, empty.value())[0].equals(
            schema.collect(engine="cpu")
        )
    )


def test_metal_parse_decimal_declines_unsupported_inputs() raises:
    for value in [
        "",
        "1e2",
        "1.235",
        "1..2",
        "€3",
        "999999999999999999999999999999999999999",
    ]:
        var frame = DataFrame([Series("price", StringColumn([value]))])
        var query = frame.lazy().select(col("price").str().to_decimal(scale=2))
        assert_true(not Bool(plan_parse_decimal(query)))
