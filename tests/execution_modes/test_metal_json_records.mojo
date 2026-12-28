"""JSON records with signed numbers, missing fields and null parents."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, Series, col
from dataframe.storage.nested import StructColumn
from dataframe_metal.json_records import supports_json, execute_json


# requires: metal
def test_metal_json_records() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var child = Series(
        "x",
        Column[Int32](
            [0, Int32.min, 2, 3, 4, 5, 6, 7, 8, 9],
            [True, True, False, True, True, True, True, True, True, True],
        ),
    )
    var bits: List[UInt8] = [0xF7, 0x01]
    var parent = Series(
        "s", StructColumn([child.copy(), child.rename("income")], bits^)
    )
    var frame = DataFrame([parent.slice(1, 9)])
    var expr = col("s").struct().json_encode().alias("out")
    var query = frame.lazy().select(expr)
    assert_true(supports_json(query))
    var expected = query.collect(engine="cpu")
    assert_true(execute_json(query)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var blank = DataFrame([parent.slice(0, 0)])
    var empty = blank.lazy().select(expr)
    assert_true(supports_json(empty))
    assert_true(execute_json(empty)[0].height() == 0)
    var escaped = DataFrame(
        [
            Series(
                "s",
                StructColumn(
                    [child.rename('bad"name')], [UInt8(255), UInt8(3)]
                ),
            )
        ]
    )
    assert_true(not supports_json(escaped.lazy().select(expr)))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_json(query)
