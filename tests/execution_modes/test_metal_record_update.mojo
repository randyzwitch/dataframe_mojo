"""Struct field replacement over sliced validity bitmaps."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, Series, col, field, lit
from dataframe.storage.nested import StructColumn
from dataframe_metal.record_update import supports_update, execute_update


# requires: metal
def test_metal_record_update() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var child = Series(
        "x",
        Column[Int32](
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [True, True, False, True, True, True, True, True, True, True],
        ),
    )
    var bits: List[UInt8] = [0xF7, 0x01]
    var parent = Series("s", StructColumn([child^], bits^))
    var frame = DataFrame([parent.slice(1, 9)])
    var expr = (
        col("s")
        .struct()
        .with_fields([(field("x") + lit(Int32(2))).alias("x")])
        .alias("out")
    )
    var query = frame.lazy().select(expr)
    assert_true(supports_update(query))
    var expected = query.collect(engine="cpu")
    assert_true(execute_update(query)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().select(expr)
    assert_true(supports_update(empty))
    assert_true(execute_update(empty)[0].height() == 0)
    var overflow = (
        col("s")
        .struct()
        .with_fields([(field("x") + lit(Int32.max)).alias("x")])
    )
    assert_true(not supports_update(frame.lazy().select(overflow)))
    assert_true(not supports_update(frame.lazy().select(col("s"))))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_update(query)
