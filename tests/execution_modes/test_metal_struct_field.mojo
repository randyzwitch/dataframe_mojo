"""Nullable struct field extraction over sliced validity bitmaps."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, Series, col
from dataframe.storage.nested import StructColumn
from dataframe_metal.struct_field import supports_field, execute_field


# requires: metal
def test_metal_struct_field() raises:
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
    var other = Series("y", Column[Int32]([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]))
    var parent = Series("s", StructColumn([child^, other^], bits^))
    var frame = DataFrame([parent.slice(1, 9)])
    var expr = col("s").struct().field("x").alias("out")
    var query = frame.lazy().select(expr)
    assert_true(supports_field(query))
    var expected = query.collect(engine="cpu")
    assert_true(execute_field(query)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var blank = DataFrame([parent.slice(0, 0)])
    var empty = blank.lazy().select(expr)
    assert_true(supports_field(empty))
    assert_true(execute_field(empty)[0].equals(empty.collect(engine="cpu")))
    var names: List[String] = ["y", "x"]
    for projection in [
        col("s").struct().field(names),
        col("s").struct().unnest(),
    ]:
        var multi = frame.lazy().select(projection)
        assert_true(supports_field(multi))
        var cpu = multi.collect(engine="cpu")
        assert_true(execute_field(multi)[0].equals(cpu))
        var profile = multi.profile(accelerator=require_metal())
        assert_true(profile[0].equals(cpu))
        var end = profile[1].height() - 1
        assert_true(profile[1].item(end, "result_used").bool())
        assert_true(profile[1].item(end, "gpu_completed_launches").int64() >= 2)
    var missing = frame.lazy().select(col("s").struct().field("missing"))
    assert_true(not supports_field(missing))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_field(query)
    var ordered = DataFrame(
        [
            Series("before", Column[Int32]([1, 2, 3, 4, 5, 6, 7, 8, 9])),
            parent.slice(1, 9),
            Series("after", Column[Int32]([9, 8, 7, 6, 5, 4, 3, 2, 1])),
        ]
    )
    var unpack = ordered.lazy().unnest("s")
    assert_true(supports_field(unpack))
    var reference = unpack.collect(engine="cpu")
    assert_true(execute_field(unpack)[0].equals(reference))
    var routed_unpack = unpack.profile(accelerator=require_metal())
    assert_true(routed_unpack[0].equals(reference))
    var last_unpack = routed_unpack[1].height() - 1
    assert_true(routed_unpack[1].item(last_unpack, "result_used").bool())
    assert_true(
        routed_unpack[1].item(last_unpack, "gpu_completed_launches").int64()
        >= 2
    )
    var blank_unpack = blank.lazy().unnest("s")
    assert_true(supports_field(blank_unpack))
    assert_true(
        execute_field(blank_unpack)[0].equals(
            blank_unpack.collect(engine="cpu")
        )
    )
    assert_true(not supports_field(ordered.lazy().unnest("before")))
    assert_true(not supports_field(ordered.lazy().unnest("missing")))
    var clash = DataFrame(
        [parent.slice(1, 9), ordered.column("before").rename("x")]
    )
    assert_true(not supports_field(clash.lazy().unnest("s")))
