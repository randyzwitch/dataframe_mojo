"""Direct LazyFrame row-index generation runs on Metal and preserves payloads."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, StringColumn
from dataframe_metal.row_index import plan_row_index, execute_row_index
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_row_index_offset_and_host_payload_columns() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Int32]([8, 0, 4, 7], [True, False, True, True])),
            Series("label", StringColumn(["a", "b", "c", "d"])),
        ]
    ).slice(1, 3)
    var query = frame.lazy().with_row_index("row", offset=41)
    assert_true(Bool(plan_row_index(query)))
    var routed = query.profile(accelerator=require_metal())
    var expected = frame.with_row_index("row", offset=41)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(routed[0].item(0, "row").int64() == 41)
    assert_true(routed[0].item(1, "row").int64() == 42)
    assert_true(routed[0].item(0, "x").is_null())
    assert_true(routed[0].item(1, "label").string() == "c")


# requires: metal
def test_metal_row_index_declines_overflow_and_ordered_indices() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 2]))])
    var overflow = frame.lazy().with_row_index("row", offset=Int64.max)
    assert_false(Bool(plan_row_index(overflow)))
    var ordered = frame.lazy().with_row_index("row", order_by="x")
    assert_false(Bool(plan_row_index(ordered)))


# requires: metal
def test_metal_row_index_tiled_generation_no_payload_upload() raises:
    from std.memory import ArcPointer
    from std.testing import assert_equal, assert_raises
    from dataframe.execution_observation import DeviceObservation

    _ = require_metal()
    var frame = DataFrame([Series("x", Column[Int32]([1, 2, 3, 4, 5]))])
    var query = frame.lazy().with_row_index(offset=-2)
    query._plan._device_memory_limit = 32
    var seen = ArcPointer(DeviceObservation())
    query._plan._device_observation = seen
    var result = execute_row_index(query)
    assert_true(
        result[0]
        .column("index")
        .equals(Series("index", Column[Int64]([-2, -1, 0, 1, 2])))
    )
    assert_equal(seen[].completed_launches.load(), Int64(3))
    assert_equal(seen[].upload_bytes.load(), Int64(0))
    assert_equal(seen[].download_bytes.load(), Int64(40))
    query._plan._device_memory_limit = 15
    with assert_raises(contains="budget"):
        _ = execute_row_index(query)
    var empty = frame.clear().lazy().with_row_index()
    assert_equal(execute_row_index(empty)[0].height(), 0)
