"""Direct Int32/Int64 gathers preserve CPU indexing and null semantics."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series, col, StringColumn
from dataframe_metal.gather_values import (
    plan_gather_values,
    execute_gather_values,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_int32_gather_negative_indices_nulls_and_alias() raises:
    var frame = DataFrame(
        [
            Series(
                "v",
                Column[Int32](
                    [10, 0, 30, 40, 50], [True, False, True, True, True]
                ),
            ),
            Series(
                "i",
                Column[Int64](
                    [-1, 0, 1, 99, 2], [True, True, True, False, True]
                ),
            ),
        ]
    )
    var query = frame.lazy().select(col("v").gather(col("i")).alias("picked"))
    assert_true(Bool(plan_gather_values(query)))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(routed[0].item(0, "picked").int32() == 50)
    assert_true(routed[0].item(2, "picked").is_null())
    assert_true(routed[0].item(3, "picked").is_null())


# requires: metal
def test_metal_int64_gather_with_int32_indices_and_sliced_values() raises:
    var frame = DataFrame(
        [
            Series("v", Column[Int64]([100, 200, 300, 400, 500])).slice(1, 4),
            Series("i", Column[Int32]([0, -1, -4, -2])),
        ]
    )
    var query = frame.lazy().select(
        col("v").gather(col("i")).alias("selection")
    )
    assert_true(Bool(plan_gather_values(query)))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    assert_true(routed[0].item(0, "selection").int64() == 200)
    assert_true(routed[0].item(1, "selection").int64() == 500)
    assert_true(routed[0].item(2, "selection").int64() == 200)


# requires: metal
def test_metal_gather_plan_declines_unsupported_value_types() raises:
    var frame = DataFrame(
        [
            Series("v", StringColumn(["a", "b"])),
            Series("i", Column[Int64]([0, 1])),
        ]
    )
    assert_false(
        Bool(plan_gather_values(frame.lazy().select(col("v").gather(col("i")))))
    )


# requires: metal
def test_metal_gather_out_of_bounds_raises_like_cpu() raises:
    for bad in [Int64.min, Int64(-3), Int64(2), Int64.max]:
        var frame = DataFrame(
            [
                Series("v", Column[Int32]([1, 2])),
                Series("i", Column[Int64]([0, bad])),
            ]
        )
        var query = frame.lazy().select(col("v").gather(col("i")))
        with assert_raises(contains="index out of bounds"):
            _ = execute_gather_values(query, False)
        with assert_raises(contains="index out of bounds"):
            _ = query.collect(engine="cpu")
        with assert_raises(contains="index out of bounds"):
            _ = query.collect(accelerator=require_metal())


# requires: metal
def test_metal_gather_uint32_tiled_and_budget() raises:
    var values = List[Int32]()
    var indices = List[UInt32]()
    for i in range(65539):
        values.append(Int32(i))
        indices.append(UInt32(65538 - i))
    var frame = DataFrame(
        [
            Series("v", Column[Int32](values^)),
            Series("i", Column[UInt32](indices^)),
        ]
    )
    var query = frame.lazy().select(col("v").gather(col("i")))
    var result = execute_gather_values(query, False)
    assert_true(result[0].item(0, "v").int32() == 65538)
    assert_true(result[0].item(65536, "v").int32() == 2)
    assert_true(result[0].equals(query.collect(engine="cpu")))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_gather_values(query, False)
