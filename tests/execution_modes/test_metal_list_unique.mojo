"""Distinct child counts on bounded Int32 lists and fixed arrays."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.list_positions import (
    execute_list_position,
    plan_list_position,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_unique_null_class_and_empty_rows() raises:
    var device = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([7, 8, 9])),
        Series(
            "item",
            Column[Int32](
                [Int32.min, 0, Int32.max, 1, Int32.min, Int32.max],
                [True, False, True, False, True, True],
            ),
        ),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([1, 2], [False, False])),
        Series("item", Column[Int32]([1, 2])),
        Series("item", Column[Int32]([0, 0, 1])),
    ]
    var lists = ListColumn.from_lists(
        rows, DataType.INT32, [True, True, True, True, False, True]
    )
    var frame = DataFrame([Series("x", lists^).slice(1, 5)])
    var expr = col("x").list().n_unique().alias("n")
    var query = frame.lazy().select(expr)
    assert_true(Bool(plan_list_position(query)))
    var expected = query.collect(engine="cpu")
    var profile = query.profile(accelerator=device)
    ref actual = profile[0]
    assert_true(actual.equals(expected))
    assert_true(actual.column("n").dtype() == DataType.INT64)
    assert_equal(actual.item(0, "n").int64(), Int64(3))
    assert_equal(actual.item(1, "n").int64(), Int64(0))
    assert_equal(actual.item(2, "n").int64(), Int64(1))
    assert_true(actual.item(3, "n").is_null())
    assert_equal(actual.item(4, "n").int64(), Int64(2))
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)

    for length in [0, 1]:
        var window = frame.slice(1, length)
        var subset = window.lazy().select(expr)
        var result = execute_list_position(subset)[0].copy()
        assert_true(result.column("n").dtype() == DataType.INT64)
        assert_true(result.equals(subset.collect(engine="cpu")))


# requires: metal
def test_metal_array_unique_parent_and_child_validity() raises:
    _ = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([1, 1, 1])),
        Series("item", Column[Int32]([1, 2, 3])),
        Series("item", Column[Int32]([5, 5, 5], [False, True, False])),
    ]
    var arrays = Series(
        "a", ListColumn.from_lists(rows, DataType.INT32, [True, False, True])
    ).cast(DataType.array(DataType.INT32, 3))
    var frame = DataFrame([arrays^])
    var query = frame.lazy().select(col("a").arr().n_unique().alias("n"))
    assert_true(Bool(plan_list_position(query)))
    var actual = execute_list_position(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_true(actual.column("n").dtype() == DataType.INT64)
    assert_equal(actual.item(0, "n").int64(), Int64(1))
    assert_true(actual.item(1, "n").is_null())
    assert_equal(actual.item(2, "n").int64(), Int64(2))


def _wide_lists(width: Int, count: Int) raises -> Series:
    var rows = List[Series]()
    for _ in range(count):
        var values = List[Int32]()
        for item in range(width):
            values.append(Int32(item))
        rows.append(Series("item", Column[Int32](values^)))
    return Series("x", ListColumn.from_lists(rows, DataType.INT32))


# requires: metal
def test_metal_list_unique_width_boundary_and_memory_limit() raises:
    _ = require_metal()
    var frame = DataFrame([_wide_lists(64, 64)])
    var query = frame.lazy().select(col("x").list().n_unique().alias("n"))
    var observation = ArcPointer(DeviceObservation())
    query._plan._device_observation = observation
    query._plan._device_memory_limit = 1024
    var actual = execute_list_position(query)[0].copy()
    assert_true(observation[].completed_launches.load() > 1)
    assert_true(observation[].peak_reserved_bytes.load() <= 1024)
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_equal(actual.item(63, "n").int64(), Int64(64))

    var reject = frame.lazy().select(col("x").list().n_unique())
    observation = ArcPointer(DeviceObservation())
    reject._plan._device_observation = observation
    reject._plan._device_memory_limit = 64
    with assert_raises(contains="budget"):
        _ = execute_list_position(reject)
    assert_equal(observation[].launches.load(), Int64(0))


def test_metal_list_unique_declines_wide_rows_and_int64_children() raises:
    var wide = _wide_lists(65, 1)
    var rows: List[Series] = [Series("item", Column[Int64]([1, 1]))]
    var other = Series("x", ListColumn.from_lists(rows, DataType.INT64))
    for source in [wide^, other^]:
        var frame = DataFrame([source.copy()])
        var query = frame.lazy().select(col("x").list().n_unique())
        assert_false(Bool(plan_list_position(query)))
        var width = 65 if source.dtype().inner() == DataType.INT32 else 2
        var array = source.cast(DataType.array(source.dtype().inner(), width))
        var fixed = DataFrame([array^])
        var array_query = fixed.lazy().select(col("x").arr().n_unique())
        assert_false(Bool(plan_list_position(array_query)))
