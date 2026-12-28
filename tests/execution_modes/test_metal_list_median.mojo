"""Bounded Int32 list and array medians with an exact Float64 host finish."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_median_sliced_nulls_ties_and_extremes() raises:
    var device = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([99, 98, 97])),
        Series("item", Column[Int32]([Int32.max, Int32.min])),
        Series(
            "item",
            Column[Int32]([0, 9, 9, 0, 1], [False, True, True, False, True]),
        ),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([4, 2])),
        Series("item", Column[Int32]([1, 2], [False, False])),
        Series("item", Column[Int32]([Int32.min, Int32.min])),
        Series("item", Column[Int32]([Int32.max, Int32.max])),
        Series("item", Column[Int32]([7, 8], [False, True])),
        Series("item", Column[Int32]([4, 7, 1, 4, 5, 4])),
    ]
    var lists = ListColumn.from_lists(
        rows,
        DataType.INT32,
        [True, True, True, True, False, True, True, True, True, True],
    )
    var frame = DataFrame([Series("x", lists^).slice(1, 9)])
    var expr = col("x").list().median().alias("m")
    var query = frame.lazy().select(expr)
    assert_true(Bool(plan_list_position(query)))
    var actual = execute_list_position(query)[0].copy()
    var expected = query.collect(engine="cpu")
    assert_true(actual.equals(expected))
    var routed = query.profile(accelerator=device)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(actual.column("m").dtype() == DataType.FLOAT64)
    assert_equal(actual.item(0, "m").float64(), Float64(-0.5))
    assert_equal(actual.item(1, "m").float64(), Float64(9))
    for row in [2, 3, 4]:
        assert_true(actual.item(row, "m").is_null())
    assert_equal(actual.item(5, "m").float64(), Float64(Int32.min))
    assert_equal(actual.item(6, "m").float64(), Float64(Int32.max))
    assert_equal(actual.item(7, "m").float64(), Float64(8))
    assert_equal(actual.item(8, "m").float64(), Float64(4))

    for length in [0, 1]:
        var subset = frame.slice(2, length)
        var empty = subset.lazy().select(expr)
        var result = execute_list_position(empty)[0].copy()
        assert_true(result.column("m").dtype() == DataType.FLOAT64)
        assert_true(result.equals(empty.collect(engine="cpu")))


# requires: metal
def test_metal_array_median_public_route_ignores_null_children() raises:
    var device = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([9, 1, -2, 8])),
        Series("item", Column[Int32]([2, 4, 5, 9], [True, False, True, True])),
        Series("item", Column[Int32]([2, 3, 5, 6])),
    ]
    var arrays = Series(
        "a", ListColumn.from_lists(rows, DataType.INT32, [True, True, False])
    ).cast(DataType.array(DataType.INT32, 4))
    var frame = DataFrame([arrays^])
    var query = frame.lazy().select(col("a").arr().median().alias("m"))
    assert_true(Bool(plan_list_position(query)))
    var expected = query.collect(engine="cpu")
    assert_true(execute_list_position(query)[0].equals(expected))
    var profile = query.profile(accelerator=device)
    assert_true(profile[0].equals(expected))
    assert_true(profile[0].column("m").dtype() == DataType.FLOAT64)
    assert_equal(profile[0].item(0, "m").float64(), Float64(4.5))
    assert_equal(profile[0].item(1, "m").float64(), Float64(5))
    assert_true(profile[0].item(2, "m").is_null())
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


def _descending_lists(width: Int, count: Int) raises -> Series:
    var rows = List[Series]()
    for row in range(count):
        var values = List[Int32]()
        for i in range(width):
            values.append(Int32(width - i + row))
        rows.append(Series("item", Column[Int32](values^)))
    return Series("x", ListColumn.from_lists(rows, DataType.INT32))


# requires: metal
def test_metal_list_median_width_boundary_and_window_budget() raises:
    _ = require_metal()
    var frame = DataFrame([_descending_lists(64, 19)])
    var query = frame.lazy().select(col("x").list().median().alias("m"))
    var observation = ArcPointer(DeviceObservation())
    query._plan._device_observation = observation
    query._plan._device_memory_limit = 2048
    var result = execute_list_position(query)[0].copy()
    assert_true(observation[].completed_launches.load() > 1)
    assert_true(observation[].peak_reserved_bytes.load() <= 2048)
    assert_true(result.equals(query.collect(engine="cpu")))
    assert_equal(result.item(0, "m").float64(), Float64(32.5))
    var limited = frame.lazy().select(col("x").list().median())
    observation = ArcPointer(DeviceObservation())
    limited._plan._device_observation = observation
    limited._plan._device_memory_limit = 64
    with assert_raises(contains="budget"):
        _ = execute_list_position(limited)
    assert_equal(observation[].launches.load(), Int64(0))


def test_metal_list_median_declines_wide_rows_and_floats() raises:
    var rows: List[Series] = [Series("item", Column[Float32]([1, -1, 0]))]
    var floats = Series("x", ListColumn.from_lists(rows, DataType.FLOAT32))
    for source in [_descending_lists(65, 1), floats^]:
        var frame = DataFrame([source.copy()])
        var query = frame.lazy().select(col("x").list().median())
        assert_false(Bool(plan_list_position(query)))
        var width = 65 if source.dtype().inner() == DataType.INT32 else 3
        var array = source.cast(DataType.array(source.dtype().inner(), width))
        var fixed = DataFrame([array^])
        var arr_query = fixed.lazy().select(col("x").arr().median())
        assert_false(Bool(plan_list_position(arr_query)))
