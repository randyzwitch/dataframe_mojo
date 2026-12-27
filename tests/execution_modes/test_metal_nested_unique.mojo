"""Stable bounded Int32 list and array unique projections."""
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


def _sliced_unique_rows() raises -> DataFrame:
    var valid = List[Bool](length=21, fill=True)
    for at in [5, 8, 13, 14, 15]:
        valid[at] = False
    var child = Series(
        "item",
        Column[Int32](
            [
                90,
                91,
                92,
                93,
                5,
                9,
                5,
                Int32.min,
                1,
                2,
                6,
                7,
                8,
                0,
                1,
                2,
                Int32.max,
                Int32.max,
                Int32.min,
                Int32.min,
                88,
            ],
            valid,
        ),
    ).slice(1, 20)
    # Independent parent and child bitmap offsets, including hidden values
    # under a null parent between an empty and an all-null list.
    var lists = ListColumn([0, 3, 9, 9, 12, 15, 19, 20], child^, [UInt8(0x77)])
    return DataFrame([Series("x", lists^).slice(1, 5)])


# requires: metal
def test_metal_list_unique_stable_compaction_slices_and_null_classes() raises:
    _ = require_metal()
    var frame = _sliced_unique_rows()
    for ordered in [True, False]:
        var expr = col("x").list().unique(maintain_order=ordered).alias("items")
        var query = frame.lazy().select(expr)
        assert_true(Bool(plan_list_position(query)))
        var actual = execute_list_position(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        var result = actual.column("items")
        assert_true(result.dtype() == DataType.list(DataType.INT32))
        var lists = result.list_column()
        assert_equal(lists._end(0), 4)
        assert_equal(lists._end(1), 4)
        assert_false(lists.is_null(1))
        assert_equal(lists._end(2), 4)
        assert_true(lists.is_null(2))
        assert_equal(lists._end(3), 5)
        assert_equal(lists._end(4), 7)
        var expected = Series(
            "item",
            Column[Int32](
                [5, 0, Int32.min, 2, 0, Int32.max, Int32.min],
                [True, False, True, True, False, True, True],
            ),
        )
        assert_true(lists.child().rename("item").equals(expected))

        for length in [0, 1]:
            var window = frame.slice(1, length)
            var empty = window.lazy().select(expr)
            var nested = execute_list_position(empty)[0].copy()
            assert_true(nested.equals(empty.collect(engine="cpu")))
            assert_true(
                nested.column("items").dtype() == DataType.list(DataType.INT32)
            )


# requires: metal
def test_metal_array_unique_becomes_list_public_placement() raises:
    var device = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([7, 3, 7, 1])),
        Series("item", Column[Int32]([5, 5, 5, 5])),
        Series("item", Column[Int32]([2, 7, 2, 1], [False, True, False, True])),
        Series("item", Column[Int32]([8, 8, 8, 8])),
    ]
    var source = Series(
        "a",
        ListColumn.from_lists(rows, DataType.INT32, [True, False, True, True]),
    ).cast(DataType.array(DataType.INT32, 4))
    var frame = DataFrame([source.slice(1, 3)])
    for ordered in [True, False]:
        var query = frame.lazy().select(
            col("a").arr().unique(maintain_order=ordered).alias("u")
        )
        assert_true(Bool(plan_list_position(query)))
        var expected = query.collect(engine="cpu")
        assert_true(execute_list_position(query)[0].equals(expected))
        var profile = query.profile(accelerator=device)
        assert_true(profile[0].equals(expected))
        assert_true(
            profile[0].column("u").dtype() == DataType.list(DataType.INT32)
        )
        ref report = profile[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var empty = frame.clear().lazy().select(col("a").arr().unique().alias("u"))
    var output = execute_list_position(empty)[0].copy()
    assert_true(output.column("u").dtype() == DataType.list(DataType.INT32))
    assert_true(output.equals(empty.collect(engine="cpu")))


def _wide_unique_input(width: Int, count: Int) raises -> Series:
    var rows = List[Series]()
    for row in range(count):
        var values = List[Int32]()
        for i in range(width):
            # Distinct across both SIMD groups or repeated across the midpoint.
            values.append(Int32(i if row % 2 == 0 else i % 32))
        rows.append(Series("item", Column[Int32](values^)))
    return Series("x", ListColumn.from_lists(rows, DataType.INT32))


# requires: metal
def test_metal_list_unique_windows_preflight_payload_and_staging() raises:
    var device = require_metal()
    var source = _wide_unique_input(64, 8)
    var frame = DataFrame([source.slice(0, 4).append(source.slice(4, 4))])
    var expr = col("x").list().unique(maintain_order=True).alias("u")
    var query = frame.lazy().select(expr)
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 2048
    var actual = execute_list_position(query)[0].copy()
    var expected = query.collect(engine="cpu")
    assert_true(actual.equals(expected))
    assert_true(stats[].completed_launches.load() > 1)
    assert_true(stats[].peak_reserved_bytes.load() <= 2048)
    var public = frame.lazy().select(expr)
    var routed = public.profile(accelerator=device)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)

    var reject = frame.lazy().select(expr)
    stats = ArcPointer(DeviceObservation())
    reject._plan._device_observation = stats
    # The input and n_unique scalar would fit, but compacted output plus
    # download staging for all 64 children cannot.
    reject._plan._device_memory_limit = 1024
    with assert_raises(contains="budget"):
        _ = execute_list_position(reject)
    assert_equal(stats[].launches.load(), Int64(0))


def test_metal_nested_unique_declines_wide_and_non_int32() raises:
    var rows: List[Series] = [Series("item", Column[Int64]([9, 7, 9]))]
    var wide = _wide_unique_input(65, 1)
    var other = Series("x", ListColumn.from_lists(rows, DataType.INT64))
    for source in [wide^, other^]:
        var frame = DataFrame([source.copy()])
        var query = frame.lazy().select(col("x").list().unique())
        assert_false(Bool(plan_list_position(query)))
        var width = 65 if source.dtype().inner() == DataType.INT32 else 3
        var array = source.cast(DataType.array(source.dtype().inner(), width))
        var fixed = DataFrame([array^])
        var arr_query = fixed.lazy().select(col("x").arr().unique())
        assert_false(Bool(plan_list_position(arr_query)))
