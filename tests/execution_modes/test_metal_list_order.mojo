"""Per-parent Int32 ordering with independent direction and null placement."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.list_reverse_plan import (
    plan_list_reverse,
    list_reverse_key,
)
from dataframe_metal.list_reverse_reduce import execute_list_reverse
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_sort_signed_extrema_duplicates_and_nulls() raises:
    _ = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([7, 8, 9])),
        Series(
            "item",
            Column[Int32](
                [Int32.max, 7, 0, Int32.min, 0, 8],
                [True, False, True, True, True, False],
            ),
        ),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([4, 2])),
        Series("item", Column[Int32]([1, 2], [False, False])),
        Series("item", Column[Int32]([-1])),
    ]
    var lists = ListColumn.from_lists(
        rows, DataType.INT32, [True, True, True, False, True, True]
    )
    var frame = DataFrame([Series("x", lists^).slice(1, 5)])
    for descending in [False, True]:
        for nulls_last in [False, True]:
            var query = frame.lazy().select(
                col("x").list().sort(descending, nulls_last).alias("sorted")
            )
            var plan = plan_list_reverse(query)
            assert_true(Bool(plan))
            assert_true("list_sort_int32:" in list_reverse_key(plan.value()))
            var expected = query.collect(engine="cpu")
            for mapped in [True, False]:
                var actual = execute_list_reverse(query, mapped)[0].copy()
                assert_true(actual.equals(expected))
                var result = actual.column("sorted")
                assert_true(result.dtype() == frame.column("x").dtype())
                assert_equal(result.null_count(), 1)
                ref sorted_lists = result._data[ListColumn]
                var start = sorted_lists._start(0)
                var first = Int32.max if descending else Int32.min
                var last = Int32.min if descending else Int32.max
                var values: List[Int32] = [first, 0, 0, last, 0, 0]
                var valid: List[Bool] = [True, True, True, True, False, False]
                if not nulls_last:
                    values = [0, 0, first, 0, 0, last]
                    valid = [False, False, True, True, True, True]
                var known = Series("v", Column[Int32](values^, valid))
                assert_true(
                    sorted_lists.child()
                    .slice(start, 6)
                    .rename("v")
                    .equals(known)
                )
    var empty = frame.clear().lazy().select(col("x").list().sort())
    assert_true(
        execute_list_reverse(empty)[0].equals(empty.collect(engine="cpu"))
    )


# requires: metal
def test_metal_array_sort_preserves_width_and_null_parents() raises:
    var device = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([7, 0, -4], [True, False, True])),
        Series("item", Column[Int32]([1, 2, 3])),
        Series("item", Column[Int32]([2, 0, 2])),
    ]
    var dtype = DataType.array(DataType.INT32, 3)
    var array = Series(
        "a", ListColumn.from_lists(rows, DataType.INT32, [True, False, True])
    ).cast(dtype)
    var frame = DataFrame([array^])
    for descending in [False, True]:
        for nulls_last in [False, True]:
            var query = frame.lazy().select(
                col("a").arr().sort(descending, nulls_last).alias("ordered")
            )
            assert_true(Bool(plan_list_reverse(query)))
            var expected = query.collect(engine="cpu")
            var profile = query.profile(accelerator=device)
            assert_true(profile[0].equals(expected))
            assert_true(profile[0].column("ordered").dtype() == dtype)
            ref report = profile[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


def _sort_source(width: Int) raises -> Series:
    var values = List[Int32]()
    for i in range(width):
        values.append(Int32(width - i))
    var rows: List[Series] = [Series("item", Column[Int32](values^))]
    return Series("x", ListColumn.from_lists(rows, DataType.INT32))


# requires: metal
def test_metal_list_sort_width_boundary_and_reservation() raises:
    _ = require_metal()
    var frame = DataFrame([_sort_source(64)])
    var query = frame.lazy().select(col("x").list().sort())
    assert_true(Bool(plan_list_reverse(query)))
    assert_true(
        execute_list_reverse(query)[0].equals(query.collect(engine="cpu"))
    )
    var limited = frame.lazy().select(col("x").list().sort())
    var observation = ArcPointer(DeviceObservation())
    limited._plan._device_observation = observation
    limited._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_list_reverse(limited)
    assert_equal(observation[].launches.load(), Int64(0))


def test_metal_list_sort_declines_wide_rows_and_floats() raises:
    var rows: List[Series] = [Series("item", Column[Float32]([1, -1, 0]))]
    var floats = Series("x", ListColumn.from_lists(rows, DataType.FLOAT32))
    for source in [_sort_source(65), floats^]:
        var frame = DataFrame([source.copy()])
        var query = frame.lazy().select(col("x").list().sort())
        assert_false(Bool(plan_list_reverse(query)))
        var width = 65 if source.dtype().inner() == DataType.INT32 else 3
        var array = source.cast(DataType.array(source.dtype().inner(), width))
        var fixed = DataFrame([array^])
        var arr_query = fixed.lazy().select(col("x").arr().sort())
        assert_false(Bool(plan_list_reverse(arr_query)))
