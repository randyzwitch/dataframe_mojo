"""Fixed-width Int32 array shifts preserve parent and child validity."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.list_reverse_plan import (
    list_reverse_key,
    plan_list_reverse,
)
from dataframe_metal.list_reverse_reduce import execute_list_reverse
from tests.support.metal_outcomes import require_metal


def _sliced_arrays() raises -> DataFrame:
    # Child and parent slices have independent offsets. One null parent
    # has hidden values, while the other owns no physical children.
    var valid = List[Bool](length=18, fill=True)
    valid[5] = False
    valid[9] = False
    var child = Series(
        "item",
        Column[Int32](
            [99, 90, 91, 92, 1, 2, 3, 88, 89, 4, 5, 6, 7, 8, 9, 97, 98, 99],
            valid,
        ),
    ).slice(1, 17)
    var lists = ListColumn([0, 3, 6, 8, 11, 11, 14, 17], child^, [UInt8(0x6B)])
    var arrays = Series("a", lists^).with_dtype(
        DataType.array(DataType.INT32, 3)
    )
    return DataFrame([arrays.slice(1, 5)])


# requires: metal
def test_metal_array_shift_slices_nulls_and_signed_periods() raises:
    _ = require_metal()
    var frame = _sliced_arrays()
    var a = col("a").arr()
    for n in [0, 1, -1, 2, -2, 3, -3, Int.max, Int.min]:
        var query = frame.lazy().select(a.shift(n).alias("moved"))
        var offered = plan_list_reverse(query)
        assert_true(Bool(offered))
        assert_equal(
            list_reverse_key(offered.value()),
            String("array_shift_int32:v1:width=3:period=") + String(n),
        )
        var expected = query.collect(engine="cpu")
        for mapped in [False, True]:
            var actual = execute_list_reverse(query, mapped)[0].copy()
            assert_true(actual.equals(expected))
            var result = actual.column("moved")
            assert_true(result.dtype() == DataType.array(DataType.INT32, 3))
            assert_equal(result.null_count(), 2)
            ref lists = result._data[ListColumn]
            assert_true(lists.is_null(1))
            assert_true(lists.is_null(3))
            assert_equal(len(lists.child()), 9)
    var lag = frame.lazy().select(a.shift().alias("lag"))
    var output = execute_list_reverse(lag)[0].copy()
    var column = output.column("lag")
    ref lists = column._data[ListColumn]
    assert_true(
        lists.child()
        .rename("v")
        .equals(
            Series(
                "v",
                Column[Int32](
                    [0, 1, 0, 0, 0, 5, 0, 7, 8],
                    [False, True, False, False, False, True, False, True, True],
                ),
            )
        )
    )
    var empty = frame.clear().lazy().select(a.shift(-1))
    assert_true(
        execute_list_reverse(empty)[0].equals(empty.collect(engine="cpu"))
    )


# requires: metal
def test_metal_array_shift_public_route_and_budget() raises:
    var runtime = require_metal()
    var frame = _sliced_arrays()
    var query = frame.lazy().select(col("a").arr().shift(-1).alias("next"))
    var expected = query.collect(engine="cpu")
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_list_reverse(query, False)
    assert_equal(stats[].launches.load(), Int64(0))
    query._plan._device_memory_limit = -1
    assert_true(execute_list_reverse(query, False)[0].equals(expected))
    assert_equal(stats[].download_bytes.load(), Int64(9 * 5))


def test_metal_array_shift_declines_composed_and_wide_children() raises:
    var source = _sliced_arrays()
    var a = col("a").arr()
    var composed = source.lazy().select(a.reverse().arr().shift(1))
    assert_false(Bool(plan_list_reverse(composed)))
    var rows: List[Series] = [Series("item", Column[Int64]([1, 2]))]
    var wide = Series("a", ListColumn.from_lists(rows, DataType.INT64)).cast(
        DataType.array(DataType.INT64, 2)
    )
    var frame = DataFrame([wide^])
    assert_false(Bool(plan_list_reverse(frame.lazy().select(a.shift()))))
