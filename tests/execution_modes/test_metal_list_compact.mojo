"""Int32 list null removal preserves parent validity and stable child order."""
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


def _sliced_payload() raises -> DataFrame:
    # A sliced child with an independent bitmap origin. The null parent
    # owns three physically valid children which must never reach output.
    var data = Series(
        "item",
        Column[Int32](
            [88, 9, 9, 1, 0, 3, 0, 999, 999, 999, 7, 8, 10, 11, 12, 13, 99, 88],
            [
                True,
                True,
                True,
                True,
                False,
                True,
                False,
                True,
                True,
                True,
                False,
                False,
                False,
                True,
                True,
                True,
                True,
                True,
            ],
        ),
    ).slice(1, 16)
    var lists = ListColumn(
        [0, 2, 6, 9, 9, 11, 14, 15, 16], data^, [UInt8(0xFB)]
    )
    return DataFrame([Series("xs", lists^).slice(1, 6)])


# requires: metal
def test_metal_drop_nulls_lists_hidden_children_and_nonbyte_slice() raises:
    _ = require_metal()
    var frame = _sliced_payload()
    var query = frame.lazy().select(
        col("xs").list().drop_nulls().alias("clean")
    )
    var plan = plan_list_reverse(query)
    assert_true(Bool(plan))
    assert_equal(
        list_reverse_key(plan.value()), String("list_drop_nulls_int32:v1")
    )
    var expected = query.collect(engine="cpu")
    for mapped in [False, True]:
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        var actual = execute_list_reverse(query, mapped)[0].copy()
        assert_true(actual.equals(expected))
        var output = actual.column("clean")
        ref lists = output._data[ListColumn]
        assert_equal(output.null_count(), 1)
        assert_true(lists.is_null(1))
        assert_equal(lists._end(1), lists._start(1))
        assert_true(not lists.is_null(2))
        assert_true(not lists.is_null(3))
        assert_equal(lists._end(3), lists._start(3))
        var elements = lists.child()
        assert_equal(elements.null_count(), 0)
        assert_true(
            elements.rename("item").equals(
                Series("item", Column[Int32]([1, 3, 11, 12, 13]))
            )
        )
        assert_equal(observed[].completed_launches.load(), Int64(2))
        # Only per-list counts and the surviving values cross back.
        assert_equal(observed[].download_bytes.load(), Int64(6 * 4 + 5 * 4))


# requires: metal
def test_metal_drop_nulls_long_lists_tile_order_profile_and_limits() raises:
    var device = require_metal()
    var values = List[Int32]()
    var valid = List[Bool]()
    for i in range(1027):
        values.append(Int32(i - 512))
        valid.append(i % 3 != 1 and (i < 128 or i >= 512))
    var rows: List[Series] = [
        Series("item", Column[Int32](values^, valid)),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([Int32.min, 1, Int32.max])),
    ]
    var frame = DataFrame(
        [Series("xs", ListColumn.from_lists(rows, DataType.INT32))]
    )
    var query = frame.lazy().select(col("xs").list().drop_nulls())
    var expected = query.collect(engine="cpu")
    var routed = query.profile(accelerator=device)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() >= 2)
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_list_reverse(query, False)
    assert_equal(stats[].launches.load(), Int64(0))
    query._plan._device_memory_limit = -1
    assert_true(execute_list_reverse(query, False)[0].equals(expected))


# requires: metal
def test_metal_drop_nulls_empty_outputs_and_nonnullable_input() raises:
    _ = require_metal()
    var expr = col("xs").list().drop_nulls()
    for valid in [False, True]:
        var rows: List[Series] = [
            Series("item", Column[Int32]([4, 5], [valid, valid])),
            Series("item", Column[Int32]([])),
            Series("item", Column[Int32]([9], [valid])),
        ]
        var frame = DataFrame(
            [Series("xs", ListColumn.from_lists(rows, DataType.INT32))]
        )
        var q = frame.lazy().select(expr)
        assert_true(Bool(plan_list_reverse(q)))
        var observed = ArcPointer(DeviceObservation())
        q._plan._device_observation = observed
        var actual = execute_list_reverse(q)[0].copy()
        assert_true(actual.equals(q.collect(engine="cpu")))
        assert_equal(
            observed[].completed_launches.load(), Int64(2 if valid else 1)
        )
        var empty = frame.clear().lazy().select(expr)
        assert_true(
            execute_list_reverse(empty)[0].equals(empty.collect(engine="cpu"))
        )


def test_metal_drop_nulls_rejects_other_inner_types_and_composed_inputs() raises:
    var frame = _sliced_payload()
    var x = col("xs").list()
    var wide = DataFrame(
        [
            Series(
                "xs",
                ListColumn.from_lists(
                    [Series("item", Column[Int64]([1, 2]))], DataType.INT64
                ),
            )
        ]
    )
    assert_false(Bool(plan_list_reverse(wide.lazy().select(x.drop_nulls()))))
    assert_false(
        Bool(
            plan_list_reverse(
                frame.lazy().select(x.reverse().list().drop_nulls())
            )
        )
    )
