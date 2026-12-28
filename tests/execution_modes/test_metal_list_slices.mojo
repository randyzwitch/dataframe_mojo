"""Direct List(Int32) subranges use the shared device child gather."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_equal, assert_raises
from std.memory import ArcPointer
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.list_reverse_plan import plan_list_reverse
from dataframe_metal.list_reverse_reduce import execute_list_reverse
from tests.support.metal_outcomes import require_metal


def _sliced_lists() raises -> DataFrame:
    var rows: List[Series] = [
        Series("item", Column[Int32]([77, 88])),
        Series(
            "item",
            Column[Int32](
                [10, 11, 12, 13, 14], [True, False, True, True, True]
            ),
        ),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([15, 16])),
        Series("item", Column[Int32]([17])),
        Series("item", Column[Int32]([18, 19, 20], [False, True, False])),
        Series("item", Column[Int32]([21])),
    ]
    var data = ListColumn.from_lists(
        rows, DataType.INT32, [True, True, True, False, True, True, True]
    )
    return DataFrame([Series("xs", data^).slice(1, 5)])


# requires: metal
def test_metal_list_slice_clips_both_bounds_and_preserves_nulls() raises:
    _ = require_metal()
    var frame = _sliced_lists()
    var xs = col("xs").list()
    for expr in [
        xs.slice(1, 2),
        xs.slice(1),
        xs.slice(-2),
        xs.slice(-3, 1),
        xs.slice(-7, 4),
        xs.slice(-20, 2),
        xs.slice(50, 1),
        xs.slice(Int.min, Int.max),
        xs.slice(Int.max),
        xs.head(-1),
        xs.tail(-1),
        xs.slice(0, 0),
        xs.head(),
        xs.tail(),
        xs.head(2),
        xs.tail(2),
        xs.head(0),
        xs.tail(0),
        xs.head(20),
        xs.tail(20),
    ]:
        var query = frame.lazy().select(expr.alias("part"))
        var plan = plan_list_reverse(query)
        assert_true(Bool(plan))
        assert_true(plan.value().sliced)
        var expected = query.collect(engine="cpu")
        for mapped in [True, False]:
            var actual = execute_list_reverse(query, mapped)[0].copy()
            assert_true(actual.equals(expected))
            assert_equal(actual.column("part").null_count(), 1)
        var empty = frame.clear().lazy().select(expr.alias("part"))
        assert_true(
            execute_list_reverse(empty)[0].equals(empty.collect(engine="cpu"))
        )
    # For a five-element row, [-7, -7+4) clips to [0, 2), not [0, 4).
    var clipped = frame.lazy().select(xs.slice(-7, 4).alias("p"))
    var answer = execute_list_reverse(clipped)[0].copy()
    var selected = answer.column("p")
    ref lists = selected._data[ListColumn]
    var actual = lists.child()
    assert_true(
        actual.rename("x").equals(
            Series("x", Column[Int32]([10, 0], [True, False]))
        )
    )


# requires: metal
def test_metal_list_tail_multiblock_public_route_and_budget() raises:
    var runtime = require_metal()
    var rows = List[Series]()
    for i in range(320):
        if i % 5 == 0:
            rows.append(Series("item", Column[Int32]([])))
        else:
            rows.append(
                Series("item", Column[Int32]([Int32(i), -1, 2, Int32(i + 1)]))
            )
    var frame = DataFrame(
        [Series("xs", ListColumn.from_lists(rows, DataType.INT32))]
    )
    var query = frame.lazy().select(col("xs").list().tail(3).alias("tail"))
    var expected = query.collect(engine="cpu")
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var seen = ArcPointer(DeviceObservation())
    query._plan._device_observation = seen
    query._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_list_reverse(query, False)
    assert_equal(seen[].launches.load(), Int64(0))
    query._plan._device_memory_limit = -1
    assert_true(execute_list_reverse(query, False)[0].equals(expected))
    assert_equal(seen[].download_bytes.load(), Int64(256 * 3 * 5))


def test_metal_list_slice_rejects_unsupported_layouts_and_invalid_length() raises:
    var frame = _sliced_lists()
    var xs = col("xs").list()
    assert_false(Bool(plan_list_reverse(frame.lazy().select(xs.slice(1, -2)))))
    assert_false(Bool(plan_list_reverse(frame.lazy().select(xs.head(-2)))))
    assert_false(
        Bool(plan_list_reverse(frame.lazy().select(xs.slice(1, Int.max))))
    )
    assert_false(
        Bool(
            plan_list_reverse(frame.lazy().select(xs.reverse().list().tail(2)))
        )
    )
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
    assert_false(Bool(plan_list_reverse(wide.lazy().select(xs.head()))))
    var source = frame.column("xs")
    var chunks = DataFrame(
        [Series._from_chunks([source.slice(0, 2), source.slice(2, 3)])]
    )
    if chunks.column("xs").is_chunked():
        assert_false(Bool(plan_list_reverse(chunks.lazy().select(xs.tail(1)))))
