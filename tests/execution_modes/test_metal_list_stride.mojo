"""Per-list Int32 striding uses the device child gather in source order."""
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


def _input() raises -> DataFrame:
    var rows: List[Series] = [
        Series("item", Column[Int32]([91, 92, 93])),
        Series(
            "item",
            Column[Int32](
                [1, 2, 3, 4, 5, 6], [True, True, True, False, True, True]
            ),
        ),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([7, 8])),
        Series("item", Column[Int32]([9])),
        Series("item", Column[Int32]([10, 11, 12, 13, 14])),
        Series("item", Column[Int32]([15, 16])),
        Series("item", Column[Int32]([98, 99])),
    ]
    var lists = ListColumn.from_lists(
        rows,
        DataType.INT32,
        [True, True, True, False, True, True, True, True],
    )
    return DataFrame([Series("xs", lists^).slice(1, 6)])


# requires: metal
def test_metal_list_gather_every_nullable_slices_and_clipping() raises:
    _ = require_metal()
    var frame = _input()
    var xs = col("xs").list()
    for expr in [
        xs.gather_every(1),
        xs.gather_every(2),
        xs.gather_every(2, offset=1),
        xs.gather_every(3, offset=2),
        xs.gather_every(2, offset=4),
        xs.gather_every(1, offset=5),
        xs.gather_every(50, offset=1),
        xs.gather_every(Int(UInt32.max)),
        xs.gather_every(3, offset=Int.max),
    ]:
        var query = frame.lazy().select(expr.alias("taken"))
        var offered = plan_list_reverse(query)
        assert_true(Bool(offered))
        assert_true(
            "list_gather_every_int32:" in list_reverse_key(offered.value())
        )
        var expected = query.collect(engine="cpu")
        for mapped in [True, False]:
            var actual = execute_list_reverse(query, mapped)
            assert_true(actual[0].equals(expected))
            assert_equal(actual[0].column("taken").null_count(), 1)
    var pairs = frame.lazy().select(xs.gather_every(2, 1).alias("taken"))
    var result = execute_list_reverse(pairs)[0].copy()
    var selected = result.column("taken")
    ref lists = selected._data[ListColumn]
    assert_true(
        lists.child()
        .rename("x")
        .equals(
            Series(
                "x",
                Column[Int32](
                    [2, 0, 6, 11, 13, 16], [True, False, True, True, True, True]
                ),
            )
        )
    )
    var empty = frame.clear().lazy().select(xs.gather_every(2))
    assert_true(
        execute_list_reverse(empty)[0].equals(empty.collect(engine="cpu"))
    )


# requires: metal
def test_metal_list_gather_every_routes_and_enforces_budget() raises:
    var device = require_metal()
    var rows = List[Series]()
    for i in range(257):
        rows.append(Series("item", Column[Int32]([Int32(i), -1, Int32(i + 1)])))
    var frame = DataFrame(
        [Series("xs", ListColumn.from_lists(rows, DataType.INT32))]
    )
    var query = frame.lazy().select(
        col("xs").list().gather_every(2).alias("stride")
    )
    var expected = query.collect(engine="cpu")
    var profile = query.profile(accelerator=device)
    assert_true(profile[0].equals(expected))
    ref report = profile[1]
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
    assert_equal(stats[].download_bytes.load(), Int64(257 * 2 * 5))


def test_metal_list_gather_every_declines_invalid_steps_and_other_children() raises:
    var frame = _input()
    var xs = col("xs").list()
    for step in [0, -1]:
        var bad = frame.lazy().select(xs.gather_every(step))
        assert_false(Bool(plan_list_reverse(bad)))
        with assert_raises(contains="positive step"):
            _ = bad.collect(engine="cpu")
    var negative = frame.lazy().select(xs.gather_every(3, offset=-1))
    assert_false(Bool(plan_list_reverse(negative)))
    with assert_raises(contains="nonnegative offset"):
        _ = negative.collect(engine="cpu")
    assert_false(
        Bool(
            plan_list_reverse(
                frame.lazy().select(xs.gather_every(Int(UInt32.max) + 1))
            )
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
    assert_false(
        Bool(plan_list_reverse(wide.lazy().select(xs.gather_every(1))))
    )
