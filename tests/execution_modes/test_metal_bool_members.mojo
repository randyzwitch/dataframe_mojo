"""Boolean list and array searches over packed child data and validity."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import (
    BoolColumn,
    DataFrame,
    DataType,
    ListColumn,
    Series,
    col,
    lit,
    null,
)
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)
from tests.support.metal_outcomes import require_metal


def _sliced_bool_lists() raises -> DataFrame:
    # Logical row zero starts three bits into the original child buffer.
    # One all-null row and one null parent hold nonempty physical spans.
    var valid = List[Bool](length=17, fill=True)
    for i in [5, 8, 9, 10, 14]:
        valid[i] = False
    var values: List[Bool] = [
        False,
        True,
        True,
        False,
        True,
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        True,
        False,
        False,
    ]
    var child = Series("item", BoolColumn(values^, valid^)).slice(1, 16)
    var lists = ListColumn([0, 2, 7, 7, 10, 12, 16], child^, [UInt8(0x2F)])
    return DataFrame([Series("x", lists^).slice(1, 5)])


# requires: metal
def test_metal_bool_list_members_sliced_bitmaps_and_null_classes() raises:
    _ = require_metal()
    var frame = _sliced_bool_lists()
    var xs = col("x").list()
    for target in [
        lit(True),
        lit(False),
        null(DataType.BOOL),
        null(DataType.NULL),
    ]:
        var has = frame.lazy().select(xs.contains(target).alias("has"))
        var count = frame.lazy().select(xs.count_matches(target).alias("n"))
        var plan = plan_list_position(has)
        assert_true(Bool(plan))
        assert_true(Bool(plan_list_position(count)))
        var flags = execute_list_position(has)[0].copy()
        var counts = execute_list_position(count)[0].copy()
        assert_true(flags.equals(has.collect(engine="cpu")))
        assert_true(counts.equals(count.collect(engine="cpu")))
        assert_true(flags.column("has").dtype() == DataType.BOOL)
        assert_true(counts.column("n").dtype() == DataType.UINT32)
        assert_true(flags.item(0, "has").bool())
        assert_false(flags.item(1, "has").bool())
        assert_equal(counts.item(1, "n").uint32(), UInt32(0))
        assert_true(flags.item(3, "has").is_null())
        assert_true(counts.item(3, "n").is_null())
        if plan.value().target_null:
            assert_equal(counts.item(0, "n").uint32(), UInt32(1))
            assert_true(flags.item(2, "has").bool())
            assert_equal(counts.item(2, "n").uint32(), UInt32(3))
        else:
            assert_equal(counts.item(0, "n").uint32(), UInt32(2))
            assert_false(flags.item(2, "has").bool())
            assert_equal(counts.item(2, "n").uint32(), UInt32(0))

    # Any/all share the compact upload but retain a one-byte output.
    for expr in [xs.any(), xs.all(), xs.contains(False)]:
        var query = frame.lazy().select(expr)
        assert_true(
            execute_list_position(query)[0].equals(query.collect(engine="cpu"))
        )
    for length in [0, 1]:
        var empty = frame.slice(1, length)
        var query = empty.lazy().select(xs.count_matches(lit(False)).alias("n"))
        var result = execute_list_position(query)[0].copy()
        assert_true(result.equals(query.collect(engine="cpu")))
        assert_true(result.column("n").dtype() == DataType.UINT32)


# requires: metal
def test_metal_bool_members_public_list_and_fixed_array() raises:
    var runtime = require_metal()
    var rows: List[Series] = [
        Series("item", BoolColumn([True, False, False], [True, False, True])),
        Series("item", BoolColumn([False, False, False])),
        Series("item", BoolColumn([True, True, True])),
        Series("item", BoolColumn([True, True, True], [False, False, False])),
    ]
    var source = Series(
        "x",
        ListColumn.from_lists(rows, DataType.BOOL, [True, True, False, True]),
    )
    var arrays = source.cast(DataType.array(DataType.BOOL, 3))
    for input in [source^, arrays^]:
        var frame = DataFrame([input.copy()])
        var x = col("x")
        var fixed = input.dtype().is_array()
        for target in [lit(True), lit(False), null(DataType.BOOL)]:
            var found = (
                x.arr().contains(target) if fixed else x.list().contains(target)
            )
            var count = (
                x.arr()
                .count_matches(target) if fixed else x.list()
                .count_matches(target)
            )
            for expr in [found^, count^]:
                var query = frame.lazy().select(expr.alias("result"))
                assert_true(Bool(plan_list_position(query)))
                var expected = query.collect(engine="cpu")
                assert_true(execute_list_position(query)[0].equals(expected))
                var routed = query.profile(accelerator=runtime)
                assert_true(routed[0].equals(expected))
                ref report = routed[1]
                var last = report.height() - 1
                assert_true(report.item(last, "result_used").bool())
                assert_true(
                    report.item(last, "result_device").string() == "metal"
                )
                assert_true(
                    report.item(last, "gpu_completed_launches").int64() > 0
                )


# requires: metal
def test_metal_bool_members_budget_and_window_repacking() raises:
    _ = require_metal()
    var frame = _sliced_bool_lists()
    var xs = col("x").list()
    var query = frame.lazy().select(xs.count_matches(lit(False)).alias("n"))
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 32
    var actual = execute_list_position(query)[0].copy()
    assert_true(stats[].completed_launches.load() > 1)
    assert_true(stats[].peak_reserved_bytes.load() <= 32)
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_equal(actual.item(4, "n").uint32(), UInt32(2))

    # One short row fits, but the second would exceed the budget.
    var rows: List[Series] = [
        Series("item", BoolColumn([False])),
        Series("item", BoolColumn(List[Bool](length=256, fill=True))),
    ]
    var large = DataFrame(
        [Series("x", ListColumn.from_lists(rows, DataType.BOOL))]
    )
    var limited = large.lazy().select(xs.contains(True))
    stats = ArcPointer(DeviceObservation())
    limited._plan._device_observation = stats
    limited._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_list_position(limited)
    assert_equal(stats[].launches.load(), Int64(0))


def test_metal_bool_members_decline_nonliteral_and_mismatched_targets() raises:
    var frame = _sliced_bool_lists()
    var xs = col("x").list()
    for expr in [
        xs.contains(lit(Int32(1))),
        xs.count_matches(null(DataType.INT32)),
        xs.contains(xs.any()),
    ]:
        assert_false(Bool(plan_list_position(frame.lazy().select(expr))))
