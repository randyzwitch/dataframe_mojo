"""Checked Int32 differences across signed lags within each list."""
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


def _lists() raises -> DataFrame:
    # Independent child and parent bitmap offsets, an empty list, and two
    # hidden values under a null parent between two visible lists.
    var child = Series(
        "item",
        Column[Int32](
            [
                77,
                90,
                91,
                1,
                0,
                3,
                Int32.max,
                Int32.min,
                5,
                0,
                6,
                7,
                8,
                98,
                76,
            ],
            [
                True,
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                True,
            ],
        ),
    ).slice(1, 13)
    var lists = ListColumn([0, 2, 5, 5, 7, 8, 12, 13], child^, [UInt8(0x77)])
    return DataFrame([Series("xs", lists^).slice(1, 5)])


# requires: metal
def test_metal_list_diff_signed_periods_and_independent_bit_offsets() raises:
    _ = require_metal()
    var frame = _lists()
    var xs = col("xs").list()
    for n in [1, -1, 0, 2, -2, 3, -3, 4, -4, 100, -100, Int.max]:
        var query = frame.lazy().select(xs.diff(n).alias("moved"))
        var plan = plan_list_reverse(query)
        assert_true(Bool(plan))
        assert_true(plan.value().differenced)
        assert_equal(plan.value().offset, n)
        assert_equal(
            list_reverse_key(plan.value()),
            String("list_diff_int32:v1:period=") + String(n),
        )
        var expected = query.collect(engine="cpu")
        for mapped in [False, True]:
            var actual = execute_list_reverse(query, mapped)[0].copy()
            assert_true(actual.equals(expected))
            var projected = actual.column("moved")
            assert_true(projected.dtype() == DataType.list(DataType.INT32))
            assert_equal(projected.null_count(), 1)
            ref lists = projected._data[ListColumn]
            assert_true(not lists.is_null(1))
            assert_equal(lists._end(1), lists._start(1))
            assert_true(lists.is_null(2))
            assert_equal(lists._end(2), lists._start(2))
            assert_equal(len(lists.child()), 8)
    var one = frame.lazy().select(xs.diff().alias("lag"))
    var result = execute_list_reverse(one)[0].copy()
    var lag = result.column("lag")
    ref lists = lag._data[ListColumn]
    assert_true(
        lists.child()
        .rename("x")
        .equals(
            Series(
                "x",
                Column[Int32](
                    [0, 0, 0, 0, 0, 0, 1, 1],
                    [False, False, False, False, False, False, True, True],
                ),
            )
        )
    )
    # Avoid overflowing the CPU's j - n at Int.min. It vacates every slot
    # just like any ordinary period greater than the largest physical row.
    var smallest = frame.lazy().select(xs.diff(Int.min))
    var vacated = frame.lazy().select(xs.diff(-100))
    assert_true(
        execute_list_reverse(smallest)[0].equals(vacated.collect(engine="cpu"))
    )
    var empty = frame.clear().lazy().select(xs.diff(-1))
    assert_true(
        execute_list_reverse(empty)[0].equals(empty.collect(engine="cpu"))
    )


# requires: metal
def test_metal_list_diff_checked_int32_subtraction() raises:
    _ = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([Int32.max, Int32.min])),
    ]
    var xs = col("xs").list()
    var frame = DataFrame(
        [Series("xs", ListColumn.from_lists(rows, DataType.INT32))]
    )
    for n in [1, -1]:
        var query = frame.lazy().select(xs.diff(n))
        with assert_raises(contains="subtraction overflow"):
            _ = query.collect(engine="cpu")
        with assert_raises(contains="subtraction overflow"):
            _ = execute_list_reverse(query)
    # No arithmetic is allowed on null payloads, even at the signed limits.
    var masked: List[Series] = [
        Series(
            "item",
            Column[Int32](
                [Int32.min, Int32.max, Int32.min], [True, False, True]
            ),
        ),
        Series(
            "item", Column[Int32]([Int32.min, Int32.min + 1, Int32.min + 2])
        ),
    ]
    var nullable = DataFrame(
        [Series("xs", ListColumn.from_lists(masked, DataType.INT32))]
    )
    for n in [0, 1, -1]:
        var query = nullable.lazy().select(xs.diff(n))
        assert_true(
            execute_list_reverse(query)[0].equals(query.collect(engine="cpu"))
        )


# requires: metal
def test_metal_list_diff_public_route_multiple_blocks_and_budget() raises:
    var runtime = require_metal()
    var rows = List[Series]()
    for i in range(300):
        rows.append(Series("item", Column[Int32]([Int32(i), 7, Int32(i + 1)])))
    var frame = DataFrame(
        [Series("xs", ListColumn.from_lists(rows, DataType.INT32))]
    )
    var query = frame.lazy().select(col("xs").list().diff(-1).alias("lead"))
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
    assert_equal(stats[].download_bytes.load(), Int64(300 * 3 * 5))


def test_metal_list_diff_declines_non_direct_or_non_int32_input() raises:
    var xs = col("xs").list()
    var source = _lists()
    assert_false(
        Bool(
            plan_list_reverse(source.lazy().select(xs.reverse().list().diff(1)))
        )
    )
    var wide = DataFrame(
        [
            Series(
                "xs",
                ListColumn.from_lists(
                    [Series("item", Column[Int64]([10, 20]))], DataType.INT64
                ),
            )
        ]
    )
    assert_false(Bool(plan_list_reverse(wide.lazy().select(xs.diff()))))
