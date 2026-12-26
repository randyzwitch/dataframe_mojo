"""Filtered previews cap row tickets before gathering payload columns."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_equal
from dataframe import Column, DataFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.row_filter_plan import plan_row_filter
from dataframe_metal.row_filter_reduce import execute_row_filter


# requires: metal
def test_metal_filtered_slices_and_strides_preserve_filtered_positions() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var key = Series(
        "x",
        Column[Int32](
            [6, 1, 8, 9, 5, 2, 3, 7, 4, 8],
            [True, True, False, True, True, True, True, True, True, True],
        ),
    )
    var frame = DataFrame(
        [
            Series._from_chunks([key.slice(0, 4), key.slice(4, 6)]),
            Series(
                "y", Column[Int64]([10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
            ),
        ]
    )
    var rows = frame.lazy().filter(col("x") >= 4).filter(col("y") < 19)
    # Selected input positions are 0, 3, 4, 7 and 8.
    var queries = [
        rows.head(2),
        rows.limit(1),
        rows.tail(2),
        rows.tail(-2),
        rows.slice(1, 3),
        rows.slice(-3, 2),
        rows.slice(-7, 3),
        rows.slice(-9, 2),
        rows.slice(-3),
        rows.gather_every(2, 1),
        rows.tail(0),
        rows.head(0),
    ]
    var wanted: List[List[Int]] = [
        [0, 3],
        [0],
        [7, 8],
        [4, 7, 8],
        [3, 4, 7],
        [4, 7],
        [0],
        [],
        [4, 7, 8],
        [3, 7],
        [],
        [],
    ]
    for i in range(len(queries)):
        var query = queries[i].copy()
        assert_true(Bool(plan_row_filter(query, allow_page=True)))
        assert_true(not plan_row_filter(query))
        var actual = execute_row_filter(query, False)[0].copy()
        var expected = frame.take(wanted[i])
        assert_true(actual.equals(expected))
        assert_true(actual.equals(query.collect(engine="cpu")))
        if i in [0, 2, 4, 9]:
            var profiled = query.profile(accelerator=runtime)
            assert_true(profiled[0].equals(expected))
            ref report = profiled[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(not plan_row_filter(frame.lazy().head(3), allow_page=True))
    assert_true(not plan_row_filter(rows.slice(1, -3), allow_page=True))


# requires: metal
def test_metal_filtered_head_and_tail_stop_after_a_matching_window() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Int32]()
    for i in range(20000):
        values.append(Int32(i))
    var frame = DataFrame([Series("x", Column[Int32](values^))])
    for reverse in [False, True]:
        var rows = frame.lazy().filter(col("x") >= 0)
        var query = rows.tail(3) if reverse else rows.head(3)
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        var actual = execute_row_filter(query, False)[0].copy()
        assert_true(actual.equals(frame.slice(19997 if reverse else 0, 3)))
        assert_true(observed[].completed_launches.load() > 0)
        assert_true(observed[].upload_bytes.load() < 4 * 20000)
        assert_true(observed[].download_bytes.load() < 4 * 20000)
        # Force the first attempted window to shrink and retry.
        query._plan._device_memory_limit = 4096
        var constrained = execute_row_filter(query, False)[0].copy()
        assert_true(constrained.equals(actual))
