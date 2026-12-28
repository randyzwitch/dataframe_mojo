"""Int32 interpolation across tile, bitmap, and chunk boundaries."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.interpolation import (
    plan_interpolation,
    execute_interpolation,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_interpolation_ties_endpoints_and_placement() raises:
    var runtime = require_metal()
    var source = Series(
        "x",
        Column[Int32](
            [9, 0, -10, 0, 0, 0, 10, 0, 5, 0, 99],
            [
                True,
                False,
                True,
                False,
                False,
                False,
                True,
                False,
                True,
                False,
                True,
            ],
        ),
    ).slice(1, 9)
    var frame = DataFrame(
        [Series._from_chunks([source.slice(0, 4), source.slice(4, 5)])]
    )
    var expected = DataFrame(
        [
            Series(
                "filled",
                Column[Int32](
                    [0, -10, -10, 10, 10, 10, 5, 5, 0],
                    [False, True, True, True, True, True, True, True, False],
                ),
            )
        ]
    )
    for method in ["nearest", "linear"]:
        var expr = col("x").interpolate(method).alias("filled")
        var q = frame.lazy().select(expr)
        var offered = plan_interpolation(q)
        assert_true(Bool(offered))
        var cpu = q.collect(engine="cpu")
        if method == "nearest":
            assert_true(cpu.equals(expected))
        var routed = q.profile(accelerator=runtime)
        assert_true(routed[0].equals(cpu))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 4)
        var stats = ArcPointer(DeviceObservation())
        q._plan._device_observation = stats
        var actual = execute_interpolation(q, offered.value())[0].copy()
        assert_true(actual.equals(cpu))
        assert_equal(stats[].upload_bytes.load(), Int64(2))
        assert_equal(
            stats[].download_bytes.load(),
            Int64(9 * (4 if method == "nearest" else 8)),
        )
        var empty = frame.clear().lazy().select(expr)
        var no_rows = plan_interpolation(empty)
        assert_true(Bool(no_rows))
        assert_true(
            execute_interpolation(empty, no_rows.value())[0].equals(
                empty.collect(engine="cpu")
            )
        )


# requires: metal
def test_metal_interpolation_large_gap_and_checked_budget() raises:
    _ = require_metal()
    # An entire level of 128 tiles contains no valid sample.
    var n = 33029
    var values = List[Int32](length=n, fill=0)
    values[2] = Int32.min
    values[n - 3] = Int32.max
    var valid = List[Bool](length=n, fill=False)
    valid[2] = True
    valid[n - 3] = True
    var frame = DataFrame([Series("x", Column[Int32](values^, valid))])
    for method in ["linear", "nearest"]:
        var query = frame.lazy().select(col("x").interpolate(method))
        var plan = plan_interpolation(query)
        assert_true(Bool(plan))
        var actual = execute_interpolation(query, plan.value())
        assert_true(actual[0].equals(query.collect(engine="cpu")))
        var seen = ArcPointer(DeviceObservation())
        query._plan._device_observation = seen
        query._plan._device_memory_limit = 1024
        with assert_raises(contains="budget"):
            _ = execute_interpolation(query, plan.value())
        assert_equal(seen[].completed_launches.load(), Int64(0))


# requires: metal
def test_metal_interpolation_singleton_and_no_valid_neighbors() raises:
    _ = require_metal()
    var x = col("x")
    for valid in [
        [False, False, False],
        [False, True, False],
        [True, True, True],
    ]:
        var frame = DataFrame(
            [
                Series(
                    "x",
                    Column[Int32]([7, -6, 5], [valid[0], valid[1], valid[2]]),
                )
            ]
        )
        for method in ["linear", "nearest"]:
            var query = frame.lazy().select(x.interpolate(method))
            var plan = plan_interpolation(query)
            assert_true(Bool(plan))
            var actual = execute_interpolation(query, plan.value())
            assert_true(actual[0].equals(query.collect(engine="cpu")))


def test_metal_interpolation_declines_unsupported_forms() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Int32]([1, 2, 3])),
            Series("y", Column[Float32]([1, 2, 3])),
        ]
    )
    var x = col("x")
    for expr in [
        x.interpolate("invalid"),
        x.interpolate_by(col("y")),
        (x + 1).interpolate(),
        col("y").interpolate(),
    ]:
        assert_false(Bool(plan_interpolation(frame.lazy().select(expr))))
