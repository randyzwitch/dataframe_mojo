"""Explicit Int32 binning compares exact integer fences for both closures."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.memory import ArcPointer
from dataframe import Column, DataFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.int_bins import plan_int_bins, execute_int_bins


# requires: metal
def test_metal_cut_and_bin_intervals_fractional_breaks_nullable_chunks() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var raw = Series(
        "x",
        Column[Int32](
            [8, Int32.min, -2, -1, 0, 1, 2, 3, Int32.max, 42, 0],
            [
                True,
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
            ],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([raw.slice(1, 4), raw.slice(5, 6)])]
    )
    var x = col("x")
    var edges: List[Float64] = [-1.75, -1.25, 0.0, 2.0000000001]
    var names: List[String] = ["z", "unused", "a", "é", "last"]
    var directly = frame.lazy().select(
        x.bin_intervals(edges, labels=False).alias("bin")
    )
    var quantiles = frame.lazy().select(x.qcut([0.3]))
    var public = quantiles.profile(accelerator=runtime)
    assert_true(public[0].equals(quantiles.collect(engine="cpu")))
    assert_true(public[1].item(public[1].height() - 1, "result_used").bool())
    assert_true(
        public[1].item(public[1].height() - 1, "result_device").string()
        == "metal"
    )
    var duplicate = frame.lazy().select(x.qcut([0.5, 0.5]))
    with assert_raises(contains="unique"):
        _ = execute_int_bins(duplicate, plan_int_bins(duplicate).value())
    var profile = directly.profile(accelerator=runtime)
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    for left in [True, False]:
        for expr in [
            x.qcut([0.25, 0.5], left_closed=left),
            x.qcut(
                [0.25, 0.25, 0.6],
                labels=["a", "skip", "b", "c"],
                left_closed=left,
                include_breaks=True,
                allow_duplicates=True,
            ),
            x.cut(edges, left_closed=left),
            x.cut(edges, labels=names, left_closed=left),
            x.cut(edges, left_closed=left, include_breaks=True),
            x.bin_intervals(edges, labels=False, right_closed=not left),
            x.bin_intervals(edges, labels=names, right_closed=not left),
        ]:
            var query = frame.lazy().select(expr.alias("bucket"))
            var plan = plan_int_bins(query)
            assert_true(Bool(plan))
            var expected = query.collect(engine="cpu")
            for mapped in [True, False]:
                var seen = ArcPointer(DeviceObservation())
                query._plan._device_observation = seen
                var actual = execute_int_bins(query, plan.value(), mapped)
                assert_true(actual[0].equals(expected))
                assert_true(
                    actual[0].column("bucket").dtype()
                    == expected.column("bucket").dtype()
                )
                assert_equal(seen[].completed_launches.load(), Int64(2))
                assert_equal(
                    seen[].download_bytes.load(), Int64(frame.height() * 4)
                )


# requires: metal
def test_metal_int_bins_endpoints_adjacent_integers_and_fallback() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values: List[Int32] = [
        Int32.min,
        Int32.min + 1,
        -1,
        0,
        1,
        16777216,
        16777217,
        Int32.max,
    ]
    var frame = DataFrame([Series("x", Column[Int32](values^))])
    var limits: List[Float64] = [
        -1e30,
        -2147483648.0,
        -0.00000001,
        0.0,
        0.00000001,
        16777216.5,
        16777217.0,
        2147483647.0,
        1e30,
    ]
    var x = col("x")
    for right in [True, False]:
        for breaks in [limits.copy(), List[Float64]()]:
            var query = frame.lazy().select(
                x.bin_intervals(breaks, labels=False, right_closed=right)
            )
            var plan = plan_int_bins(query)
            assert_true(Bool(plan))
            var result = execute_int_bins(query, plan.value())
            assert_true(result[0].equals(query.collect(engine="cpu")))
    var empty = frame.clear().lazy().select(x.cut([0.0], include_breaks=True))
    var plan = plan_int_bins(empty)
    assert_true(Bool(plan))
    assert_true(
        execute_int_bins(empty, plan.value())[0].equals(
            empty.collect(engine="cpu")
        )
    )
    for unsupported in [
        x.cut([2.0, 1.0]),
        x.cut([1.0, 1.0]),
        x.cut([0.0], labels=["one"]),
        x.bin_intervals([1.0], labels=True),
        x.qcut([1.5]),
        (x + 1).cut([1.0]),
    ]:
        assert_false(Bool(plan_int_bins(frame.lazy().select(unsupported))))
    var wide = DataFrame([Series("x", Column[Int64]([1, 2, 3]))])
    assert_false(Bool(plan_int_bins(wide.lazy().select(x.cut([1.0])))))
    var tiny = frame.lazy().select(x.bin_intervals(limits, labels=False))
    tiny._plan._device_memory_limit = 8
    with assert_raises(contains="budget"):
        _ = execute_int_bins(tiny, plan_int_bins(tiny).value())
