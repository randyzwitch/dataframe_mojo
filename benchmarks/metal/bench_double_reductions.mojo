"""End-to-end Float64 reduction cost and accuracy with an independent oracle.

Run against an isolated Metal package without a calibration table. The
reported elapsed time includes collect, synchronization and host finish.
Input construction, profiling and result checks are outside the timed call.
"""

from std.memory import bitcast
from std.math import isnan
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, LazyFrame, Series, col
from dataframe_metal.metal import MetalRuntime


def _check(q: LazyFrame, expected: Float64, replay: Bool) raises:
    var cpu = q.collect(engine="cpu")
    var answer = q.profile(accelerator=MetalRuntime())
    for frame in [cpu.copy(), answer[0].copy()]:
        var actual = frame.item(0, "s").float64()
        if isnan(expected):
            assert_true(isnan(actual))
        else:
            assert_equal(
                bitcast[DType.uint64](actual), bitcast[DType.uint64](expected)
            )
    _ = _profile(answer[1], replay)


def _profile(report: DataFrame, replay: Bool) raises -> Int64:
    var launches = Int64(0)
    var used = False
    for i in range(report.height()):
        var submitted = report.item(i, "gpu_launches").int64()
        assert_equal(
            submitted, report.item(i, "gpu_completed_launches").int64()
        )
        if submitted:
            assert_equal(report.item(i, "result_used").bool(), not replay)
        launches += submitted
        if report.item(i, "result_used").bool():
            if replay:
                used |= (
                    report.item(i, "result_device").string() == "cpu"
                    and report.item(i, "fallback_reason").string()
                    == "data_fault_adjudication"
                )
            else:
                used |= (
                    report.item(i, "result_device").string() == "metal"
                    and submitted > 0
                )
    assert_true(used and launches > 0)
    return launches


def _edges() raises:
    var tiny = bitcast[DType.float64](UInt64(1))
    var inf = Float64("inf")
    var nan = Float64("nan")
    # Hand-computed answers in CPU order for three-row vectors.
    var inputs = [
        List[Float64]([tiny, tiny, -tiny]),
        List[Float64]([-0.0, 0.0, -0.0]),
        List[Float64]([1e20, 1, -1e20]),
        List[Float64]([1e20, -1e20, 1]),
        List[Float64]([inf, 2, 3]),
        List[Float64]([-inf, 2, 3]),
        List[Float64]([inf, -inf, 3]),
        List[Float64]([nan, 2, 3]),
    ]
    var expected: List[Float64] = [tiny, 0, 0, 1, inf, -inf, nan, nan]
    for i in range(len(inputs)):
        var frame = DataFrame([Series("x", Column[Float64](inputs[i].copy()))])
        _check(
            frame.lazy().select(col("x").sum().alias("s")), expected[i], i >= 2
        )


def _run(rows: Int, mode: Int) raises:
    var values = List[Float64](capacity=rows)
    var valid = List[Bool](capacity=rows)
    var total = Int64(0)
    var count = Int64(0)
    for i in range(rows):
        var ticks = Int64((i * 73) % 2501 - 1000)
        var present = mode == 0 or i % 11 != 0
        values.append(Float64(ticks) / 8)
        valid.append(present)
        if present:
            total += ticks
            count += 1
    var frame = DataFrame([Series("x", Column[Float64](values^, valid))])
    var x = col("x")
    var q = frame.lazy().select(x.sum().alias("s"))
    if mode == 1:
        q = frame.lazy().select_exprs(
            [x.sum().alias("s"), x.mean().alias("m"), x.count().alias("n")]
        )
    var cpu = q.collect(engine="cpu")
    assert_equal(cpu.item(0, "s").float64(), Float64(total) / 8)
    if mode == 1:
        assert_equal(cpu.item(0, "n").int64(), count)
        assert_equal(
            cpu.item(0, "m").float64(), (Float64(total) / 8) / Float64(count)
        )
    var runtime = MetalRuntime()
    var first = perf_counter_ns()
    var requested = q.collect(accelerator=runtime)
    var first_ns = perf_counter_ns() - first
    assert_true(requested.equals(cpu))
    var trace = q.profile(accelerator=runtime)
    var automatic = q.profile(engine="auto")
    assert_true(trace[0].equals(cpu) and automatic[0].equals(cpu))
    var launches = _profile(trace[1], False)
    for i in range(automatic[1].height()):
        assert_equal(automatic[1].item(i, "gpu_launches").int64(), Int64(0))
    print("PROFILE", mode, rows, launches, first_ns)
    for rep in range(9):
        for rotation in range(3):
            var side = (rotation + rep) % 3
            var started = perf_counter_ns()
            var got: DataFrame
            if side == 0:
                got = q.collect(engine="cpu")
            elif side == 1:
                got = q.collect(engine="auto")
            else:
                got = q.collect(accelerator=runtime)
            var elapsed = perf_counter_ns() - started
            assert_true(got.equals(cpu))
            print("SAMPLE", mode, rows, rep, side, elapsed)


def main() raises:
    for n in [1024, 65536, 262144, 1048576, 4194304, 8388608]:
        _run(n, 0)
        _run(n, 1)
    _edges()
    print("Oracle checks passed")
