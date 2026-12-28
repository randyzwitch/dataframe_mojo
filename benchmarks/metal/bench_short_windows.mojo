"""Serial end-to-end costs for nullable Float64 rolling orders.

Use an isolated Metal build with an empty calibration table. Collects
alternate between CPU and explicit Metal after one untimed parity check.
Samples include transfer, synchronization and host interpolation or tie
resolution. Construction, profiling and comparisons lie outside the timer.
"""

from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series, col
from dataframe_metal.metal import MetalRuntime


def _time_window(label: String, rows: Int, query: LazyFrame) raises:
    var runtime = MetalRuntime()
    var expected = query.collect(engine="cpu")
    var warm = query.collect(accelerator=runtime)
    assert_true(warm.equals(expected))
    var report = query.profile(accelerator=runtime)
    assert_true(report[0].equals(expected))
    var last = report[1].height() - 1
    var launches = report[1].item(last, "gpu_completed_launches").int64()
    assert_true(launches > 0)
    assert_equal(report[1].item(last, "gpu_launches").int64(), launches)
    assert_equal(report[1].item(last, "result_device").string(), "metal")
    assert_true(report[1].item(last, "result_used").bool())
    print(
        "PROFILE",
        label,
        rows,
        launches,
        report[1].item(last, "peak_reserved_bytes").int64(),
    )
    for rep in range(7):
        for rotation in range(2):
            var metal = (rep + rotation) % 2 == 1
            var begin = perf_counter_ns()
            var result: DataFrame
            if metal:
                result = query.collect(accelerator=runtime)
            else:
                result = query.collect(engine="cpu")
            var elapsed = perf_counter_ns() - begin
            assert_true(result.equals(expected))
            print(
                "SAMPLE", label, rows, rep, "metal" if metal else "cpu", elapsed
            )


def bench_short_windows() raises:
    for rows in [8192, 65536, 262144]:
        var values = List[Float64](capacity=rows)
        var valid = List[Bool](capacity=rows)
        var days = List[Int64](capacity=rows)
        for i in range(rows):
            values.append(Float64((i * 173) % 101 - 50) / 8)
            valid.append(i % 11 != 3)
            days.append(Int64(i // 4))
        var data = DataFrame(
            [
                Series("x", Column[Float64](values^, valid)),
                Series("t", Column[Int64](days^)).with_dtype(DataType.DATE),
            ]
        )
        var x = col("x")
        _time_window(
            "median8", rows, data.lazy().select(x.rolling_median(8, 2))
        )
        _time_window(
            "median32", rows, data.lazy().select(x.rolling_median(32, 2))
        )
        _time_window(
            "rank32",
            rows,
            data.lazy().select(
                x.rolling_rank(32, "random", seed=52, min_samples=2)
            ),
        )
        _time_window(
            "clock32",
            rows,
            data.lazy().select(
                x.rolling_quantile_by("t", "7d", 0.73, "linear", "both", 2)
            ),
        )


def main() raises:
    bench_short_windows()
