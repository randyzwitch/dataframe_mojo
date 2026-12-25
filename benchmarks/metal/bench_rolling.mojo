"""Paired public profiles for exact wide Int32 rolling operations."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, LazyFrame, Series, col
from dataframe_metal.metal import MetalRuntime


def profile_window(
    query: LazyFrame, label: String, rows: Int, width: Int
) raises:
    var expected = query.collect(engine="cpu")
    var runtime = MetalRuntime()
    # Warm both engines, then alternate the first run in each pair. Check
    # the actual terminal device and answer outside each timed region.
    for trial in range(7):
        for leg in range(2):
            var gpu = (trial + leg) % 2 == 1
            var started = Int(perf_counter_ns())
            var pair = query.profile(
                accelerator=runtime
            ) if gpu else query.profile(engine="cpu")
            var elapsed = Int(perf_counter_ns()) - started
            ref report = pair[1]
            var last = report.height() - 1
            var device = report.item(last, "result_device").string()
            var submitted = report.item(last, "gpu_launches").int64()
            var completed = report.item(last, "gpu_completed_launches").int64()
            if (
                not expected.equals(pair[0])
                or not report.item(last, "result_used").bool()
                or device != ("metal" if gpu else "cpu")
                or submitted != completed
                or (completed > 0) != gpu
                or (
                    gpu
                    and report.item(last, "device_status").string()
                    != "completed"
                )
            ):
                raise Error(
                    "Unexpected rolling result or device", label, device
                )
            if trial:
                print(
                    label,
                    rows,
                    width,
                    trial,
                    device,
                    elapsed,
                    completed,
                    report.item(last, "download_bytes").int64(),
                    report.item(last, "device_waits").int64(),
                    report.item(last, "peak_reserved_bytes").int64(),
                )


def main() raises:
    print(
        "operation rows width pair device ns launches download_bytes waits peak_bytes"
    )
    for rows in [4096, 131072, 524288]:
        var values = List[Int32](capacity=rows)
        var valid = List[Bool](capacity=rows)
        for i in range(rows):
            var h = (i * 1103515245 + 12345) % 2147483648
            values.append(Int32(h % 8191 - 4095))
            valid.append(h % 17 != 0)
        var frame = DataFrame([Series("x", Column[Int32](values^, valid))])
        var x = col("x")
        for width in [257, 4096]:
            profile_window(
                frame.lazy().select(x.rolling_median(width, 1)),
                "median",
                rows,
                width,
            )
            profile_window(
                frame.lazy().select(
                    x.rolling_rank(width, "average", min_samples=1)
                ),
                "average",
                rows,
                width,
            )
            profile_window(
                frame.lazy().select(
                    x.rolling_rank(width, "dense", min_samples=1)
                ),
                "dense",
                rows,
                width,
            )
            profile_window(
                frame.lazy().select(x.rolling_max(width, 1)), "max", rows, width
            )
