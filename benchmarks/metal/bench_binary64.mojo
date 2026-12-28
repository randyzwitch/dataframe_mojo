"""Paired public profiles of Float64 projections including materialization."""
from std.time import perf_counter_ns
from std.memory import bitcast
from dataframe import Column, DataFrame, Series, LazyFrame, col
from dataframe_metal.metal import MetalRuntime


def _equal_doubles(expected: DataFrame, actual: DataFrame) raises -> Bool:
    if (
        expected.columns() != actual.columns()
        or expected.height() != actual.height()
    ):
        return False
    var refcol = expected.column("value").float64()
    var observed = actual.column("value").float64()
    for i in range(len(refcol)):
        if refcol.is_valid(i) != observed.is_valid(i):
            return False
        if refcol.is_valid(i) and bitcast[DType.uint64](
            refcol.value(i)
        ) != bitcast[DType.uint64](observed.value(i)):
            return False
    return True


def profile_double(query: LazyFrame, label: String, n: Int) raises:
    var baseline = query.collect(engine="cpu")
    var runtime = MetalRuntime()
    # Rotate the first engine every round. Each engine runs twice in
    # every position, after one untimed warmup in the same process.
    for trial in range(7):
        for leg in range(3):
            var mode = (trial + leg) % 3
            var start = Int(perf_counter_ns())
            var pair = (
                query.profile(engine="cpu") if mode
                == 0 else query.profile(accelerator=runtime) if mode
                == 1 else query.profile(engine="auto")
            )
            var elapsed = Int(perf_counter_ns()) - start
            ref report = pair[1]
            var last = report.height() - 1
            var device = report.item(last, "result_device").string()
            var completed = report.item(last, "gpu_completed_launches").int64()
            var submitted = report.item(last, "gpu_launches").int64()
            if (
                not _equal_doubles(baseline, pair[0])
                or not report.item(last, "result_used").bool()
                or submitted != completed
                or device != ("metal" if mode == 1 else "cpu")
                or (completed > 0) != (mode == 1)
            ):
                raise Error(
                    "Unexpected binary64 result or device", label, device
                )
            if trial:
                print(
                    label,
                    n,
                    trial,
                    "cpu" if mode == 0 else "metal" if mode == 1 else "auto",
                    device,
                    elapsed,
                    completed,
                    report.item(last, "upload_bytes").int64(),
                    report.item(last, "download_bytes").int64(),
                    report.item(last, "device_waits").int64(),
                    report.item(last, "peak_reserved_bytes").int64(),
                    report.item(last, "fallback_reason").string(),
                )


def main() raises:
    print(
        "operation rows trial mode device ns launches upload_bytes download_bytes waits peak_bytes reason"
    )
    for n in [4096, 131072, 524288]:
        var a = List[Float64](capacity=n)
        var b = List[Float64](capacity=n)
        var va = List[Bool](capacity=n)
        var vb = List[Bool](capacity=n)
        for i in range(n):
            var j = (i * 1103515245 + 12345) % 2147483648
            a.append(Float64(j - 1073741824) / 1048576.0)
            b.append(Float64(i % 197 + 1) / 17.0)
            va.append(i % 17 != 0)
            vb.append(i % 29 != 0)
        var frame = DataFrame(
            [
                Series("x", Column[Float64](a^, va)),
                Series("y", Column[Float64](b^, vb)),
            ]
        )
        var x = col("x")
        var y = col("y")
        profile_double(frame.lazy().select((x + y).alias("value")), "add", n)
        profile_double(
            frame.lazy().select((x * y).alias("value")), "product", n
        )
        profile_double(frame.lazy().select((x / y).alias("value")), "ratio", n)
        profile_double(
            frame.lazy().select(((x - 1.25) / 0.5).alias("value")), "scale", n
        )
        profile_double(
            frame.lazy().select((x * 2.0 + y * 0.25).abs().alias("value")),
            "weighted",
            n,
        )
