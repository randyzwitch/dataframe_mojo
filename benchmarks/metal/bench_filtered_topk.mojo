"""Compare a retained filter mask with a materialized filter before Top-K."""

from std.sys import argv
from std.time import perf_counter_ns
from std.testing import assert_true
from dataframe import Column, DataFrame, Series, col


def counters(report: DataFrame) raises -> Tuple[Int64, Int64, Int64, Int64]:
    var completed = Int64(0)
    var downloaded = Int64(0)
    var waits = Int64(0)
    var peak = Int64(0)
    for i in range(report.height()):
        completed += report.item(i, "gpu_completed_launches").int64()
        downloaded += report.item(i, "download_bytes").int64()
        waits += report.item(i, "device_waits").int64()
        peak = max(peak, report.item(i, "peak_reserved_bytes").int64())
    return (completed, downloaded, waits, peak)


def main() raises:
    var args = argv()
    var rows = Int(String(args[1])) if len(args) > 1 else 1_000_003
    var reps = Int(String(args[2])) if len(args) > 2 else 5
    if rows < 128 or reps < 1 or rows >= Int(Int32.max):
        raise Error("Expected 128 to 2147483646 rows and positive repetitions")
    var score = List[Int32](capacity=rows)
    var group = List[Int32](capacity=rows)
    var ids = List[Int64](capacity=rows)
    for i in range(rows):
        score.append(Int32((i * 73) % 251))
        group.append(Int32(i % 100))
        ids.append(Int64(i))
    var frame = DataFrame(
        [
            Series("score", Column[Int32](score^)),
            Series("bucket", Column[Int32](group^)),
            Series("id", Column[Int64](ids^)),
        ]
    )
    for percent in [1, 50, 99]:
        var filtered = frame.lazy().filter(col("bucket") < percent)
        var plan = filtered.sort(
            ["score"], descending=True, maintain_order=True
        ).head(32)
        var expected = plan.collect(engine="cpu")
        var trace = plan.profile(engine="accel")
        assert_true(trace[0].equals(expected))
        var retained = counters(trace[1])
        var first = filtered.profile(engine="accel")
        var second = (
            first[0]
            .lazy()
            .sort(["score"], descending=True, maintain_order=True)
            .head(32)
            .profile(engine="accel")
        )
        assert_true(second[0].equals(expected))
        var f = counters(first[1])
        var t = counters(second[1])
        # These are sequential queries. Compare their maximum single scope
        # capacity, never a sum of distinct allocations at different times.
        var split = (f[0] + t[0], f[1] + t[1], f[2] + t[2], max(f[3], t[3]))
        for side in range(2):
            var counts = retained if side == 0 else split
            print(
                "PROFILE",
                percent,
                "retained" if side == 0 else "materialized",
                "launches",
                counts[0],
                "download_bytes",
                counts[1],
                "waits",
                counts[2],
                "peak_reserved_bytes",
                counts[3],
            )
        assert_true(
            retained[0] > 0 and retained[1] == 128 and retained[3] > 0,
            "expected a retained mask and only 32 final tickets",
        )
        assert_true(f[0] > 0 and t[0] > 0 and split[1] > retained[1])
        _ = (trace^, first^, second^)
        for rep in range(reps):
            for idx in range(3):
                var side = (idx + rep) % 3
                var start = perf_counter_ns()
                var result: DataFrame
                if side == 0:
                    result = plan.collect(engine="cpu")
                elif side == 1:
                    var materialized = filtered.collect(engine="accel")
                    result = (
                        materialized.lazy()
                        .sort(["score"], descending=True, maintain_order=True)
                        .head(32)
                        .collect(engine="accel")
                    )
                else:
                    result = plan.collect(engine="accel")
                var elapsed = perf_counter_ns() - start
                assert_true(result.equals(expected))
                print(
                    "SAMPLE",
                    percent,
                    rep,
                    "cpu" if side
                    == 0 else "materialized" if side
                    == 1 else "retained",
                    elapsed,
                )
