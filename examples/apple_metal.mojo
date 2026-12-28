"""Check placement and profile nullable data using the same lazy API on each engine."""

from std.sys import argv
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    Expr,
    LazyFrame,
    Series,
    col,
    read_csv,
    read_parquet,
)
from dataframe_metal.calibration import calibration_status


def numeric_summary(frame: DataFrame, names: List[String]) raises -> LazyFrame:
    """Request all four statistics per field in one reduction projection."""
    var exprs = List[Expr]()
    for name in names:
        var value = col(name)
        exprs.append(value.count().alias(name + "_count"))
        exprs.append(value.mean().alias(name + "_mean"))
        exprs.append(value.min().alias(name + "_min"))
        exprs.append(value.max().alias(name + "_max"))
    return frame.lazy().select_exprs(exprs)


def compare(plan: LazyFrame, expected: DataFrame, require_gpu: Bool) raises:
    for engine in ["cpu", "auto", "accel"]:
        var start = perf_counter_ns()
        var result = plan.profile(engine=engine)
        var elapsed = Float64(perf_counter_ns() - start) / 1e6
        assert_true(result[0].equals(expected))
        ref report = result[1]
        var used_metal = False
        var used_cpu = False
        var launches = Int64(0)
        print(engine, "verified in", elapsed, "ms")
        for i in range(report.height()):
            var device = report.item(i, "result_device").string()
            var completed = report.item(i, "gpu_completed_launches").int64()
            var used = report.item(i, "result_used").bool()
            var status = report.item(i, "device_status").string()
            launches += report.item(i, "gpu_launches").int64()
            used_cpu |= used and device == "cpu"
            if used and device == "metal":
                assert_true(status == "completed" and completed > 0)
                used_metal = True
            print(
                " ",
                report.item(i, "operator").string(),
                "result",
                device,
                status,
                "used",
                used,
                "completed",
                completed,
                "reason",
                report.item(i, "fallback_reason").string(),
            )
            if (
                report.item(i, "pipeline").int64()
                == report.item(i, "node").int64()
                and completed > 0
            ):
                print(
                    "    waits",
                    report.item(i, "device_waits").int64(),
                    "uploaded bytes",
                    report.item(i, "upload_bytes").int64(),
                    "downloaded bytes",
                    report.item(i, "download_bytes").int64(),
                    "peak reserved bytes",
                    report.item(i, "peak_reserved_bytes").int64(),
                )
                if report.item(i, "phase_timing_kind").string() == "host_wall":
                    print(
                        "    host setup ms",
                        report.item(i, "context_wall_ms").float64(),
                        "input ms",
                        report.item(i, "input_wall_ms").float64(),
                        "device work and synchronization ms",
                        report.item(i, "device_work_wall_ms").float64(),
                        "host finish ms",
                        report.item(i, "finish_wall_ms").float64(),
                    )
        if engine == "accel":
            assert_equal(used_metal, require_gpu)
            if not require_gpu:
                assert_true(used_cpu and launches == 0)


def main() raises:
    var args = argv()
    if len(args) > 1 and String(args[1]) in ["--csv", "--parquet"]:
        if len(args) < 4:
            raise Error(
                "Expected --csv|--parquet PATH NUMERIC_COLUMN [COLUMN ...]"
            )
        var path = String(args[2])
        var data = read_csv(path) if String(
            args[1]
        ) == "--csv" else read_parquet(path)
        var fields = List[String]()
        for index in range(3, len(args)):
            fields.append(String(args[index]))
        print(calibration_status())
        var observed = numeric_summary(data, fields).profile(engine="auto")
        print(observed[0])
        for field in fields:
            var present = observed[0].item(0, field + "_count").int64()
            print(
                field,
                "valid",
                present,
                "missing",
                Int64(data.height()) - present,
            )
        print(
            observed[1].select(
                [
                    "operator",
                    "result_device",
                    "result_used",
                    "gpu_completed_launches",
                    "fallback_reason",
                    "device_waits",
                    "upload_bytes",
                    "download_bytes",
                    "peak_reserved_bytes",
                ]
            )
        )
        return
    var checked = len(args) > 1 and String(args[1]) == "--require-calibration"
    if checked:
        var status = calibration_status()
        if status != "Metal calibration identity matches":
            raise Error("Expected a matching local profile. " + status)
    var at = 2 if checked else 1
    var n = Int(String(args[at])) if len(args) > at else 196613
    run_walkthrough(n)


def run_walkthrough(n: Int = 196613) raises:
    """Check the example queries against known results and placement."""
    if n < 32 or n > 100_000_000:
        raise Error("Choose between 32 and 100 million rows")
    var values = List[Int32](capacity=n)
    var buckets = List[Int32](capacity=n)
    var valid = List[Bool](capacity=n)
    var total = Int64(0)
    var sums = List[Int64](length=3, fill=0)
    for i in range(n):
        var v = Int32(i % 16 - 8)
        values.append(v)
        buckets.append(Int32(i % 4))
        valid.append(i % 5 != 0)
        sums[0] += Int64(v)
        sums[1] += Int64(i % 4)
        if i % 5 != 0:
            sums[2] += Int64(v)
        if i % 4 != 0:
            total += Int64(v)
    var frame = DataFrame(
        [
            Series("i", Column[Int32](values.copy())),
            Series("p", Column[Int32](buckets^)),
        ]
    )
    print(calibration_status())
    print("Filtered sum")
    var query = (
        frame.lazy().filter(col("p") > 0).select(col("i").sum().alias("sum"))
    )
    # A sum of Int32 values is Int64.
    compare(query, DataFrame([Series("sum", Column[Int64]([total]))]), True)

    print("Median")
    var median = frame.lazy().select(col("i").median().alias("middle"))
    compare(median, median.collect(engine="cpu"), True)

    var measurements = DataFrame(
        [
            Series(
                "d",
                Column[Float64](
                    [1.25, 2.0, 2.5, 4.75], [True, False, True, True]
                ),
            ),
        ]
    )
    print("Float64 totals")
    var d = col("d")
    var totals = measurements.lazy().select_exprs(
        [
            d.sum().alias("total"),
            d.mean().alias("average"),
            d.count().alias("present"),
        ]
    )
    compare(
        totals,
        DataFrame(
            [
                Series("total", Column[Float64]([8.5])),
                Series("average", Column[Float64]([Float64(8.5) / 3])),
                Series("present", Column[Int64]([3])),
            ]
        ),
        True,
    )

    print("Base-10 Float64 logarithm")
    var powers = DataFrame([Series("d", Column[Float64]([1, 10, 100, 1000]))])
    var logs = powers.lazy().select(d.log10())
    compare(logs, DataFrame([Series("d", Column[Float64]([0, 1, 2, 3]))]), True)

    print("Absolute value of a Float64 logarithm")
    var magnitudes = powers.lazy().select((-d).abs().log10().abs())
    compare(
        magnitudes,
        DataFrame([Series("d", Column[Float64]([0, 1, 2, 3]))]),
        True,
    )

    print("Floor of a Float64 logarithm (CPU fallback)")
    var logarithm = measurements.lazy().select(d.log(10.0).floor())
    compare(logarithm, logarithm.collect(engine="cpu"), False)

    print("Exploratory profile")
    var nullable = frame.with_column(
        Series("reading", Column[Int32](values^, valid))
    )
    var names: List[String] = ["i", "p", "reading"]
    var summary = numeric_summary(nullable, names)
    var expected = summary.collect(engine="cpu")
    compare(summary, expected, True)
    # The fixture covers each residue at least twice, with no adjacent
    # cycles missing the same residue. The extrema are known exactly.
    for i in range(len(names)):
        ref name = names[i]
        var count = expected.item(0, name + "_count").int64()
        assert_equal(count, Int64(n - (n + 4) // 5 if i == 2 else n))
        assert_equal(
            expected.item(0, name + "_min").int32(), Int32(0 if i == 1 else -8)
        )
        assert_equal(
            expected.item(0, name + "_max").int32(), Int32(3 if i == 1 else 7)
        )
        assert_equal(
            expected.item(0, name + "_mean").float64(),
            Float64(sums[i]) / Float64(count),
        )
        print(
            name,
            "valid",
            count,
            "missing",
            Int64(n) - count,
            "mean",
            expected.item(0, name + "_mean").float64(),
            "min",
            expected.item(0, name + "_min").int32(),
            "max",
            expected.item(0, name + "_max").int32(),
        )
