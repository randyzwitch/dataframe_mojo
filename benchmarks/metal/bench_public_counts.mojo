"""Compare public mixed counts with an explicit text-filter materialization.

Time collect separately from profiling. Each route starts with the same
host data and produces the same counts, checked against a scalar oracle.
"""
from std.sys import argv
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, Expr, Series, StringColumn, col
from dataframe.parallel import configured_workers
from dataframe_metal.accelerator.gpu.identity import runtime_build_id
from dataframe_metal.metal import MetalRuntime


def _fixture(rows: Int, stride: Int) raises -> Tuple[DataFrame, Int, Int]:
    var labels = List[String](capacity=rows)
    var scores = List[Int32](capacity=rows)
    var readings = List[UInt64](capacity=rows)
    var named = List[Bool](capacity=rows)
    var scored = List[Bool](capacity=rows)
    var known = List[Bool](capacity=rows)
    var matches = 0
    var missing = 0
    for i in range(rows):
        labels.append("EU-West" if i % stride == 0 else "US-East")
        scores.append(Int32(i % 101))
        readings.append(UInt64(i))
        named.append(i % 7 != 3)
        scored.append(i % 11 != 1)
        known.append(i % 5 != 2)
        if i % stride == 0 and i % 7 != 3 and i % 11 != 1 and i % 101 > 50:
            matches += 1
            missing += Int(i % 5 == 2)
    var labels_col = Series("label", StringColumn(labels, named))
    var cut = rows // 2 + 3
    var source = DataFrame(
        [
            Series._from_chunks(
                [labels_col.slice(0, cut), labels_col.slice(cut, rows - cut)]
            ),
            Series("score", Column[Int32](scores^, scored)),
            Series("reading", Column[UInt64](readings^, known)),
        ]
    )
    return (source^, matches, missing)


def _profile(name: String, report: DataFrame, forced: Bool) raises:
    var launches = Int64(0)
    var waits = Int64(0)
    var peak = Int64(0)
    var uploaded = Int64(0)
    var downloaded = Int64(0)
    for i in range(report.height()):
        var completed = report.item(i, "gpu_completed_launches").int64()
        if completed != report.item(i, "gpu_launches").int64():
            raise Error("Incomplete GPU submission")
        launches += completed
        waits += report.item(i, "device_waits").int64()
        peak = max(peak, report.item(i, "peak_reserved_bytes").int64())
        uploaded += report.item(i, "upload_bytes").int64()
        downloaded += report.item(i, "download_bytes").int64()
    var last = report.height() - 1
    var device = report.item(last, "result_device").string()
    if forced and (
        device != "metal"
        or not report.item(last, "result_used").bool()
        or not launches
    ):
        raise Error("No used Metal result for " + name)
    if name == "bounded" and peak > 1048576:
        raise Error("Count exceeded its reservation limit")
    print(
        "PROFILE",
        name,
        device,
        launches,
        waits,
        uploaded,
        downloaded,
        peak,
        report.item(last, "fallback_reason").string(),
    )


def main() raises:
    var args = argv()
    if len(args) != 4:
        raise Error("Expected ROWS STRIDE REPS")
    var rows = Int(args[1])
    var stride = Int(args[2])
    var reps = Int(args[3])
    if rows < 256 or rows > 16777216 or stride < 1 or reps < 1:
        raise Error(
            "Expected 256 to 16777216 rows and positive stride and repetitions"
        )
    var source, matches, missing = _fixture(rows, stride)
    var prefix = col("label").str().starts_with("EU-")
    var high = col("score") > 50
    var measures: List[Expr] = [
        col("reading").len().alias("n"),
        col("reading").count().alias("valid"),
        col("reading").null_count().alias("missing"),
    ]
    var query = source.lazy().filter(prefix).filter(high).select_exprs(measures)
    var gather = (
        source.lazy()
        .filter(prefix)
        .select_exprs([col("score"), col("reading")])
    )
    var expected = query.collect(engine="cpu")
    if (
        expected.item(0, "n").int64() != Int64(matches)
        or expected.item(0, "missing").int64() != Int64(missing)
        or expected.item(0, "valid").int64() != Int64(matches - missing)
    ):
        raise Error("CPU count disagrees with input formula")
    var runtime = MetalRuntime()
    var bounded = MetalRuntime(memory_limit_bytes=1048576)
    print("BUILD", runtime_build_id())
    print("INPUT", rows, stride, configured_workers(), matches, missing)
    var names: List[String] = ["cpu", "auto", "metal", "bounded", "split"]
    for rep in range(reps + 1):
        for offset in range(len(names)):
            var side = (rep + offset) % len(names)
            var answer: DataFrame
            var start = perf_counter_ns()
            if side == 0:
                answer = query.collect(engine="cpu")
            elif side == 1:
                answer = query.collect(engine="auto")
            elif side == 2:
                answer = query.collect(accelerator=runtime)
            elif side == 3:
                answer = query.collect(accelerator=bounded)
            else:
                var selected = gather.collect(accelerator=runtime)
                answer = (
                    selected.lazy()
                    .filter(high)
                    .select_exprs(measures)
                    .collect(engine="cpu")
                )
            var elapsed = perf_counter_ns() - start
            if not answer.equals(expected):
                raise Error("Incorrect counts for " + names[side])
            print("TIME", rep, names[side], elapsed)
    var automatic = query.profile(engine="auto")
    var direct = query.profile(accelerator=runtime)
    var limited = query.profile(accelerator=bounded)
    var split = gather.profile(accelerator=runtime)
    var finished = (
        split[0]
        .lazy()
        .filter(high)
        .select_exprs(measures)
        .collect(engine="cpu")
    )
    if (
        not automatic[0].equals(expected)
        or not direct[0].equals(expected)
        or not limited[0].equals(expected)
        or not finished.equals(expected)
    ):
        raise Error("Profile disagrees with timed counts")
    _profile("auto", automatic[1], False)
    _profile("metal", direct[1], True)
    _profile("bounded", limited[1], True)
    _profile("split", split[1], True)
