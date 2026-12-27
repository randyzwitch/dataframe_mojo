"""Evaluation-only fragmented joins. The three engines share one fixture recipe."""
from std.sys import argv
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, Series
from dataframe.json.value import json_quote
from dataframe_metal.metal import MetalRuntime
from dataframe_metal.calibration import calibration_status, identity_json


comptime BUILD_ROWS = 4096


def _input(rows: Int, fanout: Int, build: Bool) raises -> DataFrame:
    var columns = List[Series]()
    for field in range(2):
        var parts = List[Series]()
        var start = 0
        var count = (3 if build else 5) + field
        for part in range(count):
            var end = (part + 1) * rows // count
            var values = List[Int32]()
            var valid = List[Bool]()
            # Nonzero slice offsets and independent key/payload boundaries.
            values.append(-1)
            valid.append(False)
            for row in range(start, end):
                var key = (row * 31 + 137) % (BUILD_ROWS // fanout)
                if row % 4 == 0:
                    key = 0
                if build:
                    key = row // fanout
                values.append(Int32(row if field else key))
                valid.append(build or field != 0 or row % 97 != 0)
            var name = ("r" if build else "l") if field else "k"
            parts.append(
                Series(name, Column[Int32](values^, valid)).slice(
                    1, end - start
                )
            )
            start = end
        var series = Series._from_chunks(parts)
        if series.n_chunks() != count:
            raise Error("Holdout probe was consolidated")
        columns.append(series^)
    return DataFrame(columns^)


def _verify(answer: DataFrame, rows: Int, fanout: Int) raises:
    # Every non-null probe must match every build ticket for its key exactly
    # once, in any order. The seen flags identify duplicates without a sort.
    var names: List[String] = ["k", "l", "r"]
    if (
        answer.columns() != names
        or answer.height() != (rows - (rows + 96) // 97) * fanout
    ):
        raise Error("Unexpected holdout join shape")
    var seen = List[Bool](length=rows * fanout, fill=False)
    var keys = answer.column("k").int32()
    var probes = answer.column("l").int32()
    var builds = answer.column("r").int32()
    if keys.null_count() or probes.null_count() or builds.null_count():
        raise Error("Unexpected null holdout pair")
    for i in range(answer.height()):
        var left = Int(probes.value(i))
        var right = Int(builds.value(i))
        var key = Int(keys.value(i))
        if (
            left < 0
            or left >= rows
            or left % 97 == 0
            or right < 0
            or right >= BUILD_ROWS
        ):
            raise Error("Unexpected holdout ticket")
        var expected = 0 if left % 4 == 0 else (31 * left + 137) % (
            BUILD_ROWS // fanout
        )
        var ticket = left * fanout + right % fanout
        if key != expected or right // fanout != expected or seen[ticket]:
            raise Error("Incorrect or duplicate holdout pair")
        seen[ticket] = True


def main() raises:
    var args = argv()
    if len(args) != 5:
        raise Error("Expected ENGINE ROWS FANOUT REPS")
    var engine = String(args[1])
    var rows = Int(String(args[2]))
    var fanout = Int(String(args[3]))
    var reps = Int(String(args[4]))
    if rows < 4097 or rows > 65539 or fanout not in [1, 16] or reps < 1:
        raise Error("Invalid Apple holdout geometry")
    var left = _input(rows, fanout, False)
    var right = _input(BUILD_ROWS, fanout, True)
    var query = left.lazy().join(right.lazy(), on=["k"], how="inner")
    for rep in range(reps + 1):
        var start = perf_counter_ns()
        var answer = query.collect(
            accelerator=MetalRuntime()
        ) if engine == "accel" else query.collect(engine=engine)
        var elapsed = perf_counter_ns() - start
        _verify(answer, rows, fanout)
        print(String(elapsed))
        _ = answer^
    var observed = query.profile(
        accelerator=MetalRuntime()
    ) if engine == "accel" else query.profile(engine=engine)
    _verify(observed[0], rows, fanout)
    ref report = observed[1]
    for i in range(report.height()):
        if report.item(i, "node").int64() != report.item(i, "pipeline").int64():
            continue
        print(
            '{"operator":'
            + json_quote(report.item(i, "operator").string())
            + ',"device":'
            + json_quote(report.item(i, "result_device").string())
            + ',"status":'
            + json_quote(report.item(i, "device_status").string())
            + ',"reason":'
            + json_quote(report.item(i, "fallback_reason").string())
            + ',"used":'
            + String(Int(report.item(i, "result_used").bool()))
            + ',"completed":'
            + String(report.item(i, "gpu_completed_launches").int64())
            + ',"waits":'
            + String(report.item(i, "device_waits").int64())
            + ',"upload":'
            + String(report.item(i, "upload_bytes").int64())
            + ',"download":'
            + String(report.item(i, "download_bytes").int64())
            + ',"peak":'
            + String(report.item(i, "peak_reserved_bytes").int64())
            + "}"
        )
    print(
        '{"identity":'
        + identity_json()
        + ',"calibration_status":'
        + json_quote(calibration_status())
        + "}"
    )
