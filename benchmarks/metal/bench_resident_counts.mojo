"""Compare complete count queries over nullable text and UInt64 columns."""
from std.sys import argv
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, Expr, Series, StringColumn, col
from dataframe.parallel import configured_workers
from dataframe_metal.resident import ResidentFrame


def _data(rows: Int) raises -> DataFrame:
    var labels = List[String](capacity=rows)
    var readings = List[UInt64](capacity=rows)
    var known = List[Bool](capacity=rows)
    var valid = List[Bool](capacity=rows)
    for i in range(rows):
        labels.append("east" if i % 2 else "west")
        readings.append(UInt64(i))
        known.append(i % 7 != 3)
        valid.append(i % 5 != 2)
    return DataFrame(
        [
            Series("label", StringColumn(labels^, known^)),
            Series("reading", Column[UInt64](readings^, valid^)),
        ]
    )


def _query(
    trial: Int,
    name: String,
    snapshot: ResidentFrame,
    predicate: Expr,
    measures: List[Expr],
    expected: DataFrame,
    *,
    gather: Bool = False,
) raises:
    var before = snapshot.transfers()
    var start = perf_counter_ns()
    var answer: DataFrame
    if gather:
        var frame = snapshot.filter(predicate).collect()
        answer = frame.lazy().select_exprs(measures).collect(engine="cpu")
    else:
        answer = snapshot.filter(predicate).select(measures)
    var elapsed = perf_counter_ns() - start
    var after = snapshot.transfers()
    if not answer.equals(expected) or after[2] <= before[2]:
        raise Error("Wrong result or no Metal work in " + name)
    print(
        trial,
        name,
        elapsed,
        after[0] - before[0],
        after[1] - before[1],
        after[2] - before[2],
        after[3] - before[3],
        snapshot.memory_info().peak_reserved,
    )


def main() raises:
    var args = argv()
    var rows = Int(args[1]) if len(args) > 1 else 262144
    var reps = Int(args[2]) if len(args) > 2 else 9
    if rows < 256 or rows >= Int(Int32.max) // 4 or reps < 1:
        raise Error("Expected at least 256 rows and positive repetitions")
    var source = _data(rows)
    var predicate = col("label").is_null() | col("reading").is_null()
    var measures: List[Expr] = [
        col("reading").len().alias("n"),
        col("label").count().alias("known"),
        col("reading").null_count().alias("missing"),
    ]
    var expected = (
        source.lazy()
        .filter(predicate)
        .select_exprs(measures)
        .collect(engine="cpu")
    )
    print(
        "rows",
        rows,
        "workers",
        configured_workers(),
        "matches",
        expected.item(0, "n").int64(),
    )
    var start = perf_counter_ns()
    var counts = ResidentFrame(source)
    var elapsed = perf_counter_ns() - start
    var live = counts.memory_info().live_reserved
    print(
        "setup_ns",
        elapsed,
        "resident_bytes",
        live,
        "uploaded",
        counts.transfers()[0],
    )
    var gather = ResidentFrame(source)
    var tight = ResidentFrame(source, memory_limit_bytes=live + 8192)
    print("trial route ns uploaded downloaded launches waits peak_reserved")
    # Rotate the first route, skipping the first round in the report.
    for trial in range(reps + 1):
        for j in range(5):
            var route = (trial + j) % 5
            if route == 0:
                start = perf_counter_ns()
                var answer = (
                    source.lazy()
                    .filter(predicate)
                    .select_exprs(measures)
                    .collect(engine="cpu")
                )
                elapsed = perf_counter_ns() - start
                if not answer.equals(expected):
                    raise Error("CPU result changed")
                print(trial, "cpu", elapsed, 0, 0, 0, 0, 0)
            elif route == 1:
                _query(
                    trial,
                    "gather",
                    gather,
                    predicate,
                    measures,
                    expected,
                    gather=True,
                )
            elif route == 2:
                _query(trial, "counts", counts, predicate, measures, expected)
            elif route == 3:
                _query(trial, "bounded", tight, predicate, measures, expected)
            else:
                start = perf_counter_ns()
                var fresh = ResidentFrame(source)
                var result = fresh.filter(predicate).select(measures)
                elapsed = perf_counter_ns() - start
                var stats = fresh.transfers()
                if not result.equals(expected) or stats[2] == 0:
                    raise Error("Fresh count mismatch")
                print(
                    trial,
                    "fresh",
                    elapsed,
                    stats[0],
                    stats[1],
                    stats[2],
                    stats[3],
                    fresh.memory_info().peak_reserved,
                )
    if tight.memory_info().peak_reserved > live + 8192:
        raise Error("Bounded count exceeded its reservation")
