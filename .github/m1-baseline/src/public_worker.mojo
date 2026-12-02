"""Checked public CPU, automatic and registered Metal collects on identical fixtures."""
from std.sys import argv
from std.time import perf_counter_ns
from dataframe import DataFrame, Expr, LazyFrame, col, read_parquet, write_csv
from final_driver import checked_identity
from dataframe_metal.calibration import identity_json


def _query(frame: DataFrame, shape: String) raises -> LazyFrame:
    var query = frame.lazy()
    var keys: List[String] = ["k"]
    var outputs: List[Expr] = [
        col("v").n_unique().alias("all"),
        col("v").drop_nulls().n_unique().alias("nonnull"),
    ]
    if shape == "tuple":
        keys.append("j")
        query = query.filter(col("p") > 0)
    if shape != "pure":
        outputs.append(col("s").sum(min_count=1).alias("net"))
        outputs.append(col("v").len().alias("rows"))
        outputs.append(col("s").sum(min_count=2000000).alias("masked"))
    query = query.group_by(keys, maintain_order=True).agg(outputs)
    return query^


def main() raises:
    var args = argv()
    var identity = checked_identity()
    if len(args) == 2 and String(args[1]) == "identity":
        print(identity)
        return
    if len(args) == 2 and String(args[1]) == "calibration-identity":
        print(identity_json())
        return
    if len(args) != 5:
        raise Error("Expected MODE mixed|tuple|pure PARQUET PREFIX")
    var mode = String(args[1])
    var shape = String(args[2])
    var engine = mode.copy()
    var profiling = mode.startswith("profile-")
    if profiling:
        engine = String(mode.removeprefix("profile-"))
    if engine == "metal":
        engine = "accel"
    if engine not in ["cpu", "auto", "accel"]:
        raise Error("Unknown public engine: " + mode)
    if shape not in ["pure", "mixed", "tuple"]:
        raise Error("Unknown query shape: " + shape)
    var frame = read_parquet(String(args[3]))
    var prefix = String(args[4])
    var query = _query(frame, shape)
    print("DISPATCH", mode, engine, shape, frame.column("k").n_chunks())
    if profiling:
        var result = query.profile(engine=engine)
        write_csv(result[0], prefix + ".0.csv")
        write_csv(result[1], prefix + ".profile.csv")
        return
    var answers = List[DataFrame]()
    for i in range(4):
        var start = perf_counter_ns()
        var answer = query.collect(engine=engine)
        var elapsed = Int(perf_counter_ns() - start)
        print("TIMING", i, elapsed)
        answers.append(answer^)
    for i in range(len(answers)):
        write_csv(answers[i], prefix + "." + String(i) + ".csv")
