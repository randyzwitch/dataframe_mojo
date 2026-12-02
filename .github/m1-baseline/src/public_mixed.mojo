from std.memory import ArcPointer
from std.sys import argv
from std.time import perf_counter_ns
from dataframe import DataFrame, Expr, col, read_parquet, write_csv
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.distinct_plan import plan_distinct, chunked_distinct
from dataframe_metal.distinct_sizing import chunked_distinct_capacities
from dataframe_metal.chunked_distinct_reduce import execute_chunked_distinct
from dataframe_metal.accelerator.gpu.query_scope import Scope, shared_service
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from dataframe_metal.distinct_reduce import execute_distinct
from dataframe_metal.metal import MetalRuntime


def run() raises:
    var args = argv()
    var mode = String(args[1])
    var shape = String(args[2])
    var frame = read_parquet(String(args[3]))
    var prefix = String(args[4])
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
    print(
        "LAYOUT", Int(Bool(plan_distinct(query))), frame.column("k").n_chunks()
    )
    if mode == "sizing":
        var sizes = chunked_distinct_capacities(frame, "k", "v")
        print("SIZING", sizes[0], sizes[1], sizes[2])
        return
    if mode == "phases":
        var matched = plan_distinct(query)
        var plan = matched.take()
        var segmented = chunked_distinct(plan, frame)
        for i in range(4):
            var obs = ArcPointer(DeviceObservation())
            var traced = query.copy()
            traced._plan._device_observation = obs
            var peak = -1
            var live = -1
            var result: DataFrame
            var t = HandoffTimings()
            if segmented:
                var start = perf_counter_ns()
                var scope = Scope(service=shared_service(), observation=obs)
                _ = scope.context()
                t.context_ns = Int(perf_counter_ns() - start)
                result = execute_chunked_distinct(frame, plan, scope, t)
                var allocation = scope.info()
                live = allocation[0]
                peak = allocation[1]
                scope.mark_success()
            else:
                var generic = execute_distinct(traced, True)
                result = generic[0].copy()
                t = generic[1].copy()
            print(
                "PHASE",
                i,
                Int(segmented),
                t.context_ns,
                t.upload_ns,
                t.kernel_ns,
                t.finish_ns,
                live,
                peak,
                obs[].completed_launches.load(),
                obs[].upload_bytes.load(),
                obs[].download_bytes.load(),
            )
            write_csv(result, prefix + "." + String(i) + ".csv")
        return
    if mode == "profile":
        var result = query.profile(accelerator=MetalRuntime())
        write_csv(result[0], prefix + ".0.csv")
        write_csv(result[1], prefix + ".profile.csv")
        return
    var reps = 4 if mode == "cpu" or mode == "metal" else 1
    var observed = List[DataFrame]()
    for i in range(reps):
        var observation = ArcPointer(DeviceObservation())
        var traced = query.copy()
        traced._plan._device_observation = observation
        var start = perf_counter_ns()
        var answer: DataFrame
        if mode == "cpu":
            answer = query.collect(engine="cpu")
        elif mode == "metal":
            answer = query.collect(accelerator=MetalRuntime())
        else:
            var pair = execute_distinct(traced, mode == "wrap")
            answer = pair[0].copy()
        var elapsed = Int(perf_counter_ns() - start)
        print("TIMING", i, elapsed)
        if mode == "copy" or mode == "wrap":
            print(
                "DIRECT",
                observation[].completed_launches.load(),
                observation[].upload_bytes.load(),
                observation[].download_bytes.load(),
            )
        observed.append(answer^)
    for i in range(len(observed)):
        write_csv(observed[i], prefix + "." + String(i) + ".csv")
