"""Evaluate a global binary64 mean using one synthetic group.

The grouped path accepts one Int32/Int64 key and up to four direct numeric
mean inputs including a float. A constant Int32 key forces one ordered sum.
Charge creation of the key, grouping, synchronization and host division to
the candidate. Both sides consume the same already materialized Series.
"""
from std.math import isnan
from std.memory import bitcast
from std.time import perf_counter_ns
from dataframe.aggregation.reducer import _sum_floats
from dataframe.aggregation.scalar_states import FloatSumState
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.accelerator.gpu.query_scope import Scope, shared_service
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from dataframe_metal.fractional_mean_plan import FractionalMeans
from dataframe_metal.fractional_mean_reduce import scan_fractional_means


def _cpu(x: Series) raises -> Optional[Float64]:
    # Direct global reducer, without compiling a full LazyFrame runtime.
    var totals = List[FloatSumState](length=1, fill=FloatSumState())
    _sum_floats[DType.float64](x.float64(), 0, False, List[Int](), totals)
    if not totals[0].count:
        return None
    return totals[0].total / Float64(totals[0].count)


def _check(actual: Float64, expected: Float64) raises:
    if isnan(expected) and isnan(actual):
        return
    if bitcast[DType.uint64](actual) != bitcast[DType.uint64](expected):
        raise Error(String("Expected ", expected, ", got ", actual))


def _candidate(x: Series) raises -> DataFrame:
    var key = Series("key", Column[Int32](List[Int32](length=len(x), fill=0)))
    var frame = DataFrame([key^, x.copy()])
    var plan = FractionalMeans(
        "key", DataType.INT32, ["x"], [DataType.FLOAT64], ["m"], [0], True
    )
    var scope = Scope(service=shared_service())
    var timings = HandoffTimings()
    var result = scan_fractional_means(frame, plan, scope, True, timings)
    scope.mark_success()
    return result^


def _case(values: List[Float64], expected: Float64) raises:
    var x = Series("x", Column[Float64](values.copy()))
    var result = _candidate(x)
    _check(result.column("m").float64().value(0), expected)
    _check(_cpu(x).value(), expected)


def _check_chunk_order() raises:
    # One synthetic group adds in row order. The ungrouped CPU reducer
    # merges a rounded sum per chunk. The two orders can differ by 1/3.
    var big = Float64(1 << 53)
    var x = Series._from_chunks(
        [
            Series("x", Column[Float64]([big])),
            Series("x", Column[Float64]([1, -big])),
        ]
    )
    var grouped = _candidate(x)
    _check(grouped.item(0, "m").float64(), 0)
    var plan = DataFrame([x^]).lazy().select(col("x").mean())
    var result = plan.collect(engine="cpu").item().float64()
    _check(plan.collect(engine="accel").item().float64(), result)
    _check(plan.collect(engine="auto").item().float64(), result)
    print(
        "split cancellation public mean",
        result,
        "one group",
        grouped.item(0, "m").float64(),
    )


def _compare_queries(x: Series, expected: Float64) raises:
    var plan = DataFrame([x.copy()]).lazy().select(col("x").mean())
    var forced = plan.profile(engine="accel")
    _check(forced[0].item().float64(), expected)
    var fallback = False
    ref report = forced[1]
    for row in range(report.height()):
        if (
            report.item(row, "result_used").bool()
            and report.item(row, "device_status").string() == "cpu_fallback"
        ):
            if (
                report.item(row, "gpu_launches").int64() != 0
                or report.item(row, "result_device").string() != "cpu"
            ):
                raise Error("Unexpected global mean placement")
            print(
                "global fallback",
                len(x),
                report.item(row, "fallback_reason").string(),
            )
            fallback = True
    if not fallback:
        raise Error("Expected a CPU fallback for the ungrouped Float64 mean")
    var key_check = Series(
        "key", Column[Int32](List[Int32](length=len(x), fill=0))
    )
    var grouped_check = (
        DataFrame([key_check^, x.copy()])
        .lazy()
        .group_by("key", maintain_order=True)
        .agg(col("x").mean().alias("m"))
        .profile(engine="accel")
    )
    _check(grouped_check[0].item(0, "m").float64(), expected)
    var on_device = False
    ref details = grouped_check[1]
    for row in range(details.height()):
        if (
            details.item(row, "result_used").bool()
            and details.item(row, "result_device").string() == "metal"
            and details.item(row, "gpu_completed_launches").int64() > 0
        ):
            on_device = True
    if not on_device:
        raise Error("Expected the one-group candidate to complete on Metal")
    # Rotate CPU, auto, forced fallback and forced grouped candidate.
    for run in range(8):
        for slot in range(4):
            var mode = (run + slot) % 4
            var start = perf_counter_ns()
            var value: Float64
            if mode == 3:
                # Include the extra key, grouping and public result access.
                var key = Series(
                    "key", Column[Int32](List[Int32](length=len(x), fill=0))
                )
                var grouped = (
                    DataFrame([key^, x.copy()])
                    .lazy()
                    .group_by("key", maintain_order=True)
                    .agg(col("x").mean().alias("m"))
                )
                value = grouped.collect(engine="accel").item(0, "m").float64()
            else:
                var engine = "cpu" if mode == 0 else (
                    "auto" if mode == 1 else "accel"
                )
                value = plan.collect(engine=engine).item().float64()
            var elapsed = perf_counter_ns() - start
            _check(value, expected)
            print("query", len(x), run, mode, elapsed)


def main() raises:
    _check_chunk_order()
    print(
        "query rows run mode elapsed_ns (0 CPU, 1 auto, 2 forced fallback, 3 grouped)"
    )
    # Binary64 rounds 2**53 + 1 back to 2**53 before cancellation.
    var big = Float64(1 << 53)
    _case([big, 1, -big], 0)
    _case([big, -big, 1], Float64(1) / 3)
    _case([Float64(16777217), -16777216], 0.5)
    var tiny = bitcast[DType.float64](UInt64(1))
    _case([tiny, tiny], tiny)
    _case([-tiny, 0], bitcast[DType.float64](UInt64(1) << 63))
    _case([-Float64(0), Float64(0)], 0)
    var infinity = bitcast[DType.float64](UInt64(0x7FF0000000000000))
    var quiet = bitcast[DType.float64](UInt64(0x7FF8000000000001))
    _case([infinity, 1], infinity)
    _case([-infinity, 1], -infinity)
    _case([infinity, -infinity], quiet)
    _case([quiet, 1], quiet)
    var missing = Series("x", Column[Float64]([1, 2], [False, False]))
    if _candidate(missing).column("m").null_count() != 1:
        raise Error("Expected null on Metal")
    if _cpu(missing):
        raise Error("Expected null on CPU")
    print("rows,run,cpu_ns,metal_ns,mean")
    for n in [1024, 65536, 65537, 1048576]:
        # Each eight-row period has seven valid entries summing to 28.
        var values = List[Float64](capacity=n + 1)
        var valid = List[Bool](capacity=n + 1)
        for i in range(n + 1):
            values.append(Float64(i % 8))
            valid.append(i % 8 != 0)
        var x = Series("x", Column[Float64](values^, valid)).slice(1, n)
        var count = n - n // 8
        var remainder = n % 8
        var expected = Float64(
            28 * (n // 8) + remainder * (remainder + 1) // 2
        ) / Float64(count)
        _compare_queries(x, expected)
        for run in range(8):
            var start = perf_counter_ns()
            var cpu = _cpu(x)
            var middle = perf_counter_ns()
            var result = _candidate(x)
            var end = perf_counter_ns()
            _check(cpu.value(), expected)
            _check(result.column("m").float64().value(0), expected)
            print(n, run, middle - start, end - middle, expected, sep=",")
