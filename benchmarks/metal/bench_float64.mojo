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
from dataframe import Column, DataFrame, DataType, Series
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


def main() raises:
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
        for run in range(8):
            var start = perf_counter_ns()
            var cpu = _cpu(x)
            var middle = perf_counter_ns()
            var result = _candidate(x)
            var end = perf_counter_ns()
            _check(cpu.value(), expected)
            _check(result.column("m").float64().value(0), expected)
            print(n, run, middle - start, end - middle, expected, sep=",")
