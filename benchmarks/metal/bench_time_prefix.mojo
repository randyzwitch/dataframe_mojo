"""Compare both Metal reductions on the same precomputed rolling bounds."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.dynamic_ranges import (
    execute_dynamic_ranges,
    plan_rolling_ranges,
)


def main() raises:
    # Even the largest case fits the direct path's 32M visit limit.
    var times = List[Int64]()
    var flags = List[Bool]()
    var amounts = List[Int64]()
    var valid = List[Bool]()
    for i in range(8192):
        times.append(Int64(i))
        flags.append(i % 3 == 0)
        amounts.append(Int64(i - 4096) * 4294967297)
        valid.append(i % 11 != 0)
    var frame = DataFrame(
        [
            Series("t", Column[Int64](times^)).with_dtype(DataType.DATE),
            Series("flag", Column[Bool](flags^, valid)),
            Series("amount", Column[Int64](amounts^, valid)),
        ]
    )
    print("column period trial prefix elapsed_ns")
    for field in ["flag", "amount"]:
        for period in ["16d", "256d", "4096d"]:
            var q = (
                frame.lazy()
                .rolling("t", period)
                .agg(col(field).sum().alias("s"))
            )
            var expected = q.collect(engine="cpu")
            var ranges = plan_rolling_ranges(q, frame, frame.column("t"))
            var plan = ranges.take()
            # Warm each path once, then alternate which one goes first.
            for trial in range(10):
                for step in range(2):
                    plan.prefix = (trial + step) % 2 == 1
                    var start = perf_counter_ns()
                    var result, _ = execute_dynamic_ranges(q, plan, True)
                    var elapsed = perf_counter_ns() - start
                    if not result.equals(expected):
                        raise Error("Metal rolling sum disagrees with CPU")
                    if trial:
                        print(field, period, trial, plan.prefix, elapsed)
