"""Finish exact counts and both null policies from bounded GPU result state."""
from std.memory import bitcast
from dataframe.expr import LEN, SUM
from .multi_plan import ReductionOutput
from dataframe import DataType, Column, DataFrame, Series
from .distinct_plan import DistinctPlan
from .group_gather import gather_group_keys
from .group_output import group_order, GroupOutput


def finish_distinct(
    plan: DistinctPlan,
    frame: DataFrame,
    first: List[UInt32],
    counts: List[UInt32],
    nulls: List[UInt32],
    aggregates: List[UInt32],
) raises -> DataFrame:
    var slots = group_order(first) if plan.keys else List[Int]()
    if not plan.keys:
        slots.append(0)
    var columns = List[Series]()
    if plan.keys:
        columns = gather_group_keys(frame, plan.keys.value(), first, slots)
    for output in plan.outputs:
        if output.op == LEN or output.op == SUM:
            var rows = output.op == LEN
            var dtype = DataType.INT64 if rows else plan.sums[
                output.field
            ].dtype
            var column = GroupOutput(
                ReductionOutput(
                    output.field,
                    output.name.copy(),
                    output.op,
                    output.min_count,
                ),
                dtype,
                rows,
                len(slots),
            )
            for slot in slots:
                var at = slot * plan.aggregate_stride()
                if rows:
                    column.append(0, 0, 0, 0, 0, 0, 0, Int(aggregates[at]))
                else:
                    at += Int(plan.needs_rows) + 4 * output.field
                    var count = Int(aggregates[at])
                    var low = UInt64(aggregates[at + 1]) | (
                        UInt64(aggregates[at + 2]) << 32
                    )
                    var total = (
                        Int128(bitcast[DType.int32](aggregates[at + 3])) << 64
                    ) + Int128(low)
                    column.append(total, 0, count, 0, 0, count, 0, 0)
            columns.append(column^.finish())
            continue
        var values = List[Int64](capacity=len(slots))
        for slot in slots:
            var at = slot * len(plan.fields) + output.field
            var count = Int64(counts[at]) if counts else Int64(0)
            var missing = Int64(nulls[at]) if nulls else Int64(0)
            if missing > 1 or count < missing:
                raise Error("Metal distinct count state is inconsistent")
            values.append(count - missing if output.ignore_nulls else count)
        columns.append(Series(output.name.copy(), Column[Int64](values^)))
    return DataFrame(columns^)
