"""Finish native numeric states in the same encounter order as ordered tickets."""
from std.memory import bitcast
from dataframe import DataFrame, DataType, Series
from dataframe.expr import MEAN, SUM
from .group_finish import _finish_group_float
from .group_output import GroupOutput, group_order_words
from .mixed_ordered_plan import MixedNumeric
from .ordered_plan import OrderedPlan
from .ordered_finish import finish_ordered_words, finish_ordered_slots
from .accelerator.faults import data_fault


def finish_mixed_ordered(
    numeric: MixedNumeric,
    plan: OrderedPlan,
    frame: DataFrame,
    first: Span[UInt32, _],
    final: Span[UInt32, _],
    states: Span[UInt32, _],
    occupied: Span[UInt32, _],
) raises -> DataFrame:
    if not numeric.fields:
        return finish_ordered_words(plan, frame, first, final)
    var order = group_order_words(first) if plan.keys else List[Int]()
    if not plan.keys:
        order.append(0)
    var ordered = finish_ordered_slots(plan, frame, first, final, order)
    var keys = len(plan.keys.value().names) if plan.keys else 0
    var result = List[Series]()
    var names = ordered.columns()
    for i in range(keys):
        result.append(ordered.column(names[i]))
    var numeric_columns = List[GroupOutput]()
    for output in numeric.outputs:
        numeric_columns.append(
            GroupOutput(
                output, numeric.fields[output.field].dtype, False, len(order)
            )
        )
    var bins = List[Int128](length=9, fill=0)
    for ordinal in order:
        var slot = Int(occupied[ordinal]) if occupied else ordinal
        var base = slot * numeric.stride
        if states and (base < 0 or base + numeric.stride > len(states)):
            raise Error("Metal mixed reduction returned an invalid group slot")
        for i in range(len(numeric.outputs)):
            ref output = numeric.outputs[i]
            ref field = numeric.fields[output.field]
            var count = 0
            var integer = Int128(0)
            var floating = Float64(0)
            if states:
                var at = base + numeric.offsets[output.field]
                count = Int(states[at])
                var needs_value = output.op == MEAN or output.op == SUM
                if (
                    needs_value
                    and field.dtype == DataType.FLOAT32
                    and (output.op == MEAN or count >= output.min_count)
                ):
                    for j in range(9):
                        var raw = UInt64(states[at + 10 + j * 2]) | (
                            UInt64(states[at + 11 + j * 2]) << 32
                        )
                        bins[j] = Int128(bitcast[DType.int64](raw))
                    floating = _finish_group_float(
                        bins,
                        count,
                        Int(states[at + 8]),
                        Int(states[at + 9]),
                        states[at + 6],
                    )
                elif needs_value and field.dtype != DataType.FLOAT32:
                    var low = UInt64(states[at + 1]) | (
                        UInt64(states[at + 2]) << 32
                    )
                    integer = (
                        Int128(bitcast[DType.int32](states[at + 3])) << 64
                    ) + Int128(low)
                    # CPU bulk grouped Int64 summation may range-check its
                    # aggregate before applying min_count. Adjudicate only
                    # this ambiguous, suppressed overflow on CPU.
                    if (
                        output.op == SUM
                        and field.dtype == DataType.INT64
                        and count < output.min_count
                        and (
                            integer > Int128(Int64.max)
                            or integer < Int128(Int64.min)
                        )
                    ):
                        raise data_fault(
                            "mixed Int64 sum exceeds output range below min_count"
                        )
            numeric_columns[i].append(integer, floating, count, 0, 0, 0, 0, 0)
    var ready = List[Series]()
    while numeric_columns:
        ready.append(numeric_columns.pop(0).finish())
    for name in numeric.names:
        if name in names:
            result.append(ordered.column(name))
        else:
            for value in ready:
                if value.name() == name:
                    result.append(value.copy())
                    break
    return DataFrame(result^)
