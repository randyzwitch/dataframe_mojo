"""Grouped moment execution and exact mathematical finishing.

The ordinary and moment aggregates share tuple discovery, predicate/value
evaluation, group counters and one readback. Direct GPU completion follows
an explicit mathematical accuracy bound, described in docs/dev/design/metal-moments.md.
"""
from std.memory import bitcast
from std.time import perf_counter_ns
from std.math import sqrt
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import VAR, STD, SUM, MEAN
from .group_plan import GroupedComposition
from .predicate_plan import PredicateComposition
from .moment_plan import (
    MomentOutput,
    MomentPlan,
    plan_moments,
    moment_output_sources,
)
from .moment_reduce import moment_masks
from .moment_finish import finish_variance
from .moment_inputs import coalesced_moment_frame
from .moment_compatibility import (
    require_cpu_moment_compatibility,
    require_cpu_moment_precision,
)
from .group_layout import GROUP_VALUE_WORDS, GROUP_MOMENT_WORDS
from .group_partials import GroupedPartials
from .group_general_reduce import general_partials
from .group_finish import finish_grouped
from .group_output import group_order
from .multi_plan import ReductionOutput
from .accelerator.gpu.group_moments import (
    GROUP_SQUARES,
    GROUP_MOMENT_SUM,
    GROUP_MOMENT_SPECIAL,
)
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings


def _signed_bin(words: List[UInt32], at: Int) -> Int128:
    return Int128(
        bitcast[DType.int64](UInt64(words[at]) | (UInt64(words[at + 1]) << 32))
    )


def finish_grouped_moments_math(
    plan: MomentPlan,
    frame: DataFrame,
    partials: GroupedPartials,
    cpu_compatible: Bool = False,
) raises -> DataFrame:
    if not plan.grouped:
        raise Error("Grouped moment finishing requires grouped states")
    return _finish_bound_grouped_moments(
        plan.selected,
        plan.grouped.value(),
        plan.outputs,
        frame,
        partials,
        cpu_compatible,
    )


def _finish_bound_grouped_moments(
    selected: PredicateComposition,
    group_binding: GroupedComposition,
    outputs: List[MomentOutput],
    frame: DataFrame,
    partials: GroupedPartials,
    cpu_compatible: Bool,
) raises -> DataFrame:
    var grouped = group_binding.copy()
    var nf = len(grouped.selected.bundle.fields)
    var capacity = len(partials.first)
    var blocks = partials.blocks
    var entries = capacity * blocks * nf
    if (
        nf < 1
        or blocks < 1
        or len(partials.states) != entries * GROUP_MOMENT_WORDS
        or len(partials.rows) != capacity * blocks
    ):
        raise Error("Metal grouped moment result does not match its schema")
    grouped.outputs = List[ReductionOutput]()
    var ordinary_fields = False
    for field in range(nf):
        grouped.selected.bundle.fields[field].needs_sum = False
    for output in outputs:
        if output.op != VAR and output.op != STD:
            ordinary_fields = ordinary_fields or output.field >= 0
            grouped.outputs.append(
                ReductionOutput(
                    output.field,
                    output.name.copy(),
                    output.op,
                    Int(output.parameter),
                )
            )
            if output.field >= 0 and (output.op == SUM or output.op == MEAN):
                grouped.selected.bundle.fields[output.field].needs_sum = True
    # Key ordering and row counts need no per-value state. Moment-only and
    # moment-plus-LEN queries avoid both compaction and ordinary decoding.
    var ordinary_states = List[UInt32]()
    if ordinary_fields:
        ordinary_states = List[UInt32](
            length=entries * GROUP_VALUE_WORDS, fill=0
        )
        for entry in range(entries):
            for word in range(GROUP_VALUE_WORDS):
                ordinary_states[
                    entry * GROUP_VALUE_WORDS + word
                ] = partials.states[entry * GROUP_MOMENT_WORDS + word]
    else:
        grouped.selected.bundle.fields.clear()
    var ordinary = finish_grouped(
        grouped,
        frame,
        blocks,
        partials.first,
        partials.rows,
        ordinary_states,
        partials.extrema,
    )
    var columns = List[Series]()
    for name in grouped.keys.names:
        columns.append(ordinary.column(name).copy())
    var order = group_order(partials.first)
    var sources = moment_output_sources(outputs)
    var shared = List[Bool](length=len(outputs), fill=False)
    for i in range(len(sources)):
        if sources[i] != i:
            shared[sources[i]] = True
    var cached_values = List[List[Float64]]()
    var cached_validity = List[List[Bool]]()
    for _ in outputs:
        cached_values.append(List[Float64]())
        cached_validity.append(List[Bool]())
    for i in range(len(outputs)):
        ref output = outputs[i]
        if output.op != VAR and output.op != STD:
            columns.append(ordinary.column(output.name).copy())
            continue
        var values = List[Float64]()
        var validity = List[Bool]()
        if sources[i] == i:
            var field = output.field
            if field < 0 or field >= nf:
                raise Error("Metal grouped moment output has an invalid field")
            var floating = (
                selected.bundle.fields[field].dtype == DataType.FLOAT32
            )
            for slot in order:
                var sums = List[Int128](length=9 if floating else 2, fill=0)
                var squares = List[Int128](length=18 if floating else 4, fill=0)
                var count = 0
                var non_finite = False
                for block in range(blocks):
                    var at = (
                        (slot * blocks + block) * nf + field
                    ) * GROUP_MOMENT_WORDS
                    count += Int(partials.states[at])
                    non_finite = non_finite or Bool(
                        partials.states[at + GROUP_MOMENT_SPECIAL]
                    )
                    for bin in range(len(sums)):
                        sums[bin] += _signed_bin(
                            partials.states,
                            at
                            + (10 if floating else GROUP_MOMENT_SUM)
                            + bin * 2,
                        )
                    for bin in range(len(squares)):
                        squares[bin] += _signed_bin(
                            partials.states, at + GROUP_SQUARES + bin * 2
                        )
                var answer = finish_variance(
                    sums,
                    squares,
                    count,
                    Int(output.parameter),
                    -149 if floating else 0,
                    False,
                    non_finite,
                )
                if cpu_compatible and answer:
                    require_cpu_moment_compatibility(
                        sums,
                        count,
                        Int(output.parameter),
                        -149 if floating else 0,
                        answer.value(),
                    )
                    if answer.value() != 0:
                        require_cpu_moment_precision(squares, count)
                values.append(answer.value() if answer else Float64(0))
                validity.append(Bool(answer))
            if shared[i]:
                cached_values[i] = values.copy()
                cached_validity[i] = validity.copy()
        else:
            values = cached_values[sources[i]].copy()
            validity = cached_validity[sources[i]].copy()
        if output.op == STD:
            for row in range(len(values)):
                values[row] = sqrt(values[row])
        columns.append(Series(output.name, Column[Float64](values^, validity)))
    return DataFrame(columns^)


def execute_grouped_moments_math(
    region: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var matched = plan_moments(region)
    if not matched or not matched.value().grouped:
        raise Error("Metal grouped moments did not accept this region")
    var plan = matched.take()
    var frame = region._plan._frames[
        region._plan._nodes[0].source_slot()
    ].copy()
    if frame.height() >= Int(Int32.max):
        raise Error("Metal unsupported [handoff]: 2**31 or more rows")
    var timings = HandoffTimings()
    if frame.height() == 0:
        var started = Int(perf_counter_ns())
        var empty = GroupedPartials(
            List[UInt32](), List[UInt32](), List[UInt32](), List[Int64](), 1
        )
        var result = finish_grouped_moments_math(plan, frame, empty)
        timings.finish_ns = Int(perf_counter_ns()) - started
        return (result^, timings^)
    comptime if not METAL_TARGET:
        raise Error("Metal grouped moments require an Apple compilation target")
    else:
        var input_ns = 0
        if zero_copy and len(plan.selected.bundle.fields) == 4:
            var input_started = Int(perf_counter_ns())
            frame = coalesced_moment_frame(
                frame, len(plan.selected.bundle.fields)
            )
            input_ns = Int(perf_counter_ns()) - input_started
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        _ = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        var masks = moment_masks(plan)
        var partials = general_partials[True](
            plan.grouped.value(),
            frame,
            scope,
            zero_copy,
            timings,
            moment_mask=masks[0],
        )
        timings.upload_ns += input_ns
        started = Int(perf_counter_ns())
        var answer = finish_grouped_moments_math(
            plan, frame, partials, cpu_compatible=True
        )
        timings.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (answer^, timings^)
