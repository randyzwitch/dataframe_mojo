"""Apply numeric group programs to dictionary-backed string keys."""
from std.memory import ArcPointer
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, COUNT, LEN, MEAN, SUM, NULL_COUNT
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from .accelerator.faults import data_fault
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .chunked_numeric_reduce import native_numeric_layout
from .dictionary_numeric_metadata import dictionary_map_words
from .group_general_reduce import scan_general_groups
from .group_layout import GROUP_CAPACITY_RETRY, GENERAL_TABLE_LIMIT
from .group_output import group_order_words
from .group_finish import append_group_values, gather_group_keys
from .group_partials import GroupedPartials
from .accelerator.gpu.query_scope import Scope, shared_service
from .dictionary_key_input import (
    _uses_string_key,
    supports_dictionary_keys,
    lower_dictionary_keys,
)
from .group_plan import GroupedComposition, grouped_key, plan_grouped
from .group_properties import sample_group_tuples
from .group_reduce import execute_planned_grouped


@fieldwise_init
struct DictionaryNumeric(Copyable, Movable):
    var keys: List[String]
    var labels: List[DataType]
    var mappings: List[ArcPointer[DictionaryCodeMap]]
    var lowered: LazyFrame
    var composition: GroupedComposition

    def identity(self) raises -> String:
        ref source = self.lowered._plan._frames[0]
        var sizes = List[Int]()
        var key = String("dictionary_numeric:v1:") + grouped_key(
            self.composition
        )
        for i in range(len(self.keys)):
            var size = len(self.labels[i].dictionary()[])
            sizes.append(size)
            key += ":labels" + String(size)
            if self.mappings:
                ref mapping = self.mappings[i][]
                key += ":spans" + String(len(mapping.ends))
                key += ":translation_entries" + String(len(mapping.values))
                var mapped = 0
                var start = 0
                for j in range(len(mapping.ends)):
                    if UInt32(mapping.descriptors[j]):
                        mapped += mapping.ends[j] - start
                    start = mapping.ends[j]
                key += ":mapped_eighths" + String(
                    (mapped * 8 + source.height() - 1)
                    // max(1, source.height())
                )
        key += sample_group_tuples(
            source, self.keys, sizes, self.mappings
        ).key()
        if self.mappings:
            return key + ":mapped_tuple:v1"
        return (
            key
            + ":layout"
            + String(
                native_numeric_layout(self.lowered, self.composition, source)
            )
        )


def plan_dictionary_numeric(
    region: LazyFrame,
) raises -> Optional[DictionaryNumeric]:
    if not supports_dictionary_keys(region):
        return None
    ref source = region._plan._frames[region._plan._nodes[0].source_slot()]
    ref root = region._plan._nodes[len(region._plan._nodes) - 1]
    ref keys = root.group_keys()
    var extended = False
    for expr in root.exprs:
        var n = len(expr._nodes)
        if n < 2:
            return None
        ref aggregate = expr._nodes[n - 1]
        ref first = expr._nodes[0]
        if _uses_string_key(expr, keys) and not (
            n == 2
            and first.op == COL
            and aggregate.left == 0
            and aggregate.op in [COUNT, LEN, NULL_COUNT]
        ):
            return None
        if n > 2 or aggregate.op == NULL_COUNT:
            extended = True
        elif (
            first.op == COL
            and aggregate.op in [SUM, MEAN]
            and first.text in source.columns()
            and source.column(first.text).dtype() == DataType.FLOAT32
        ):
            extended = True
    if not extended:
        return None
    var binding = lower_dictionary_keys(region, source, keys)
    if not binding:
        return None
    var input = binding.take()
    if not dictionary_map_words(input.mappings):
        input.mappings.clear()
    var composed = plan_grouped(input.lowered)
    if not composed:
        return None
    return DictionaryNumeric(
        keys.copy(),
        input.labels.copy(),
        input.mappings.copy(),
        input.lowered.copy(),
        composed.take(),
    )


def _mapped_groups(
    region: LazyFrame,
    plan: DictionaryNumeric,
    zero_copy: Bool,
) raises -> Tuple[DataFrame, HandoffTimings]:
    ref source = plan.lowered._plan._frames[0]
    var timings = HandoffTimings()
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var started = Int(perf_counter_ns())
    _ = scope.context()
    timings.context_ns = Int(perf_counter_ns()) - started
    var sizes = List[Int]()
    for labels in plan.labels:
        sizes.append(len(labels.dictionary()[]))
    var sample = sample_group_tuples(source, plan.keys, sizes, plan.mappings)
    var capacity = max(1024, sample.capacity())
    var partial: GroupedPartials
    for attempt in range(2):
        try:
            partial = scan_general_groups[
                True, False, True, 7, False, translated_keys=True
            ](
                plan.composition,
                source,
                scope,
                zero_copy,
                timings,
                capacity,
                mappings=plan.mappings,
            )
            break
        except error:
            if String(error) != GROUP_CAPACITY_RETRY:
                raise error^
            if capacity == GENERAL_TABLE_LIMIT:
                raise data_fault("grouped reduction exceeded 65536 groups")
            capacity = GENERAL_TABLE_LIMIT
    else:
        raise Error("Dictionary tuple capacity retry did not complete")
    started = Int(perf_counter_ns())
    var order = group_order_words(Span(partial.first))
    var keys = gather_group_keys(
        plan.composition, source, order, Span(partial.first)
    )
    # Only winning row tickets need output codes. Reuse their gathered local
    # codes and remap at most 65,536 results per key, including nullable keys.
    for k in range(len(keys)):
        ref mapping = plan.mappings[k][]
        if not mapping.values:
            continue
        var codes = keys[k].int32()
        var result = List[Int32](capacity=len(order))
        var bits = List[UInt8](length=(len(order) + 7) // 8, fill=0)
        for i in range(len(order)):
            if not codes.is_valid(i):
                result.append(0)
                continue
            var span = mapping.span(Int(partial.first[order[i]]))
            var descriptor = mapping.descriptors[span]
            var code = Int(codes._get(i))
            if code < 0 or code >= Int(descriptor >> 32):
                raise data_fault("dictionary code exceeds its local domain")
            var start = Int(UInt32(descriptor))
            result.append(
                Int32(mapping.values[start - 1 + code]) if start else Int32(
                    code
                )
            )
            bits[i // 8] |= UInt8(1) << UInt8(i % 8)
        keys[k] = Series(
            plan.keys[k], Column[Int32](values=result^, bits=bits^)
        )
    append_group_values(
        keys,
        plan.composition,
        Span(order),
        partial.blocks,
        Span(partial.rows),
        Span(partial.states),
        partial.extrema,
    )
    var frame = DataFrame(keys^)
    timings.finish_ns = Int(perf_counter_ns()) - started
    scope.mark_success()
    return (frame^, timings^)


def execute_dictionary_numeric(
    region: LazyFrame, plan: DictionaryNumeric, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var reduced: Tuple[DataFrame, HandoffTimings]
    if plan.mappings:
        reduced = _mapped_groups(region, plan, zero_copy)
    else:
        var lowered = plan.lowered.copy()
        lowered._plan._device_memory_limit = region._plan._device_memory_limit
        lowered._plan._device_observation = region._plan._device_observation
        # Adjudicate the original string query when an exact Float32 sum cannot
        # be proven; numeric-key CPU grouping may use a different order.
        reduced = execute_planned_grouped(
            lowered, plan.composition, zero_copy, ordered_mean_retry=False
        )
    var started = Int(perf_counter_ns())
    var result = reduced[0].copy()
    for i in range(len(plan.keys)):
        result = result.with_column(
            result.column(plan.keys[i])
            .cast(DataType.UINT32)
            .with_dtype(plan.labels[i])
            .cast(DataType.STRING)
        )
    var timings = reduced[1].copy()
    timings.finish_ns += Int(perf_counter_ns()) - started
    return (result^, timings^)
