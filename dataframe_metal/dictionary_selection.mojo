"""Ordered winners and exact distinct values grouped by dictionary string keys."""
from dataframe import DataFrame, LazyFrame
from dataframe.expr import FIRST, LAST, ARG_MIN, ARG_MAX, MIN, MAX, N_UNIQUE
from dataframe.lazy import AGG
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .dictionary_key_input import (
    DictionaryKeyInput,
    _uses_string_key,
    supports_dictionary_keys,
    lower_dictionary_keys,
)
from .distinct_plan import DistinctPlan, distinct_key, plan_distinct
from .distinct_properties import cardinality_key
from .distinct_reduce import execute_planned_distinct
from .group_properties import sample_group_tuples
from .mixed_ordered_plan import (
    MixedNumeric,
    MixedOrderedPlan,
    mixed_ordered_key,
    plan_mixed_ordered,
)
from .ordered_plan import ordered_key, plan_ordered
from .ordered_reduce import execute_planned_ordered
from .selection_labels import has_fragmented_selection_inputs


@fieldwise_init
struct DictionarySelection(Copyable, Movable):
    var input: DictionaryKeyInput
    var ordered: Optional[MixedOrderedPlan]
    var distinct: Optional[DistinctPlan]

    def identity(self) raises -> String:
        ref frame = self.input.lowered._plan._frames[0]
        var key: String
        var names: List[String]
        var retained: Bool
        if self.distinct:
            ref plan = self.distinct.value()
            retained = has_fragmented_selection_inputs(
                frame, plan.inputs, plan.keys
            )
            key = distinct_key(plan) + cardinality_key(
                plan, frame, self.input.mappings
            )
            names = plan.keys.value().names.copy()
        else:
            ref combined = self.ordered.value()
            ref plan = combined.ordered
            retained = has_fragmented_selection_inputs(
                frame, plan.inputs, plan.keys
            )
            key = mixed_ordered_key(
                combined
            ) if combined.numeric.fields else ordered_key(plan)
            names = plan.keys.value().names.copy()
        key += ":dictionary_labels:v1"
        if retained:
            key += ":retained_dictionary_windows:v1"
        var sizes = List[Int]()
        for i in range(len(names)):
            var size = len(self.input.labels[i].dictionary()[])
            sizes.append(size)
            ref mapping = self.input.mappings[i][]
            key += (
                ":labels" + String(size) + ":spans" + String(len(mapping.ends))
            )
            key += ":entries" + String(len(mapping.values))
            var mapped = 0
            var start = 0
            for span in range(len(mapping.ends)):
                if UInt32(mapping.descriptors[span]):
                    mapped += mapping.ends[span] - start
                start = mapping.ends[span]
            key += ":mapped_eighths" + String(
                (8 * mapped + frame.height() - 1) // max(1, frame.height())
            )
        return (
            key
            + sample_group_tuples(
                frame, names, sizes, self.input.mappings
            ).key()
        )


def plan_dictionary_selection(
    region: LazyFrame,
) raises -> Optional[DictionarySelection]:
    if len(region._plan._nodes) == 0:
        return None
    ref root = region._plan._nodes[len(region._plan._nodes) - 1]
    if root.kind != AGG:
        return None
    var ordered = False
    var distinct = False
    ref keys = root.group_keys()
    for expr in root.exprs:
        if not expr._nodes or _uses_string_key(expr, keys):
            return None
        var op = expr._nodes[len(expr._nodes) - 1].op
        ordered = ordered or op in [FIRST, LAST, ARG_MIN, ARG_MAX, MIN, MAX]
        distinct = distinct or op == N_UNIQUE
    if ordered == distinct:
        return None
    if not supports_dictionary_keys(region):
        return None
    ref source = region._plan._frames[region._plan._nodes[0].source_slot()]
    var matched = lower_dictionary_keys(
        region, source, keys, allow_aliases=True
    )
    if not matched:
        return None
    var input = matched.take()
    if distinct:
        var plan = plan_distinct(input.lowered)
        if plan:
            return DictionarySelection(input^, None, plan^)
    else:
        var plan = plan_ordered(input.lowered)
        if plan:
            return DictionarySelection(
                input^,
                Optional(MixedOrderedPlan(plan.take(), MixedNumeric())),
                None,
            )
        var mixed = plan_mixed_ordered(input.lowered)
        if mixed:
            return DictionarySelection(input^, mixed^, None)
    return None


def execute_dictionary_selection(
    region: LazyFrame, plan: DictionarySelection, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    ref frame = plan.input.lowered._plan._frames[0]
    ref original = region._plan._frames[region._plan._nodes[0].source_slot()]
    if plan.distinct:
        return execute_planned_distinct[translated_keys=True](
            region,
            plan.distinct.value(),
            frame,
            original,
            zero_copy,
            plan.input.mappings,
        )
    ref combined = plan.ordered.value()
    return execute_planned_ordered[translated_keys=True](
        region,
        combined.ordered,
        frame,
        original,
        zero_copy,
        plan.input.mappings,
        numeric=combined.numeric,
    )
