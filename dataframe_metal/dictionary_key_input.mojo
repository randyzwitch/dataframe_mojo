"""Borrow dictionary code windows and bound their shared translation tables."""
from std.memory import ArcPointer
from dataframe import DataFrame, DataType, Expr, LazyFrame
from dataframe.expr import COL
from dataframe.lazy import AGG, FILTER, SCAN_FRAME
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from .dictionary_domain import group_dictionary_domain, map_storage_bytes
from .dictionary_group import _signed_group_codes
from .dictionary_numeric_metadata import (
    DICTIONARY_MAP_STORAGE_BYTES,
    dictionary_map_words,
)


@fieldwise_init
struct DictionaryKeyInput(Copyable, Movable):
    var lowered: LazyFrame
    var labels: List[DataType]
    var mappings: List[ArcPointer[DictionaryCodeMap]]


def _uses_string_key(expr: Expr, keys: List[String]) -> Bool:
    for node in expr._nodes:
        if node.op == COL and node.text in keys:
            return True
    return False


def supports_dictionary_keys(region: LazyFrame) raises -> Bool:
    var last = len(region._plan._nodes) - 1
    if last < 1 or region._plan._nodes[0].kind != SCAN_FRAME:
        return False
    ref root = region._plan._nodes[last]
    if root.kind != AGG or root.left != last - 1:
        return False
    ref keys = root.group_keys()
    if not keys or len(keys) > 2 or (len(keys) == 2 and keys[0] == keys[1]):
        return False
    ref source = region._plan._frames[region._plan._nodes[0].source_slot()]
    if source.height() >= Int(Int32.max):
        return False
    for key in keys:
        if (
            key not in source.columns()
            or source.column(key).dtype() != DataType.STRING
        ):
            return False
    for i in range(1, last):
        ref node = region._plan._nodes[i]
        if (
            node.kind != FILTER
            or node.left != i - 1
            or len(node.exprs) != 1
            or _uses_string_key(node.exprs[0], keys)
        ):
            return False
    return True


def _lower(region: LazyFrame, source: DataFrame) raises -> LazyFrame:
    var last = len(region._plan._nodes) - 1
    var lowered = LazyFrame(_context=region._plan.with_input(source))
    for i in range(1, last):
        lowered = lowered.filter(region._plan._nodes[i].exprs[0])
    ref root = region._plan._nodes[last]
    lowered = lowered.group_by(
        root.group_keys(), maintain_order=root.maintain_order
    ).agg(root.exprs)
    lowered._plan._device_memory_limit = region._plan._device_memory_limit
    lowered._plan._device_observation = region._plan._device_observation
    return lowered^


def lower_dictionary_keys(
    region: LazyFrame,
    source: DataFrame,
    keys: List[String],
    *,
    allow_aliases: Bool = False,
) raises -> Optional[DictionaryKeyInput]:
    var frame = source.copy()
    var labels = List[DataType]()
    var mappings = List[ArcPointer[DictionaryCodeMap]]()
    var remaining = DICTIONARY_MAP_STORAGE_BYTES
    for key in keys:
        var source_key = source.column(key)
        var domain = group_dictionary_domain(
            source_key, map_budget=remaining, allow_aliases=allow_aliases
        )
        if not domain:
            return None
        var binding = domain.take()
        labels.append(binding[0])
        if binding[1]:
            remaining -= map_storage_bytes(binding[1].value()[])
        mappings.append(
            binding[1].value() if binding[1] else ArcPointer(
                DictionaryCodeMap()
            )
        )
        # Matching and sampling only borrow local code windows. Defer any
        # required per-page translation until the GPU placement executes.
        frame = frame.with_column(_signed_group_codes(source_key))
    var map_words = dictionary_map_words(mappings)
    if map_words < 0:
        return None
    var lowered = _lower(region, frame)
    return DictionaryKeyInput(lowered^, labels^, mappings^)
