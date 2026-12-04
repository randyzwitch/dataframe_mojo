"""Translate bounded local string dictionaries without expanding their row codes."""
from std.collections import Dict
from std.memory import ArcPointer
from dataframe import DataType, Series, StringColumn
from dataframe.dtype import CategoricalDictionary
from dataframe.storage.dictionary_domain import (
    DictionaryCodeMap,
    DictionarySnapshot,
    ChunkDictionaryTranslation,
)
from .group_layout import GENERAL_GROUP_LIMIT


def map_storage_bytes(mapping: DictionaryCodeMap) -> Int:
    return 4 * mapping.values.capacity() + 8 * (
        mapping.ends.capacity() + mapping.descriptors.capacity()
    )


def _reserve_map(
    mut mapping: DictionaryCodeMap, values: Int, spans: Int, budget: Int
) -> Bool:
    if budget < 0:
        return True
    var old_codes = mapping.values.capacity()
    var old_ends = mapping.ends.capacity()
    var old_descriptors = mapping.descriptors.capacity()
    var codes = (
        max(values, 2 * old_codes, 8) if values > old_codes else old_codes
    )
    var ends = max(spans, 2 * old_ends, 8) if spans > old_ends else old_ends
    var descriptors = (
        max(spans, 2 * old_descriptors, 8) if spans
        > old_descriptors else old_descriptors
    )
    # During reserve the allocator can hold both the new and old allocation.
    var peak = (
        4 * codes
        + 8 * (ends + descriptors)
        + max(
            4 * old_codes if codes > old_codes else 0,
            8 * old_ends if ends > old_ends else 0,
            8 * old_descriptors if descriptors > old_descriptors else 0,
        )
    )
    if peak > budget:
        return False
    mapping.values.reserve(codes)
    mapping.ends.reserve(ends)
    mapping.descriptors.reserve(descriptors)
    return True


def group_dictionary_domain(
    source: Series,
    *,
    map_budget: Int = -1,
    allow_aliases: Bool = False,
) raises -> Optional[Tuple[DataType, Optional[ArcPointer[DictionaryCodeMap]]]]:
    if source.dtype() != DataType.STRING:
        return None
    if source.is_chunked():
        var saved = source._chunked.value()[].cache[].translation()
        if saved and saved.value()[].current():
            if (
                map_budget >= 0
                and map_storage_bytes(saved.value()[].mapping[]) > map_budget
            ):
                return None
            return (saved.value()[].dtype, Optional(saved.value()[].mapping))
    var shared = Optional[DataType]()
    var mixed = False
    var aliases = False
    for chunk in source.chunks():
        if not chunk._data.isa[StringColumn]():
            return None
        ref strings = chunk._data[StringColumn]
        if not strings._codes:
            return None
        ref stored = strings._codes.value()[]
        if stored.rows or not stored.dtype.has_dictionary():
            return None
        var labels = stored.dtype.dictionary()
        if (
            labels[].grows
            or (labels[].canonical and not allow_aliases)
            or len(labels[]) >= GENERAL_GROUP_LIMIT
        ):
            return None
        aliases = aliases or Bool(labels[].canonical)
        if shared and not mixed:
            mixed = shared.value() != stored.dtype
        if not mixed:
            shared = stored.dtype
    if not shared:
        return None
    if not mixed and (not aliases or not len(source)):
        return (shared.take(), Optional[ArcPointer[DictionaryCodeMap]]())
    # The device's first-occurrence ticket and dense/sparse encodings have
    # fixed limits. Other physical plans may handle inputs outside them.
    if not len(source) or len(source) >= Int(Int32.max):
        return None
    var common = CategoricalDictionary()
    var ids = Dict[String, UInt32]()
    var known = Dict[Int, UInt64]()
    var maps = DictionaryCodeMap()
    var snapshots = List[DictionarySnapshot]()
    var end = 0
    for part in source.chunks():
        ref stored = part._data[StringColumn]._codes.value()[]
        var local = stored.dtype.dictionary()
        var identity = Int(local.ptr())
        var descriptor: UInt64
        if identity in known:
            descriptor = known[identity]
        else:
            var offset = len(maps.values)
            if offset + len(local[]) >= Int(UInt32.max):
                return None
            var direct = True
            for code in range(len(local[])):
                var label = String(local[].get(code))
                var mapped = ids.get(label, UInt32.max)
                if mapped == UInt32.max:
                    if len(common) + 1 >= GENERAL_GROUP_LIMIT:
                        return None
                    mapped = UInt32(len(common))
                    common.append(label)
                    ids[label^] = mapped
                if direct and mapped != UInt32(code):
                    # Materialize only nonidentity local lookups. Earlier
                    # positions are known identity codes and need no re-read.
                    if not _reserve_map(
                        maps, offset + len(local[]), len(maps.ends), map_budget
                    ):
                        return None
                    for previous in range(code):
                        maps.values.append(UInt32(previous))
                    direct = False
                if not direct:
                    maps.values.append(mapped)
            descriptor = (UInt64(len(local[])) << 32) | UInt64(
                0 if direct else offset + 1
            )
            known[identity] = descriptor
            snapshots.append(DictionarySnapshot(local))
        if len(part):
            end += len(part)
            if (
                maps.descriptors
                and maps.descriptors[len(maps.descriptors) - 1] == descriptor
            ):
                maps.ends[len(maps.ends) - 1] = end
            else:
                if not _reserve_map(
                    maps, len(maps.values), len(maps.ends) + 1, map_budget
                ):
                    return None
                maps.ends.append(end)
                maps.descriptors.append(descriptor)
    var dtype = DataType.categorical(common^, distinct=True)
    # The common dtype can also escape through the grouped output.
    snapshots.append(DictionarySnapshot(dtype.dictionary()))
    var mapping = ArcPointer(maps^)
    # Alias-aware plans may need a map even for a single owner. Keep those
    # maps private to this plan: older consumers assume unique local labels.
    if source.is_chunked() and not aliases:
        var translation = ArcPointer(
            ChunkDictionaryTranslation(dtype, mapping, snapshots^)
        )
        source._chunked.value()[].cache[].publish_translation(translation)
    return (dtype, Optional(mapping))
