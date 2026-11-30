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


def group_dictionary_domain(
    source: Series,
) raises -> Optional[Tuple[DataType, Optional[ArcPointer[DictionaryCodeMap]]]]:
    if source.dtype() != DataType.STRING:
        return None
    if source.is_chunked():
        var saved = source._chunked.value()[].cache[].translation()
        if saved and saved.value()[].current():
            return (saved.value()[].dtype, Optional(saved.value()[].mapping))
    var shared = Optional[DataType]()
    var mixed = False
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
            or labels[].canonical
            or len(labels[]) >= GENERAL_GROUP_LIMIT
        ):
            return None
        if shared and not mixed:
            mixed = shared.value() != stored.dtype
        if not mixed:
            shared = stored.dtype
    if not shared:
        return None
    if not mixed:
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
                maps.values.append(mapped)
                direct = direct and mapped == UInt32(code)
            if direct:
                maps.values.resize(offset, 0)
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
                maps.ends.append(end)
                maps.descriptors.append(descriptor)
    var dtype = DataType.categorical(common^, distinct=True)
    # The common dtype can also escape through the grouped output.
    snapshots.append(DictionarySnapshot(dtype.dictionary()))
    var mapping = ArcPointer(maps^)
    var translation = ArcPointer(
        ChunkDictionaryTranslation(dtype, mapping, snapshots^)
    )
    source._chunked.value()[].cache[].publish_translation(translation)
    return (dtype, Optional(mapping))
