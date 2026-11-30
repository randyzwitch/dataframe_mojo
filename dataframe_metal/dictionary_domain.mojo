"""Translate bounded local string dictionaries without expanding their row codes."""
from std.collections import Dict
from dataframe import DataType, Series, StringColumn
from dataframe.dtype import CategoricalDictionary
from .group_layout import GENERAL_GROUP_LIMIT


struct DictionaryCodeMap(Copyable, Movable):
    # Ends are exclusive logical row offsets. A descriptor stores the local
    # label count above a one-based lookup offset (zero means identity).
    var ends: List[Int]
    var descriptors: List[UInt64]
    var values: List[UInt32]

    def __init__(out self):
        self.ends = List[Int]()
        self.descriptors = List[UInt64]()
        self.values = List[UInt32]()

    def span(self, row: Int) -> Int:
        var lo = 0
        var hi = len(self.ends)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if self.ends[mid] <= row:
                lo = mid + 1
            else:
                hi = mid
        return lo


def group_dictionary_domain(
    source: Series,
) raises -> Optional[Tuple[DataType, DictionaryCodeMap]]:
    if source.dtype() != DataType.STRING:
        return None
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
        return (shared.take(), DictionaryCodeMap())
    # The device's first-occurrence ticket and dense/sparse encodings have
    # fixed limits. Other physical plans may handle inputs outside them.
    if not len(source) or len(source) >= Int(Int32.max):
        return None
    var common = CategoricalDictionary()
    var ids = Dict[String, UInt32]()
    var known = Dict[Int, UInt64]()
    var maps = DictionaryCodeMap()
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
    return (DataType.categorical(common^, distinct=True), maps^)
