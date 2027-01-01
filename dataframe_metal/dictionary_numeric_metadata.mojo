"""Packed dictionary span descriptors for the general tuple hash scan."""
from std.memory import ArcPointer
from dataframe import DataFrame, DataType
from .group_key_format import ALIAS_OFFSET_LIMIT, ALIAS_OFFSET_SHIFT
from dataframe.storage.dictionary_domain import DictionaryCodeMap

# This allowance covers both the host metadata and its device copy. Code and
# validity buffers remain the ordinary native inputs regardless of row count.
comptime DICTIONARY_MAP_STORAGE_BYTES = 32 * 1024 * 1024
comptime DICTIONARY_MAP_WORDS = (32 * 1024 * 1024) // (2 * 8)


def map_word_count(spans: Int, entries: Int, remaining: Int) -> Int:
    if not entries:
        return 0
    if remaining < 2 or spans <= 0 or spans > (remaining - 2) // 2:
        return -1
    var header = 2 + 2 * spans
    if entries < 0 or entries > 2 * (remaining - header):
        return -1
    return header + (entries + 1) // 2


def dictionary_map_words(maps: List[ArcPointer[DictionaryCodeMap]]) -> Int:
    var total = 0
    for mapping in maps:
        var count = map_word_count(
            len(mapping[].ends),
            len(mapping[].values),
            DICTIONARY_MAP_WORDS - total,
        )
        if count < 0:
            return -1
        total += count
    return total


def map_extent_fits(base_words: Int, map_words: Int) -> Bool:
    # A descriptor addresses words 0 through 2**30-1. Check the exclusive
    # end against 2**30 by subtraction, including the existing numeric program.
    comptime LIMIT = 1 << 30
    return 0 <= base_words <= LIMIT and 0 <= map_words <= LIMIT - base_words


def pack_dictionary_maps(
    mut words: List[UInt64], maps: List[ArcPointer[DictionaryCodeMap]]
) raises:
    var extra = dictionary_map_words(maps)
    if extra < 0:
        raise Error("Dictionary tuple metadata exceeds its allocation limit")
    var at = len(words)
    if at < 12 + len(maps) or not map_extent_fits(at, extra):
        raise Error("Dictionary tuple metadata exceeds its 30-bit word index")
    # Check every key before touching the destination. The translated kernel
    # treats a nonzero high field as a table index, including on unmapped keys.
    for key in range(len(maps)):
        if words[12 + key] >> 34:
            raise Error("Dictionary tuple key descriptor exceeds 34 bits")
    words.resize(at + extra, 0)
    for key in range(len(maps)):
        ref mapping = maps[key][]
        if not mapping.values:
            continue
        # The low 34 bits retain the numeric dtype, nullability and UInt32
        # bitmap offset. The remaining bits point at this key's span index.
        words[12 + key] |= UInt64(at) << 34
        words[at] = UInt64(len(mapping.ends))
        var values = at + 2 + 2 * len(mapping.ends)
        words[at + 1] = UInt64(values)
        for i in range(len(mapping.ends)):
            words[at + 2 + 2 * i] = UInt64(mapping.ends[i])
            words[at + 3 + 2 * i] = mapping.descriptors[i]
        for i in range(len(mapping.values)):
            words[values + i // 2] |= UInt64(mapping.values[i]) << UInt64(
                32 * (i % 2)
            )
        at = values + (len(mapping.values) + 1) // 2


def resident_alias_words(
    schema: DataFrame, keys: List[String], base: Int
) raises -> Int:
    """A settled snapshot has a single dictionary per key, with no span table."""
    var extra = 0
    for name in keys:
        var dtype = schema.column(name).dtype()
        if not dtype.is_categorical():
            continue
        var labels = dtype.dictionary()
        var n = len(labels[].canonical)
        if n:
            if dtype.physical() != DataType.UINT32 or n != len(labels[]):
                raise Error("Invalid resident dictionary aliases")
            extra += 1 + (n + 1) // 2
    if extra > DICTIONARY_MAP_WORDS or base > ALIAS_OFFSET_LIMIT - extra:
        raise Error("Resident dictionary aliases exceed the metadata limit")
    return extra


def pack_resident_aliases(
    mut words: List[UInt64], schema: DataFrame, keys: List[String], extra: Int
) raises:
    var at = len(words)
    words.resize(at + extra, 0)
    for key in range(len(keys)):
        var dtype = schema.column(keys[key]).dtype()
        if not dtype.is_categorical():
            continue
        var labels = dtype.dictionary()
        ref codes = labels[].canonical
        if not codes:
            continue
        # Only UInt32 has this encoding. In particular a packed Boolean
        # keeps its independent bit offset when it shares the tuple.
        if ((words[12 + key] >> 34) & 15) != 7 or at + 1 + (
            len(codes) + 1
        ) // 2 > len(words):
            raise Error("Invalid resident dictionary descriptor")
        words[12 + key] |= UInt64(at) << ALIAS_OFFSET_SHIFT
        words[at] = UInt64(len(codes))
        at += 1
        for i in range(len(codes)):
            words[at + i // 2] |= UInt64(codes[i]) << UInt64(32 * (i % 2))
        at += (len(codes) + 1) // 2
    if at != len(words):
        raise Error("Resident dictionary changed during group planning")
