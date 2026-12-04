"""Pack shared dictionary tables once, with indices relative to each window."""
from std.memory import ArcPointer
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from .accelerator.faults import data_fault
from .dictionary_numeric_metadata import DICTIONARY_MAP_WORDS, map_extent_fits


def window_map_layout(
    base_width: Int, windows: Int, maps: List[ArcPointer[DictionaryCodeMap]]
) raises -> Tuple[Int, Int]:
    var tables = 0
    var values = 0
    for mapping in maps:
        if mapping[].values:
            tables += 4
            values += (len(mapping[].values) + 1) // 2
    # The same 32 MiB allowance covers the host and device copies together.
    # Charge per-window map headers, including repeated dictionary owners.
    if values > DICTIONARY_MAP_WORDS or (
        tables and windows > (DICTIONARY_MAP_WORDS - values) // tables
    ):
        raise data_fault("Dictionary window maps exceed their allocation limit")
    var width = base_width + tables
    if width <= 0 or windows < 0 or windows > (1 << 30) // width:
        raise data_fault("Dictionary window record index exceeds its range")
    var records = windows * width
    if not map_extent_fits(records, values):
        raise data_fault("Dictionary window map index exceeds its range")
    return (width, records + values)


def write_window_maps(
    mut words: List[UInt64],
    maps: List[ArcPointer[DictionaryCodeMap]],
    base: Int,
    rows: Int,
    first_table: Int,
    values_start: Int,
) raises:
    var table = first_table
    var values = values_start
    for key in range(len(maps)):
        if words[12 + key] >> 34:
            raise data_fault("Dictionary tuple key descriptor exceeds 34 bits")
        ref mapping = maps[key][]
        if not mapping.values:
            continue
        var span = mapping.span(base)
        if span >= len(mapping.ends) or rows > mapping.ends[span] - base:
            raise Error("Metal dictionary window crosses its local code domain")
        # Keys and validity are window-local; tickets remain global. The tuple
        # lookup therefore sees exactly one span ending at this window's length.
        words[12 + key] |= UInt64(table) << 34
        words[table] = 1
        words[table + 1] = UInt64(values)
        words[table + 2] = UInt64(rows)
        words[table + 3] = mapping.descriptors[span]
        table += 4
        values += (len(mapping.values) + 1) // 2


def append_window_values(
    mut words: List[UInt64], maps: List[ArcPointer[DictionaryCodeMap]]
):
    for mapping in maps:
        ref values = mapping[].values
        for i in range(0, len(values), 2):
            var pair = UInt64(values[i])
            if i + 1 < len(values):
                pair |= UInt64(values[i + 1]) << 32
            words.append(pair)
