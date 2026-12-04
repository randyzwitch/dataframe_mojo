"""Bounded key samples distinguish grouped placement costs.

These samples describe cost only. GPU hashing independently discovers every
actual group, checks its cardinality limit, and computes the complete result.
"""
from std.bit import next_power_of_two
from std.collections import Dict
from std.random.philox import Random
from dataframe import Column, DataFrame, DataType, LazyFrame, Series

from std.memory import ArcPointer
from .dictionary_domain import DictionaryCodeMap
from .group_keys import sample_key_word


def group_properties(region: LazyFrame, key: String) raises -> String:
    ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
    var source = frame.column(key)
    var samples = min(4096, frame.height())
    if not samples:
        return ":sample:empty"
    var counts = Dict[Int64, Int]()
    var nulls = 0
    var hottest = 0
    var random = Random(seed=0x9E3779B97F4A7C15)
    for i in range(samples):
        # Randomized positions avoid aliasing periodic keys with a fixed
        # sampling stride. Small inputs are examined once in natural order.
        var row = i
        if frame.height() > 4096:
            var draw = random.step()
            var value = (UInt64(draw[0]) << 32) | UInt64(draw[1])
            row = Int(value % UInt64(frame.height()))
        var item = source.get(row)
        if item.is_null():
            nulls += 1
        else:
            var value = sample_key_word(item, source.dtype())
            if value in counts:
                counts[value] += 1
            else:
                counts[value] = 1
            hottest = max(hottest, counts[value])
    var groups = len(counts) + Int(nulls > 0)
    var bucket = next_power_of_two(groups)
    hottest = max(hottest, nulls)
    return (
        ":sample:v1:philox:groups"
        + String(bucket)
        + ":hot"
        + String((hottest * 8 + samples - 1) // samples)
        + ":null"
        + String((nulls * 8 + samples - 1) // samples)
    )


@fieldwise_init
struct GroupSample(Copyable, Movable):
    var distinct: Int
    var hottest: Int
    var nulls: Int
    var samples: Int
    var population: Int

    def global_state(self) -> Bool:
        return self.distinct > 256

    def capacity(self) -> Int:
        if not self.global_state():
            return 512
        var wanted = self.distinct * 2
        if self.samples < self.population:
            # A mostly-distinct sample cannot bound the full cardinality.
            wanted = (
                131072 if self.distinct * 4
                >= self.samples * 3 else self.distinct * 4
            )
        return next_power_of_two(min(max(wanted, 512), 131072))

    def key(self) -> String:
        if not self.samples:
            return ":sample:v2:philox:empty"
        var bucket = next_power_of_two(self.distinct)
        return (
            ":sample:v2:philox:groups"
            + String(bucket)
            + ":hot"
            + String((self.hottest * 8 + self.samples - 1) // self.samples)
            + ":null"
            + String((self.nulls * 8 + self.samples - 1) // self.samples)
            + ":state"
            + ("global" if self.global_state() else "workgroup")
            + ":capacity"
            + String(self.capacity())
        )


def _extend_sample[
    D: DType, bounded: Bool = False, translated: Bool = False
](
    source: Series,
    positions: List[Int],
    mut codes: List[Int],
    mut nulls: List[Bool],
    labels: Int = 0,
    mapping: DictionaryCodeMap = DictionaryCodeMap(),
) raises -> Int:
    # A pair of the previous tuple's code and the next signed integer identifies
    # a new tuple exactly. Complementing the nonnegative prefix marks a null at
    # this position, leaving every Int64 value available as a real key.
    var seen = Dict[Tuple[Int, Int64], Int]()
    var at = 0
    while at < len(positions):
        # Borrow only the next sampled array. A column may have more physical
        # chunks than there are samples, so building views for all is unbounded.
        var position = positions[at]
        var window = source._chunk_at(position) if source.is_chunked() else (
            source.copy(),
            position,
        )
        var base = position - window[1]
        ref column = window[0]._data[Column[Scalar[D]]]
        var end = base + len(column)
        var constant = column.is_constant()
        while at < len(positions) and positions[at] < end:
            var row = positions[at] - base
            var present = (
                column.constant_valid() if constant else column.is_valid(row)
            )
            var prefix = codes[at]
            var value = Int64(0)
            if present:
                value = Int64(
                    column.constant_value() if constant else column._get(row)
                )
                comptime if translated:
                    var descriptor = mapping.descriptors[
                        mapping.span(positions[at])
                    ]
                    var start = Int(UInt32(descriptor))
                    if start and value >= 0 and value < Int64(descriptor >> 32):
                        value = Int64(mapping.values[start - 1 + Int(value)])
            else:
                nulls[at] = True
            comptime if bounded:
                if present and (value < 0 or value >= Int64(labels)):
                    return -1
                codes[at] = prefix * (labels + 1) + (
                    Int(value) if present else labels
                )
            else:
                var key = (prefix if present else ~prefix, value)
                var code = seen.get(key, -1)
                if code < 0:
                    code = len(seen)
                    seen[key] = code
                codes[at] = code
            at += 1
    return len(seen)


def _extend_native_sample(
    source: Series,
    positions: List[Int],
    mut codes: List[Int],
    mut nulls: List[Bool],
) raises -> Int:
    var seen = Dict[Tuple[Int, Int64], Int]()
    for i in range(len(positions)):
        var item = source.get(positions[i])
        var prefix = codes[i]
        var word = Int64(0)
        if item.is_null():
            nulls[i] = True
            prefix = ~prefix
        else:
            word = sample_key_word(item, source.dtype())
        var key = (prefix, word)
        var code = seen.get(key, -1)
        if code < 0:
            code = len(seen)
            seen[key] = code
        codes[i] = code
    return len(seen)


def sample_group_tuples(
    frame: DataFrame,
    keys: List[String],
    dictionary_sizes: List[Int] = List[Int](),
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
) raises -> GroupSample:
    var population = frame.height()
    var samples = min(4096, population)
    var columns = List[Series](capacity=len(keys))
    var chunked = False
    for key in keys:
        var column = frame.column(key)
        chunked = chunked or column.is_chunked()
        columns.append(column^)
    var positions = List[Int](capacity=samples)
    var random = Random(seed=0x9E3779B97F4A7C15)
    for i in range(samples):
        var row = i
        if samples < population:
            var draw = random.step()
            var value = (UInt64(draw[0]) << 32) | UInt64(draw[1])
            row = Int(value % UInt64(population))
        positions.append(row)
    # Counts are independent of visit order. Sorting the bounded sample lets
    # each key walk its own physical chunks once, even at different boundaries.
    if chunked and samples < population:
        sort(positions)
    var codes = List[Int](length=samples, fill=0)
    var has_null = List[Bool](length=samples, fill=False)
    # Bounded dictionary codes can index a histogram directly. Limit its
    # size to the sample itself, and reserve a different ordinal for null.
    var domain = Int(
        not mappings
        and len(dictionary_sizes) > 0
        and len(dictionary_sizes) == len(keys)
    )
    for i in range(len(dictionary_sizes)):
        var labels = dictionary_sizes[i]
        if (
            not domain
            or labels < 0
            or labels >= samples
            or columns[i].dtype() != DataType.INT32
            or domain > samples // (labels + 1)
        ):
            domain = 0
            break
        domain *= labels + 1
    if domain:
        for i in range(len(columns)):
            if (
                _extend_sample[DType.int32, True](
                    columns[i], positions, codes, has_null, dictionary_sizes[i]
                )
                < 0
            ):
                # Out-of-domain inputs keep the general sampler's identity.
                domain = 0
                codes = List[Int](length=samples, fill=0)
                has_null = List[Bool](length=samples, fill=False)
                break
    var distinct = Int(samples > 0)
    if not domain:
        for index in range(len(columns)):
            ref column = columns[index]
            if mappings and mappings[index][].ends:
                distinct = _extend_sample[DType.int32, False, True](
                    column,
                    positions,
                    codes,
                    has_null,
                    mapping=mappings[index][],
                )
            elif column.dtype() == DataType.INT32:
                distinct = _extend_sample[DType.int32](
                    column, positions, codes, has_null
                )
            elif column.dtype() == DataType.INT64:
                distinct = _extend_sample[DType.int64](
                    column, positions, codes, has_null
                )
            else:
                distinct = _extend_native_sample(
                    column, positions, codes, has_null
                )
    var counts = List[Int](length=domain if domain else distinct, fill=0)
    var hottest = 0
    var nulls = 0
    for i in range(samples):
        counts[codes[i]] += 1
        hottest = max(hottest, counts[codes[i]])
        nulls += Int(has_null[i])
    if domain:
        distinct = 0
        for count in counts:
            distinct += Int(count != 0)
    return GroupSample(distinct, hottest, nulls, samples, population)


def sample_group_stride_reuse(
    frame: DataFrame, keys: List[String], stride: Int
) raises -> Bool:
    """Bounded dispatch hint only; the cached kernel still compares every key."""
    if stride <= 0 or frame.height() < stride * 4:
        return False
    var columns = List[Series]()
    for name in keys:
        columns.append(frame.column(name))
    var repeated = 0
    var random = Random(seed=0xBADC0FFEE)
    for _ in range(128):
        var draw = random.step()
        var value = (UInt64(draw[0]) << 32) | UInt64(draw[1])
        var row = Int(value % UInt64(frame.height() - stride))
        var same = True
        for column in columns:
            var a = column.get(row)
            var b = column.get(row + stride)
            if a.is_null() or b.is_null():
                same = same and a.is_null() == b.is_null()
            else:
                same = same and sample_key_word(
                    a, column.dtype()
                ) == sample_key_word(b, column.dtype())
        repeated += Int(same)
    return repeated >= 96
