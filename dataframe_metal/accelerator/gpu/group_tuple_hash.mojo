"""Collision-checked native tuple hashing with immutable original-row tickets."""
from std.atomic import Atomic
from std.memory import Pointer, bitcast
from ...group_key_format import (
    EXTENDED_KEY,
    ALIAS_OFFSET_SHIFT,
    ALIAS_OFFSET_LIMIT,
    TEXT_KEY,
    INT8_TAG,
    INT16_TAG,
    float_key_word,
)
from .multi_reduce import Bytes, read_integer
from .filter_sum import _valid
from .resident_text import BYTE_POSITION, MISSING_BYTE_RANGE
from .group_hash import _key_hash, NO_GROUP
from .group_state import atomic_or
from ...group_layout import (
    GROUP_PARTITION_SKIP,
    in_group_partition,
    GENERAL_GROUP_LIMIT,
    GENERAL_TABLE_LIMIT,
    GROUP_CAPACITY_FAULT,
)

comptime MAX_GENERAL_GROUPS = GENERAL_GROUP_LIMIT
comptime MAX_GENERAL_CAPACITY = GENERAL_TABLE_LIMIT


@always_inline
def _key_buffer(
    index: Int, k0: Bytes, k1: Bytes, k2: Bytes, k3: Bytes
) -> Bytes:
    if index == 0:
        return k0
    if index == 1:
        return k1
    if index == 2:
        return k2
    return k3


@always_inline
def _key_valid[
    translated: Bool = False
](bits: Bytes, descriptor: UInt64, row: Int) -> Bool:
    comptime if not translated:
        if descriptor == TEXT_KEY:
            return not Bool(
                bits.unsafe_bitcast[UInt32]()[unsafe_offset=row]
                & MISSING_BYTE_RANGE
            )
    return (
        _valid(bits, UInt32(descriptor >> 2), row) if descriptor & 2 else True
    )


@always_inline
def _text_hash(values: Bytes, offsets: Bytes, row: Int) -> UInt32:
    var entries = offsets.unsafe_bitcast[UInt32]()
    var start = Int(entries[unsafe_offset=row])
    var end = Int(entries[unsafe_offset=row + 1] & BYTE_POSITION)
    var value = UInt32(2166136261)
    for at in range(start, end):
        value = (value ^ UInt32(values[unsafe_offset=at])) * UInt32(16777619)
    return value


@always_inline
def _text_equal(values: Bytes, offsets: Bytes, left: Int, right: Int) -> Bool:
    var entries = offsets.unsafe_bitcast[UInt32]()
    var a = Int(entries[unsafe_offset=left])
    var b = Int(entries[unsafe_offset=right])
    var width = Int(entries[unsafe_offset=left + 1] & BYTE_POSITION) - a
    if width != Int(entries[unsafe_offset=right + 1] & BYTE_POSITION) - b:
        return False
    for j in range(width):
        if values[unsafe_offset=a + j] != values[unsafe_offset=b + j]:
            return False
    return True


@always_inline
def _tuple_value[
    translated: Bool
](
    values: Bytes,
    descriptor: UInt64,
    row: Int,
    metadata: Pointer[UInt64, UntrackedOrigin[mut=False]],
) -> Int64:
    # Dictionary keys are always Int32 codes; their upper 30 bits form
    # an unrestricted table pointer, even when the highest bit is set.
    comptime if not translated:
        if descriptor & EXTENDED_KEY:
            var tag = UInt32((descriptor >> 34) & 15)
            if tag == 2:
                var bits = values.unsafe_bitcast[UInt32]()[unsafe_offset=row]
                return Int64(float_key_word[32](UInt64(bits)))
            if tag == 3:
                return Int64(
                    _valid(values, UInt32((descriptor >> 38) & 7), row)
                )
            if tag == 4:
                var bits = values.unsafe_bitcast[UInt64]()[unsafe_offset=row]
                return bitcast[DType.int64](float_key_word[64](bits))
            if tag == INT8_TAG:
                return Int64(values.unsafe_bitcast[Int8]()[unsafe_offset=row])
            if tag == INT16_TAG:
                return Int64(values.unsafe_bitcast[Int16]()[unsafe_offset=row])
            if tag == 5:
                return Int64(values[unsafe_offset=row])
            if tag == 6:
                return Int64(values.unsafe_bitcast[UInt16]()[unsafe_offset=row])
            if tag == 7:
                var code = values.unsafe_bitcast[UInt32]()[unsafe_offset=row]
                var table = Int(
                    (descriptor >> ALIAS_OFFSET_SHIFT)
                    & UInt64(ALIAS_OFFSET_LIMIT - 1)
                )
                if table and UInt64(code) < metadata[unsafe_offset=table]:
                    var pair = metadata[
                        unsafe_offset=table + 1 + Int(code) // 2
                    ]
                    return Int64(UInt32(pair >> UInt64(32 * (code & 1))))
                # An invalid code cannot alias a valid group. The gather
                # checks it before indexing or exposing a dictionary.
                return Int64(code)
            if tag == 8:
                return values.unsafe_bitcast[Int64]()[unsafe_offset=row]
            var bits = values.unsafe_bitcast[UInt16]()[unsafe_offset=row]
            return Int64(float_key_word[16](UInt64(bits)))
    var value = read_integer(values, UInt32(descriptor & 1), row)
    comptime if translated:
        var table = Int(descriptor >> 34)
        if table:
            var lo = 0
            var hi = Int(metadata[unsafe_offset=table])
            while lo < hi:
                var mid = lo + (hi - lo) // 2
                if Int(metadata[unsafe_offset=table + 2 + 2 * mid]) <= row:
                    lo = mid + 1
                else:
                    hi = mid
            var local = metadata[unsafe_offset=table + 3 + 2 * lo]
            if value < 0 or value >= Int64(local >> 32):
                return -1
            var start = Int(UInt32(local))
            if start:
                var at = start - 1 + Int(value)
                var words = Int(metadata[unsafe_offset=table + 1])
                return Int64(
                    UInt32(
                        metadata[unsafe_offset=words + at // 2]
                        >> UInt64(32 * (at % 2))
                    )
                )
    return value


@always_inline
def tuple_hash[
    translated: Bool = False
](
    metadata: Pointer[UInt64, UntrackedOrigin[mut=False]],
    row: Int,
    k0: Bytes,
    k1: Bytes,
    k2: Bytes,
    k3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
) -> UInt32:
    var hashed = UInt32(0x9E37_79B9)
    comptime for key in range(4):
        if key < Int(metadata[unsafe_offset=11]):
            var descriptor = metadata[unsafe_offset=12 + key]
            var bits = _key_buffer(key, b0, b1, b2, b3)
            var valid = _key_valid[translated](bits, descriptor, row)
            var part = UInt32(0xD1B5_4A35)
            if valid:
                var values = _key_buffer(key, k0, k1, k2, k3)
                if not translated and descriptor == TEXT_KEY:
                    part = _text_hash(values, bits, row)
                else:
                    part = _key_hash(
                        _tuple_value[translated](
                            values, descriptor, row, metadata
                        )
                    )
                part ^= UInt32(0xA24B_AED5)
            hashed = (hashed ^ part) * UInt32(0x9E37_79B9)
            hashed ^= hashed >> 16
    return hashed


@always_inline
def tuple_equal[
    translated: Bool = False
](
    metadata: Pointer[UInt64, UntrackedOrigin[mut=False]],
    left: Int,
    right: Int,
    k0: Bytes,
    k1: Bytes,
    k2: Bytes,
    k3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
) -> Bool:
    comptime for key in range(4):
        if key < Int(metadata[unsafe_offset=11]):
            var descriptor = metadata[unsafe_offset=12 + key]
            var bits = _key_buffer(key, b0, b1, b2, b3)
            var lv = _key_valid[translated](bits, descriptor, left)
            var rv = _key_valid[translated](bits, descriptor, right)
            if lv != rv:
                return False
            if lv:
                var values = _key_buffer(key, k0, k1, k2, k3)
                if not translated and descriptor == TEXT_KEY:
                    if not _text_equal(values, bits, left, right):
                        return False
                elif _tuple_value[translated](
                    values, descriptor, left, metadata
                ) != _tuple_value[translated](
                    values, descriptor, right, metadata
                ):
                    return False
    return True


@always_inline
def claim_tuple[
    translated: Bool = False
](
    metadata: Pointer[UInt64, UntrackedOrigin[mut=False]],
    row: Int,
    k0: Bytes,
    k1: Bytes,
    k2: Bytes,
    k3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    table: Pointer[UInt32, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
    occupied_slots_offset: Int = 0,
    partition: UInt32 = 0,
) -> UInt32:
    var capacity = UInt32(metadata[unsafe_offset=3])
    var limit = UInt32(metadata[unsafe_offset=4])
    var hashed = tuple_hash[translated](
        metadata, row, k0, k1, k2, k3, b0, b1, b2, b3
    )
    if not in_group_partition(hashed, partition):
        return GROUP_PARTITION_SKIP
    var slot = hashed & (capacity - 1)
    var probes = UInt32(0)
    while probes < capacity:
        if Atomic[UInt32].load(control.unsafe_offset(1)):
            return NO_GROUP
        var address = table.unsafe_offset(Int(slot))
        var owner = Atomic[UInt32].load(address)
        if owner == 0:
            var expected = UInt32(0)
            if Atomic[UInt32].compare_exchange[weak=True](
                address, expected, UInt32(row) + 1
            ):
                var ordinal = Atomic[UInt32].fetch_add(control, UInt32(1))
                if ordinal >= limit:
                    atomic_or(control.unsafe_offset(1), GROUP_CAPACITY_FAULT)
                    return NO_GROUP
                if occupied_slots_offset:
                    # Only the successful claimant publishes this slot. The list
                    # is consumed after the claiming kernel has completed.
                    control[
                        unsafe_offset=occupied_slots_offset + Int(ordinal)
                    ] = slot
                return slot
            # A spurious weak-CAS failure must not skip an empty slot.
            if expected == 0:
                continue
            owner = expected
        if tuple_equal[translated](
            metadata, row, Int(owner) - 1, k0, k1, k2, k3, b0, b1, b2, b3
        ):
            return slot
        slot = (slot + 1) & (capacity - 1)
        probes += 1
    atomic_or(control.unsafe_offset(1), GROUP_CAPACITY_FAULT)
    return NO_GROUP


@always_inline
def claim_window_tuple[
    translated_keys: Bool
](
    meta: Pointer[UInt64, UntrackedOrigin[mut=False]],
    records: Pointer[UInt32, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
    base: UInt32,
    capacity: UInt32,
    row: Int,
    k0: Bytes,
    k1: Bytes,
    k2: Bytes,
    k3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
) -> UInt32:
    var keys = Int(meta[unsafe_offset=11])
    if not keys:
        return 0
    var slot = tuple_hash[translated_keys](
        meta, row, k0, k1, k2, k3, b0, b1, b2, b3
    ) & (capacity - 1)
    for _ in range(Int(capacity)):
        if Atomic[UInt32].load(control.unsafe_offset(1)):
            return NO_GROUP
        var record = records.unsafe_offset(Int(slot) * (2 + 2 * keys))
        var owner = Atomic[UInt32].load(record)
        while owner == 0:
            if Atomic[UInt32].compare_exchange[weak=True](
                record, owner, base + UInt32(row) + 1
            ):
                if Atomic[UInt32].fetch_add(control, UInt32(1)) >= UInt32(
                    meta[unsafe_offset=4]
                ):
                    atomic_or(control.unsafe_offset(1), GROUP_CAPACITY_FAULT)
                    return NO_GROUP
                var valid = UInt32(0)
                for field in range(keys):
                    var desc = meta[unsafe_offset=12 + field]
                    if _key_valid(
                        _key_buffer(field, b0, b1, b2, b3), desc, row
                    ):
                        valid |= UInt32(1) << UInt32(field)
                        var raw = bitcast[DType.uint64](
                            _tuple_value[translated_keys](
                                _key_buffer(field, k0, k1, k2, k3),
                                desc,
                                row,
                                meta,
                            )
                        )
                        record[unsafe_offset=2 + 2 * field] = UInt32(raw)
                        record[unsafe_offset=3 + 2 * field] = UInt32(raw >> 32)
                record[unsafe_offset=1] = valid
                return slot
        # Current-dispatch publishers may still be filling the record.
        # Compare immutable native rows until the next ordered dispatch.
        if owner - 1 >= base:
            if tuple_equal[translated_keys](
                meta, row, Int(owner - 1 - base), k0, k1, k2, k3, b0, b1, b2, b3
            ):
                return slot
        else:
            var equal = True
            for field in range(keys):
                var desc = meta[unsafe_offset=12 + field]
                var valid = _key_valid(
                    _key_buffer(field, b0, b1, b2, b3), desc, row
                )
                if valid != Bool(
                    record[unsafe_offset=1] & (UInt32(1) << UInt32(field))
                ):
                    equal = False
                    break
                if valid:
                    var raw = bitcast[DType.uint64](
                        _tuple_value[translated_keys](
                            _key_buffer(field, k0, k1, k2, k3), desc, row, meta
                        )
                    )
                    if (
                        UInt32(raw) != record[unsafe_offset=2 + 2 * field]
                        or UInt32(raw >> 32)
                        != record[unsafe_offset=3 + 2 * field]
                    ):
                        equal = False
                        break
            if equal:
                return slot
        slot = (slot + 1) & (capacity - 1)
    atomic_or(control.unsafe_offset(1), GROUP_CAPACITY_FAULT)
    return NO_GROUP


@always_inline
def claim_general_tuple[
    translated: Bool = False, windowed: Bool = False
](
    metadata: Pointer[UInt64, UntrackedOrigin[mut=False]],
    row: Int,
    k0: Bytes,
    k1: Bytes,
    k2: Bytes,
    k3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    table: Pointer[UInt32, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
    record_offset: Int,
    window_base: UInt32,
    partition: UInt32 = 0,
) -> UInt32:
    # A segmented scan can encounter a winner from an earlier native
    # window. Its canonical words remain available after that dispatch.
    comptime if windowed:
        comptime assert not translated
        return claim_window_tuple[False](
            metadata,
            control.unsafe_offset(record_offset),
            control,
            window_base,
            UInt32(metadata[unsafe_offset=3]),
            row,
            k0,
            k1,
            k2,
            k3,
            b0,
            b1,
            b2,
            b3,
        )
    else:
        return claim_tuple[translated](
            metadata,
            row,
            k0,
            k1,
            k2,
            k3,
            b0,
            b1,
            b2,
            b3,
            table,
            control,
            partition=partition,
        )
