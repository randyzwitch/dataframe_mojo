"""Collision-checked native tuple hashing with immutable original-row tickets."""
from std.atomic import Atomic
from std.memory import Pointer, bitcast
from ...group_key_format import EXTENDED_KEY, float_key_word
from .multi_reduce import Bytes, read_integer
from .filter_sum import _valid
from .group_hash import _key_hash, NO_GROUP
from .group_state import atomic_or
from ...group_layout import (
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
def _key_valid(bits: Bytes, descriptor: UInt64, row: Int) -> Bool:
    return (
        _valid(bits, UInt32(descriptor >> 2), row) if descriptor & 2 else True
    )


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
            if tag == 5:
                return Int64(values[unsafe_offset=row])
            if tag == 6:
                return Int64(values.unsafe_bitcast[UInt16]()[unsafe_offset=row])
            if tag == 7:
                return Int64(values.unsafe_bitcast[UInt32]()[unsafe_offset=row])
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
            var valid = _key_valid(bits, descriptor, row)
            var part = UInt32(0xD1B5_4A35)
            if valid:
                var values = _key_buffer(key, k0, k1, k2, k3)
                part = _key_hash(
                    _tuple_value[translated](values, descriptor, row, metadata)
                ) ^ UInt32(0xA24B_AED5)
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
            var lv = _key_valid(bits, descriptor, left)
            var rv = _key_valid(bits, descriptor, right)
            if lv != rv:
                return False
            if lv:
                var values = _key_buffer(key, k0, k1, k2, k3)
                if _tuple_value[translated](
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
) -> UInt32:
    var capacity = UInt32(metadata[unsafe_offset=3])
    var limit = UInt32(metadata[unsafe_offset=4])
    var slot = tuple_hash[translated](
        metadata, row, k0, k1, k2, k3, b0, b1, b2, b3
    ) & (capacity - 1)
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
