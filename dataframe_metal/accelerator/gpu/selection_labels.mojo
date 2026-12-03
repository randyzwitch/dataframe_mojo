"""Resolve group slots and predicates on retained, independently mapped windows."""
from max.gpu import global_idx
from std.atomic import Atomic
from std.memory import Pointer, bitcast
from .multi_reduce import Bytes
from .mixed_ordered import update_mixed_numeric
from .compound_predicate import predicate_matches
from .group_hash import NO_GROUP
from .group_state import atomic_or
from .group_tuple_hash import (
    _key_buffer,
    _key_valid,
    _tuple_value,
    tuple_hash,
    tuple_equal,
)
from ...group_layout import GROUP_CAPACITY_FAULT

comptime Words = Pointer[UInt32, MutUntrackedOrigin]
comptime Metadata = Pointer[UInt64, UntrackedOrigin[mut=False]]


@always_inline
def _segment_slot[
    translated_keys: Bool
](
    meta: Metadata,
    records: Words,
    control: Words,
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
    var base = UInt32(meta[unsafe_offset=1])
    var capacity = UInt32(meta[unsafe_offset=3])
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


def select_slots[
    translated_keys: Bool = False, mixed_numeric: Bool = False
](
    v0: Bytes,
    v1: Bytes,
    v2: Bytes,
    v3: Bytes,
    v4: Bytes,
    v5: Bytes,
    v6: Bytes,
    v7: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    b4: Bytes,
    b5: Bytes,
    b6: Bytes,
    b7: Bytes,
    v8: Bytes,
    b8: Bytes,
    k0: Bytes,
    k1: Bytes,
    k2: Bytes,
    k3: Bytes,
    kb0: Bytes,
    kb1: Bytes,
    kb2: Bytes,
    kb3: Bytes,
    meta: Metadata,
    records: Words,
    labels: Words,
):
    var row = global_idx.x
    if row >= Int(meta[unsafe_offset=0]):
        return
    if row == 0:
        _ = Atomic[UInt32].fetch_add(records.unsafe_offset(2), UInt32(1))
    var slot = NO_GROUP
    if predicate_matches(
        meta.unsafe_offset(16),
        0,
        row,
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        v8,
        b0,
        b1,
        b2,
        b3,
        b4,
        b5,
        b6,
        b7,
        b8,
    ):
        slot = _segment_slot[translated_keys](
            meta,
            records.unsafe_offset(3),
            records,
            row,
            k0,
            k1,
            k2,
            k3,
            kb0,
            kb1,
            kb2,
            kb3,
        )
        comptime if mixed_numeric:
            if slot != NO_GROUP:
                update_mixed_numeric(
                    meta,
                    records,
                    row,
                    slot,
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7,
                    v8,
                    b0,
                    b1,
                    b2,
                    b3,
                    b4,
                    b5,
                    b6,
                    b7,
                    b8,
                )
    labels[unsafe_offset=Int(meta[unsafe_offset=1]) + row] = slot
