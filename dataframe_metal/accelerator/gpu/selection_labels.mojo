"""Resolve group slots and predicates on retained, independently mapped windows."""
from max.gpu import global_idx
from std.atomic import Atomic
from std.memory import Pointer
from .multi_reduce import Bytes
from .mixed_ordered import update_mixed_numeric
from .compound_predicate import predicate_matches
from .group_hash import NO_GROUP
from .group_tuple_hash import claim_window_tuple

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
    return claim_window_tuple[translated_keys](
        meta,
        records,
        control,
        UInt32(meta[unsafe_offset=1]),
        UInt32(meta[unsafe_offset=3]),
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
