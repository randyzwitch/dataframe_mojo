"""Group direct numeric column reductions into state shared by native spans."""
from max.gpu import global_idx
from std.atomic import Atomic
from std.memory import Pointer
from ...group_layout import GroupLayout
from .filter_sum import _valid
from .fragment_descriptor import span_word
from .group_hash import NO_GROUP
from .group_state import (
    GROUP_STATE_WORDS,
    add_float_sum,
    add_integer_sum,
    add_ordered_extrema,
)
from .multi_reduce import Bytes, read_integer
from .word_group import claim_word_group

# Low descriptor bits select the native element type and requested updates.
# The high 32 bits hold this individual view's validity offset.
comptime FIELD_NULLABLE = UInt64(4)
comptime FIELD_SUM = UInt64(8)
comptime FIELD_EXTREMA = UInt64(16)


@always_inline
def _update(
    values: Bytes,
    bits: Bytes,
    descriptor: UInt64,
    row: Int,
    state: Pointer[UInt32, MutUntrackedOrigin],
):
    if descriptor & FIELD_NULLABLE and not _valid(
        bits, UInt32(descriptor >> 32), row
    ):
        return
    _ = Atomic[UInt32].fetch_add(state, UInt32(1))
    var tag = UInt32(descriptor & 3)
    if descriptor & FIELD_SUM:
        if tag == 2:
            add_float_sum(
                state, values.unsafe_bitcast[UInt32]()[unsafe_offset=row]
            )
        else:
            add_integer_sum(state, read_integer(values, tag, row))
    if descriptor & FIELD_EXTREMA:
        add_ordered_extrema(
            state, values.unsafe_bitcast[UInt32]()[unsafe_offset=row], tag == 2
        )


def chunked_numeric_partials(
    keys: Bytes,
    key_bits: Bytes,
    v0: Bytes,
    v1: Bytes,
    v2: Bytes,
    v3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    key_descriptor: UInt64,
    d0: UInt64,
    d1: UInt64,
    d2: UInt64,
    d3: UInt64,
    base: UInt32,
    length: UInt32,
    capacity: UInt32,
    fields: UInt32,
    scratch: Pointer[UInt32, MutUntrackedOrigin],
):
    _numeric_row(
        global_idx.x,
        keys,
        key_bits,
        v0,
        v1,
        v2,
        v3,
        b0,
        b1,
        b2,
        b3,
        key_descriptor,
        d0,
        d1,
        d2,
        d3,
        base,
        length,
        capacity,
        fields,
        scratch,
    )


@always_inline
def _numeric_row(
    row: Int,
    keys: Bytes,
    key_bits: Bytes,
    v0: Bytes,
    v1: Bytes,
    v2: Bytes,
    v3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    key_descriptor: UInt64,
    d0: UInt64,
    d1: UInt64,
    d2: UInt64,
    d3: UInt64,
    base: UInt32,
    length: UInt32,
    capacity: UInt32,
    fields: UInt32,
    scratch: Pointer[UInt32, MutUntrackedOrigin],
):
    if row >= Int(length):
        return
    if row == 0:
        _ = Atomic[UInt32].fetch_add(scratch.unsafe_offset(2), UInt32(1))
    var layout = GroupLayout(Int(capacity), Int(fields), 1, True)
    var present = not (key_descriptor & FIELD_NULLABLE) or _valid(
        key_bits, UInt32(key_descriptor >> 32), row
    )
    var key = keys.unsafe_bitcast[UInt32]()[
        unsafe_offset=row
    ] if present else UInt32(0)
    var slot = claim_word_group(
        key,
        present,
        scratch.unsafe_offset(layout.table_offset()),
        capacity,
        scratch,
    )
    if slot == NO_GROUP:
        return
    var first = scratch.unsafe_offset(layout.first_offset() + Int(slot))
    var ticket = base + UInt32(row)
    if ticket < Atomic[UInt32].load(first):
        _ = Atomic[UInt32].min(first, ticket)
    _ = Atomic[UInt32].fetch_add(
        scratch.unsafe_offset(layout.rows_offset() + Int(slot)), UInt32(1)
    )
    var state = scratch.unsafe_offset(
        layout.states_offset() + Int(slot) * Int(fields) * GROUP_STATE_WORDS
    )
    _update(v0, b0, d0, row, state)
    if fields > 1:
        _update(v1, b1, d1, row, state.unsafe_offset(GROUP_STATE_WORDS))
    if fields > 2:
        _update(v2, b2, d2, row, state.unsafe_offset(2 * GROUP_STATE_WORDS))
    if fields > 3:
        _update(v3, b3, d3, row, state.unsafe_offset(3 * GROUP_STATE_WORDS))


@always_inline
def _descriptor[
    second: Bool, field: Int
](offsets: UInt64, flags: UInt64) -> UInt64:
    comptime shift = (5 * Int(second) + field) * 5
    return (UInt64(span_word[second](offsets)) << 32) | (
        (flags >> UInt64(shift)) & 31
    )


def chunked_numeric_pair(
    left_keys: Bytes,
    left_key_bits: Bytes,
    left_v0: Bytes,
    left_v1: Bytes,
    left_v2: Bytes,
    left_v3: Bytes,
    left_b0: Bytes,
    left_b1: Bytes,
    left_b2: Bytes,
    left_b3: Bytes,
    right_keys: Bytes,
    right_key_bits: Bytes,
    right_v0: Bytes,
    right_v1: Bytes,
    right_v2: Bytes,
    right_v3: Bytes,
    right_b0: Bytes,
    right_b1: Bytes,
    right_b2: Bytes,
    right_b3: Bytes,
    key_offsets: UInt64,
    o0: UInt64,
    o1: UInt64,
    o2: UInt64,
    o3: UInt64,
    flags: UInt64,
    base: UInt32,
    lengths: UInt64,
    layout: UInt64,
    scratch: Pointer[UInt32, MutUntrackedOrigin],
):
    # Twenty directly bound input buffers and ten scalar/state arguments fit
    # Metal's 31 buffer slots without staging a descriptor or input allocation.
    var row = global_idx.x
    var split = span_word[False](lengths)
    var capacity = span_word[False](layout)
    var fields = span_word[True](layout)
    if row < Int(split):
        _numeric_row(
            row,
            left_keys,
            left_key_bits,
            left_v0,
            left_v1,
            left_v2,
            left_v3,
            left_b0,
            left_b1,
            left_b2,
            left_b3,
            _descriptor[False, 0](key_offsets, flags),
            _descriptor[False, 1](o0, flags),
            _descriptor[False, 2](o1, flags),
            _descriptor[False, 3](o2, flags),
            _descriptor[False, 4](o3, flags),
            base,
            split,
            capacity,
            fields,
            scratch,
        )
    else:
        _numeric_row(
            row - Int(split),
            right_keys,
            right_key_bits,
            right_v0,
            right_v1,
            right_v2,
            right_v3,
            right_b0,
            right_b1,
            right_b2,
            right_b3,
            _descriptor[True, 0](key_offsets, flags),
            _descriptor[True, 1](o0, flags),
            _descriptor[True, 2](o1, flags),
            _descriptor[True, 3](o2, flags),
            _descriptor[True, 4](o3, flags),
            base + split,
            span_word[True](lengths),
            capacity,
            fields,
            scratch,
        )
