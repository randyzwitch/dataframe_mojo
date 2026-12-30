"""Grouped selected kernels. Row tickets refer to producer order."""

from std.atomic import Atomic
from std.memory import Pointer, bitcast
from max.gpu import global_idx, block_idx, thread_idx
from .filter_sum import _valid
from .group_hash import _key_hash, NO_GROUP
from .group_state import (
    initial_group_word,
    atomic_or,
    add_integer_sum,
    add_float_sum,
    add_ordered_extrema,
)
from .multi_reduce import Bytes
from ...group_layout import GENERAL_GROUP_LIMIT, GROUP_CAPACITY_FAULT

comptime INTS = 4
comptime RECORD_WORDS = 6
comptime REPLAY_FAULT = UInt32(1)
# Extrema use the regular count, sum, extrema and special-value slots.
# For Int64 the high words live in slots 4 and 5, the low words in 8 and 9.
# The final word of any extended record counts nulls.
comptime MIN_LOW = 8
comptime MAX_LOW = 9
comptime EXTREMA_WORDS = 11


@always_inline
def _selected(
    maps: Pointer[UInt32, UntrackedOrigin[mut=False]],
    desc: UInt64,
    row: Int,
) -> Int:
    var base = Int(UInt32(desc))
    var mapping = UInt32(desc >> 32)
    if mapping == UInt32.max:
        return base + row
    if mapping == UInt32.max - 1:
        return base
    return base + Int(maps[unsafe_offset=Int(mapping) + row])


@always_inline
def _present(bits: Bytes, bitword: UInt64, row: Int) -> Bool:
    return not Bool(bitword >> 32) or _valid(bits, UInt32(bitword), row)


@always_inline
def _read(values: Bytes, tag: Int, row: Int) -> Int64:
    return values.unsafe_bitcast[Int64]()[
        unsafe_offset=row
    ] if tag == 1 else Int64(values.unsafe_bitcast[Int32]()[unsafe_offset=row])


@always_inline
def _key(
    k0: Bytes,
    b0: Bytes,
    k1: Bytes,
    b1: Bytes,
    meta: Pointer[UInt64, UntrackedOrigin[mut=False]],
    maps: Pointer[UInt32, UntrackedOrigin[mut=False]],
    row: Int,
) -> Tuple[UInt32, Int64, Int64]:
    var a = _selected(maps, meta[unsafe_offset=0], row)
    var valid = UInt32(_present(b0, meta[unsafe_offset=1], a))
    var x = _read(k0, Int(meta[unsafe_offset=2]), a) if valid else Int64(0)
    var y = Int64(0)
    if meta[unsafe_offset=3] != UInt64.max:
        var b = _selected(maps, meta[unsafe_offset=3], row)
        if _present(b1, meta[unsafe_offset=4], b):
            valid |= 2
            y = _read(k1, Int(meta[unsafe_offset=5]), b)
    return (valid, x, y)


@always_inline
def _claim(
    records: Pointer[UInt32, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
    capacity: UInt32,
    resolve: Bool,
    base: UInt32,
    row: Int,
    k0: Bytes,
    b0: Bytes,
    k1: Bytes,
    b1: Bytes,
    meta: Pointer[UInt64, UntrackedOrigin[mut=False]],
    maps: Pointer[UInt32, UntrackedOrigin[mut=False]],
) -> UInt32:
    var key = _key(k0, b0, k1, b1, meta, maps, row)
    var slot = (
        (_key_hash(key[1]) ^ (key[0] * UInt32(0x9E3779B9))) * UInt32(0x85EBCA6B)
        ^ _key_hash(key[2])
    ) & (capacity - 1)
    var x = bitcast[DType.uint64](key[1])
    var y = bitcast[DType.uint64](key[2])
    for _ in range(Int(capacity)):
        if Atomic[UInt32].load(control.unsafe_offset(1)):
            return NO_GROUP
        var entry = records.unsafe_offset(Int(slot) * RECORD_WORDS)
        var owner = Atomic[UInt32].load(entry)
        if resolve and owner == 0:
            atomic_or(control.unsafe_offset(1), REPLAY_FAULT)
            return NO_GROUP
        while owner == 0:
            if Atomic[UInt32].compare_exchange[weak=True](
                entry, owner, base + UInt32(row) + 1
            ):
                if Atomic[UInt32].fetch_add(control, UInt32(1)) >= UInt32(
                    GENERAL_GROUP_LIMIT
                ):
                    atomic_or(control.unsafe_offset(1), GROUP_CAPACITY_FAULT)
                    return NO_GROUP
                entry[unsafe_offset=1] = key[0]
                entry[unsafe_offset=2] = UInt32(x)
                entry[unsafe_offset=3] = UInt32(x >> 32)
                entry[unsafe_offset=4] = UInt32(y)
                entry[unsafe_offset=5] = UInt32(y >> 32)
                return slot
        # On replay the table is complete and the owner can be in a
        # later page. Only the producing pass can dereference local rows.
        if not resolve and owner - 1 >= base:
            # A same-dispatch publisher may still be filling its record.
            # Compare the immutable input maps, including duplicate tickets.
            var other = _key(k0, b0, k1, b1, meta, maps, Int(owner - 1 - base))
            if other[0] == key[0] and other[1] == key[1] and other[2] == key[2]:
                return slot
        elif (
            entry[unsafe_offset=1] == key[0]
            and entry[unsafe_offset=2] == UInt32(x)
            and entry[unsafe_offset=3] == UInt32(x >> 32)
            and entry[unsafe_offset=4] == UInt32(y)
            and entry[unsafe_offset=5] == UInt32(y >> 32)
        ):
            return slot
        slot = (slot + 1) & (capacity - 1)
    atomic_or(
        control.unsafe_offset(1),
        REPLAY_FAULT if resolve else GROUP_CAPACITY_FAULT,
    )
    return NO_GROUP


def initialize_selected_state(
    states: Pointer[UInt32, MutUntrackedOrigin], words: UInt32, stride: UInt32
):
    var i = global_idx.x
    if i < Int(words):
        var offset = i % Int(stride)
        var initial = initial_group_word(offset)
        if stride == EXTREMA_WORDS and (offset == MIN_LOW or offset == MAX_LOW):
            initial = UInt32.max
        states[unsafe_offset=i] = initial


@always_inline
def _wide_extrema(
    state: Pointer[UInt32, MutUntrackedOrigin], raw: UInt64, resolve: Bool
):
    # Metal provides 32-bit atomics. First reduce signed high words.
    # Then reduce unsigned low words among only the winners, even if
    # the high word was first encountered on a different page.
    var high = UInt32(raw >> 32) ^ 0x80000000
    if resolve:
        if high == state[unsafe_offset=4]:
            _ = Atomic[UInt32].min(state.unsafe_offset(MIN_LOW), UInt32(raw))
        if ~high == state[unsafe_offset=5]:
            _ = Atomic[UInt32].min(state.unsafe_offset(MAX_LOW), ~UInt32(raw))
    else:
        _ = Atomic[UInt32].min(state.unsafe_offset(4), high)
        _ = Atomic[UInt32].min(state.unsafe_offset(5), ~high)


def selected_group_reduce[
    D: DType, sum_values: Bool
](
    k0: Bytes,
    b0: Bytes,
    k1: Bytes,
    b1: Bytes,
    value: Bytes,
    bits: Bytes,
    meta: Pointer[UInt64, UntrackedOrigin[mut=False]],
    maps: Pointer[UInt32, UntrackedOrigin[mut=False]],
    records: Pointer[UInt32, MutUntrackedOrigin],
    first: Pointer[UInt32, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
    states: Pointer[UInt32, MutUntrackedOrigin],
    capacity: UInt32,
    base: UInt32,
    rows: UInt32,
    stride: UInt32,
    extrema: UInt32,
    replay: UInt32,
):
    var row = global_idx.x
    if row < Int(rows):
        var slot = _claim(
            records,
            control,
            capacity,
            Bool(replay),
            base,
            row,
            k0,
            b0,
            k1,
            b1,
            meta,
            maps,
        )
        if slot != NO_GROUP:
            var state = states.unsafe_offset(Int(slot) * Int(stride))
            var r = _selected(maps, meta[unsafe_offset=6], row)
            var valid = _present(bits, meta[unsafe_offset=7], r)
            if not replay:
                _ = Atomic[UInt32].min(
                    first.unsafe_offset(Int(slot)), base + UInt32(row)
                )
                if valid:
                    _ = Atomic[UInt32].fetch_add(state, UInt32(1))
                    comptime if sum_values:
                        comptime if D == DType.float32:
                            add_float_sum(
                                state,
                                value.unsafe_bitcast[UInt32]()[unsafe_offset=r],
                            )
                        else:
                            add_integer_sum(
                                state,
                                Int64(
                                    value.unsafe_bitcast[Scalar[D]]()[
                                        unsafe_offset=r
                                    ]
                                ),
                            )
                elif stride > INTS:
                    _ = Atomic[UInt32].fetch_add(
                        state.unsafe_offset(Int(stride) - 1), UInt32(1)
                    )
            if valid and extrema:
                comptime if D == DType.int64:
                    _wide_extrema(
                        state,
                        value.unsafe_bitcast[UInt64]()[unsafe_offset=r],
                        Bool(replay),
                    )
                else:
                    add_ordered_extrema(
                        state,
                        value.unsafe_bitcast[UInt32]()[unsafe_offset=r],
                        D == DType.float32,
                    )
    # The host verifies one completion per dispatch and reads only after drain.
    if block_idx.x == 0 and thread_idx.x == 0:
        _ = Atomic[UInt32].fetch_add(control.unsafe_offset(2), UInt32(1))
