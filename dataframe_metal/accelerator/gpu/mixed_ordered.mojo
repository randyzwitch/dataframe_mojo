"""Update numeric fields for a row already selected and assigned its ordered tuple slot."""
from max.gpu import global_idx
from std.atomic import Atomic
from std.memory import Pointer
from .compound_predicate import _pointer
from .filter_sum import _valid
from .group_state import (
    GROUP_STATE_WORDS,
    initial_group_word,
    add_float_sum,
    add_integer_sum,
)
from .multi_reduce import Bytes, read_integer


@always_inline
def mixed_initial_word(row: Int, stride: Int, float_words: Int) -> UInt32:
    var offset = row % stride
    return initial_group_word(
        offset % GROUP_STATE_WORDS
    ) if offset < float_words else UInt32(0)


def initialize_mixed_numeric(
    state: Pointer[UInt32, MutUntrackedOrigin],
    size: UInt32,
    stride: UInt32,
    float_words: UInt32,
):
    var row = global_idx.x
    if row < Int(size):
        state[unsafe_offset=row] = mixed_initial_word(
            row, Int(stride), Int(float_words)
        )


@always_inline
def update_mixed_numeric(
    words: Pointer[UInt64, UntrackedOrigin[mut=False]],
    scratch: Pointer[UInt32, MutUntrackedOrigin],
    row: Int,
    slot: UInt32,
    v0: Bytes,
    v1: Bytes,
    v2: Bytes,
    v3: Bytes,
    v4: Bytes,
    v5: Bytes,
    v6: Bytes,
    v7: Bytes,
    v8: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    b4: Bytes,
    b5: Bytes,
    b6: Bytes,
    b7: Bytes,
    b8: Bytes,
):
    var at = Int(words[unsafe_offset=9])
    var fields = Int(words[unsafe_offset=at])
    var target = Int(words[unsafe_offset=10]) + Int(slot) * Int(
        words[unsafe_offset=at + 2]
    )
    for i in range(fields):
        var position = words[unsafe_offset=at + 4 + i * 2]
        var input = Int(UInt32(position))
        var descriptor = words[unsafe_offset=at + 5 + i * 2]
        if descriptor & 4:
            var bits = _pointer(input, b0, b1, b2, b3, b4, b5, b6, b7, b8)
            if not _valid(bits, UInt32(descriptor >> 32), row):
                continue
        var state = scratch.unsafe_offset(target + Int(position >> 32))
        _ = Atomic[UInt32].fetch_add(state, UInt32(1))
        if descriptor & 8:
            var data = _pointer(input, v0, v1, v2, v3, v4, v5, v6, v7, v8)
            var tag = UInt32(descriptor & 3)
            if tag == 2:
                add_float_sum(
                    state, data.unsafe_bitcast[UInt32]()[unsafe_offset=row]
                )
            else:
                var value = read_integer(data, tag, row)
                add_integer_sum(state, value)
