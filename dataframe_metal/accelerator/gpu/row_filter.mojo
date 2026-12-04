"""Evaluate the regular predicate program on each retained native input window."""
from max.gpu import global_idx
from std.memory import Pointer
from .multi_reduce import Bytes
from .compound_predicate import predicate_matches


def filter_row_flags(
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
    meta: Pointer[UInt64, UntrackedOrigin[mut=False]],
    flags: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(meta[unsafe_offset=0]):
        return
    var keep = predicate_matches(
        meta.unsafe_offset(2),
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
    )
    flags[unsafe_offset=Int(meta[unsafe_offset=1]) + row] = UInt32(keep)
