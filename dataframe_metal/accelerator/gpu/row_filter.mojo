"""Evaluate the regular predicate program on each retained native input window."""
from max.gpu import global_idx
from max.gpu.primitives import warp
from std.memory import Pointer
from .multi_reduce import Bytes
from .compound_predicate import predicate_matches


def filter_row_flags[
    packed: Bool = False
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
    meta: Pointer[UInt64, UntrackedOrigin[mut=False]],
    flags: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    var base = Int(meta[unsafe_offset=1])
    comptime if packed:
        # Align SIMD groups to frame words, even for sliced input windows.
        row -= base % 32
    var keep = False
    if row >= 0 and row < Int(meta[unsafe_offset=0]):
        keep = predicate_matches(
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
    comptime if packed:
        var bits = warp.vote[DType.uint32](keep)
        if global_idx.x % 32 == 0 and row < Int(meta[unsafe_offset=0]):
            var word = (base + row) // 32
            # Window launches are ordered on one queue. Only the first
            # word can contain earlier rows, and its unused bits are zero.
            if row < 0:
                bits |= flags[unsafe_offset=word]
            flags[unsafe_offset=word] = bits
    else:
        if row < Int(meta[unsafe_offset=0]):
            flags[unsafe_offset=base + row] = UInt32(keep)
