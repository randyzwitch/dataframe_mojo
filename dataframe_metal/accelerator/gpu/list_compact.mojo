"""Stable per-parent child compaction without an element-sized row map."""
from max.gpu import block_idx, thread_idx
from max.gpu.primitives import block
from std.memory import Pointer

comptime COMPACT_WIDTH = 128
comptime ReadOffsets = Pointer[Int64, UntrackedOrigin[mut=False]]
comptime Bitmap = Pointer[UInt8, UntrackedOrigin[mut=False]]


@always_inline
def _keep(
    bits: Bitmap, bit_offset: UInt64, nullable: UInt32, index: Int
) -> UInt32:
    if nullable == 0:
        return 1
    var bit = bit_offset + UInt64(index)
    return UInt32((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1)


from .list_elements import element_result


def list_valid_counts(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    mode: UInt32,
    threshold: Int32,
    offsets: ReadOffsets,
    bits: Bitmap,
    bit_offset: UInt64,
    nullable: UInt32,
    counts: Pointer[UInt32, MutUntrackedOrigin],
):
    # A group handles one parent, including long lists spanning many tiles.
    var row = block_idx.x
    var first = offsets[]
    var start = Int(offsets[unsafe_offset=row] - first)
    var end = Int(offsets[unsafe_offset=row + 1] - first)
    var local = UInt32(0)
    for i in range(start + thread_idx.x, end, COMPACT_WIDTH):
        var valid = _keep(bits, bit_offset, nullable, i)
        if mode == 2:
            local += 1
        else:
            local += element_result(
                values, value_offset, i, valid, mode, threshold
            )
    var count = block.sum[block_size=COMPACT_WIDTH, broadcast=False](local)
    if thread_idx.x == 0:
        counts[unsafe_offset=row] = count


def list_scatter_valid(
    mode: UInt32,
    threshold: Int32,
    offsets: ReadOffsets,
    starts: ReadOffsets,
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Bitmap,
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    output: Pointer[Int32, MutUntrackedOrigin],
):
    var row = block_idx.x
    var cursor = Int(starts[unsafe_offset=row])
    var stop = Int(starts[unsafe_offset=row + 1])
    # Also excludes every null parent, even if it owns a physical payload.
    if cursor == stop:
        return
    var first = offsets[]
    var start = Int(offsets[unsafe_offset=row] - first)
    var end = Int(offsets[unsafe_offset=row + 1] - first)
    for base in range(start, end, COMPACT_WIDTH):
        var i = base + thread_idx.x
        var keep = UInt32(0)
        if i < end:
            var valid = _keep(bits, bit_offset, nullable, i)
            keep = element_result(
                values, value_offset, i, valid, mode, threshold
            )
            if mode == 2:
                keep = 1
        # All lanes participate in both collectives, even on a partial tile.
        var rank = block.prefix_sum[block_size=COMPACT_WIDTH, exclusive=True](
            keep
        )
        var kept = block.sum[block_size=COMPACT_WIDTH, broadcast=True](keep)
        if keep != 0 and cursor + Int(rank) < stop:
            var dest = cursor + Int(rank)
            if mode == 2:
                output[unsafe_offset=dest] = Int32(
                    element_result(
                        values,
                        value_offset,
                        i,
                        _keep(bits, bit_offset, nullable, i),
                        mode,
                        threshold,
                    )
                )
            else:
                output[unsafe_offset=dest] = values[
                    unsafe_offset=Int(value_offset) + i
                ]
        cursor += Int(kept)
