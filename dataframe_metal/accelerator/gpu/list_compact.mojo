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


def list_valid_counts(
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
        local += _keep(bits, bit_offset, nullable, i)
    var count = block.sum[block_size=COMPACT_WIDTH, broadcast=False](local)
    if thread_idx.x == 0:
        counts[unsafe_offset=row] = count


def list_scatter_valid(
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
            keep = _keep(bits, bit_offset, nullable, i)
        # All lanes participate in both collectives, even on a partial tile.
        var rank = block.prefix_sum[block_size=COMPACT_WIDTH, exclusive=True](
            keep
        )
        var kept = block.sum[block_size=COMPACT_WIDTH, broadcast=True](keep)
        if keep != 0 and cursor + Int(rank) < stop:
            output[unsafe_offset=cursor + Int(rank)] = values[
                unsafe_offset=Int(value_offset) + i
            ]
        cursor += Int(kept)
