"""Stable binary partitions for nullable Int32 sliding order statistics."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block, warp
from std.bit import pop_count
from std.memory import Pointer, bitcast
from .row_selection import ReadWords, WriteWords, TICKET_BLOCK

comptime INDEX_LEVELS = 33
comptime INDEX_MIN = UInt32(5)
comptime INDEX_MAX = UInt32(6)
comptime SIGN = UInt32(0x80000000)


def partition_window_keys[
    scatter: Bool
](
    source: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    level: UInt32,
    keys: ReadWords,
    next_keys: WriteWords,
    counts: WriteWords,
    directory: WriteWords,
):
    # Nulls form the one side of the first partition. Valid observations
    # remain in source order. The next 32 partitions use sign-flipped keys.
    var row = global_idx.x
    var key = UInt32(0)
    var one = UInt32(0)
    if row < Int(rows):
        if level == 0:
            var bit = Int(bit_offset) + row
            if (
                nullable != 0
                and ((bits[unsafe_offset=bit // 8] >> UInt8(bit % 8)) & 1) == 0
            ):
                one = 1
            elif scatter:
                key = (
                    bitcast[DType.uint32](
                        source[unsafe_offset=Int(value_offset) + row]
                    )
                    ^ SIGN
                )
        else:
            key = keys[unsafe_offset=row]
            one = (key >> (32 - level)) & 1
    comptime if not scatter:
        var subtotal = block.sum[block_size=TICKET_BLOCK, broadcast=False](one)
        if thread_idx.x == 0:
            counts[unsafe_offset=block_idx.x] = subtotal
    else:
        var local = block.prefix_sum[block_size=TICKET_BLOCK, exclusive=True](
            one
        )
        var word = warp.vote[DType.uint32](one != 0)
        if row < Int(rows):
            var blocks = (Int(rows) + TICKET_BLOCK - 1) // TICKET_BLOCK
            var total = counts[unsafe_offset=blocks]
            var before = counts[unsafe_offset=block_idx.x] + local
            var words = (Int(rows) + 31) // 32
            var base = Int(level) * (2 * words + 1)
            if row == 0:
                directory[unsafe_offset=base] = total
            if row % 32 == 0:
                var at = base + 1 + 2 * (row // 32)
                directory[unsafe_offset=at] = before
                directory[unsafe_offset=at + 1] = word
            if level < 32:
                var destination = row - Int(before)
                if one:
                    destination = Int(rows) - Int(total) + Int(before)
                next_keys[unsafe_offset=destination] = key


@always_inline
def _ones(directory: ReadWords, base: Int, end: Int, rows: Int) -> Int:
    # Rank of the exclusive endpoint. Avoid a word past an aligned tail.
    if end == rows:
        return Int(directory[unsafe_offset=base])
    var at = base + 1 + 2 * (end // 32)
    var prefix = directory[unsafe_offset=at]
    var mask = (UInt32(1) << UInt32(end % 32)) - 1
    return Int(prefix + pop_count(directory[unsafe_offset=at + 1] & mask))


@always_inline
def _kth(
    directory: ReadWords,
    rows: Int,
    stride: Int,
    var lo: Int,
    var hi: Int,
    var k: Int,
) -> UInt32:
    var key = UInt32(0)
    for level in range(1, INDEX_LEVELS):
        var base = level * stride
        var a = _ones(directory, base, lo, rows)
        var b = _ones(directory, base, hi, rows)
        var zeros = hi - lo - (b - a)
        key <<= 1
        if k < zeros:
            lo -= a
            hi -= b
        else:
            var split = rows - Int(directory[unsafe_offset=base])
            lo = split + a
            hi = split + b
            k -= zeros
            key |= 1
    return key ^ SIGN


def read_window_order(
    source: Pointer[Int32, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    directory: ReadWords,
    positions: ReadWords,
    length: UInt32,
    width: UInt32,
    needed: UInt32,
    centered: UInt32,
    rank: UInt32,
    result: WriteWords,
):
    var row = global_idx.x
    var rows = Int(length)
    if row >= rows:
        return
    var stride = 2 * ((rows + 31) // 32) + 1
    var after = 1 if centered == 0 else (Int(width) + 1) // 2
    var lo = max(0, row - (Int(width) - after))
    var hi = row + min(rows - row, after)
    lo -= _ones(directory, 0, lo, rows)
    hi -= _ones(directory, 0, hi, rows)
    var n = hi - lo
    var out_at = 3 * row
    result[unsafe_offset=out_at] = 0
    var missing = (
        directory[unsafe_offset=2 + 2 * (row // 32)] >> UInt32(row % 32)
    ) & 1
    if (
        n == 0
        or n < Int(needed)
        or (rank > 0 and rank < INDEX_MIN and missing != 0)
    ):
        return
    result[unsafe_offset=out_at] = UInt32(n)
    if rank == INDEX_MIN or rank == INDEX_MAX:
        result[unsafe_offset=out_at + 1] = _kth(
            directory, rows, stride, lo, hi, 0 if rank == INDEX_MIN else n - 1
        )
        return
    if rank == 0:
        var k = Int(positions[unsafe_offset=n])
        result[unsafe_offset=out_at + 1] = _kth(
            directory, rows, stride, lo, hi, k
        )
        result[unsafe_offset=out_at + 2] = _kth(
            directory, rows, stride, lo, hi, min(n - 1, k + 1)
        )
        return
    var key = (
        bitcast[DType.uint32](source[unsafe_offset=Int(value_offset) + row])
        ^ SIGN
    )
    var below = 0
    for level in range(1, INDEX_LEVELS):
        var base = level * stride
        var a = _ones(directory, base, lo, rows)
        var b = _ones(directory, base, hi, rows)
        if (key >> UInt32(32 - level)) & 1:
            below += hi - lo - (b - a)
            var split = rows - Int(directory[unsafe_offset=base])
            lo = split + a
            hi = split + b
        else:
            lo -= a
            hi -= b
    # Return the first and last one-based rank of this tie group.
    result[unsafe_offset=out_at + 1] = UInt32(below + 1)
    result[unsafe_offset=out_at + 2] = UInt32(below + hi - lo)
