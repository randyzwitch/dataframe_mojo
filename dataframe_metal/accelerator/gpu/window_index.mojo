"""Stable binary partitions for nullable Int32 sliding order statistics."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block, warp
from std.bit import pop_count
from std.memory import Pointer, bitcast
from .asof_search import _bound
from .rolling_by import window_start
from .lexicographic_sort import compare_codes
from .row_selection import ReadWords, WriteWords, TICKET_BLOCK

comptime INDEX_LEVELS = 33
comptime INDEX_DENSE = UInt32(4)
comptime SIGN = UInt32(0x80000000)


def clock_bounds(
    ticks: Pointer[Int64, UntrackedOrigin[mut=False]],
    offset: UInt64,
    shift: Int64,
    closed_left: UInt32,
    closed_right: UInt32,
    length: UInt32,
    bounds: WriteWords,
):
    var row = global_idx.x
    if row >= Int(length):
        return
    var tick = ticks[unsafe_offset=Int(offset) + row]
    var lo = _bound[DType.int64](
        ticks,
        Int(offset),
        0,
        Int(length),
        window_start(ticks, Int(offset) + row, Int(length), tick, shift),
        closed_left == 0,
    )
    var hi = _bound[DType.int64](
        ticks, Int(offset), lo, Int(length), tick, closed_right != 0
    )
    bounds[unsafe_offset=2 * row] = UInt32(lo)
    bounds[unsafe_offset=2 * row + 1] = UInt32(hi)


comptime ORDINAL_NULLS = UInt32(2)


def window_ordinals(
    codes: Pointer[UInt64, UntrackedOrigin[mut=False]],
    order: ReadWords,
    length: UInt32,
    valid: UInt32,
    planes: UInt32,
    ties: UInt32,
    ordinals: Pointer[Int32, MutUntrackedOrigin],
):
    # The stable permutation puts nulls last. Quantiles need the exact
    # row, including the sign of a tied zero. Ranks need one shared key
    # per peer group, even for distinct NaN bit patterns.
    var i = global_idx.x
    var n = Int(length)
    if i >= n:
        return
    var row = Int(order[unsafe_offset=i])
    if i >= Int(valid):
        ordinals[unsafe_offset=row] = -1
        return
    var position = i
    if (
        ties != 0
        and i > 0
        and compare_codes[DType.uint64](
            codes,
            codes,
            n,
            n,
            Int(planes),
            Int(order[unsafe_offset=i - 1]),
            row,
        )
        == 0
    ):
        var lo = 0
        var hi = i - 1
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if (
                compare_codes[DType.uint64](
                    codes,
                    codes,
                    n,
                    n,
                    Int(planes),
                    Int(order[unsafe_offset=mid]),
                    row,
                )
                < 0
            ):
                lo = mid + 1
            else:
                hi = mid
        position = lo
    ordinals[unsafe_offset=row] = Int32(position)


@always_inline
def _missing(
    source: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bit: Int,
    row: Int,
    nullable: UInt32,
) -> Bool:
    if nullable == ORDINAL_NULLS:
        return source[unsafe_offset=row] < 0
    return (
        nullable != 0
        and ((bits[unsafe_offset=bit // 8] >> UInt8(bit % 8)) & 1) == 0
    )


def dense_codes(
    source: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    length: UInt32,
    codes: WriteWords,
):
    var row = global_idx.x
    if row >= Int(length):
        return
    var bit = Int(bit_offset) + row
    var missing = _missing(source, bits, bit, row, nullable)
    codes[unsafe_offset=row] = UInt32(missing)
    var key = UInt32(0)
    if not missing:
        key = (
            bitcast[DType.uint32](source[unsafe_offset=Int(value_offset) + row])
            ^ SIGN
        )
    codes[unsafe_offset=Int(length) + row] = key


def dense_events(
    codes: WriteWords,
    order: ReadWords,
    length: UInt32,
    width: UInt32,
    bounds: ReadWords,
):
    # Stable sort makes the neighbors of each row the previous and next
    # occurrence of its value, provided their keys (and validity) match.
    # For a fixed width, occurrences at most width apart have touching or
    # overlapping lifetimes. With clock bounds, merge only when the earlier
    # row is still present at the later timestamp. Between them the left
    # edge never moves backwards. Tied timestamps share both endpoints.
    var i = global_idx.x
    var n = Int(length)
    if i >= n:
        return
    var row = Int(order[unsafe_offset=i])
    var at = 2 * n + row
    if codes[unsafe_offset=row]:
        codes[unsafe_offset=at] = 0
        return
    var key = codes[unsafe_offset=n + row]
    var flags = UInt32(3)
    if i > 0:
        var prev = Int(order[unsafe_offset=i - 1])
        if (
            codes[unsafe_offset=prev] == 0
            and codes[unsafe_offset=n + prev] == key
            and (
                row - prev
                <= Int(width) if width else prev
                >= Int(bounds[unsafe_offset=2 * row])
            )
        ):
            flags -= 1
    if i + 1 < n:
        var following = Int(order[unsafe_offset=i + 1])
        if (
            codes[unsafe_offset=following] == 0
            and codes[unsafe_offset=n + following] == key
            and (
                following - row
                <= Int(width) if width else row
                >= Int(bounds[unsafe_offset=2 * following])
            )
        ):
            flags -= 2
    codes[unsafe_offset=at] = flags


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
    length: UInt32,
    events: ReadWords,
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
            # Dense ranks append two virtual planes to the raw observations.
            # All three use the same signed keys and different presence bits.
            if row >= Int(length):
                var plane = row // Int(length)
                var offset = row - plane * Int(length)
                var flags = events[unsafe_offset=2 * Int(length) + offset]
                one = 1 - ((flags >> UInt32(plane - 1)) & 1)
                if scatter:
                    key = events[unsafe_offset=Int(length) + offset]
            else:
                var bit = Int(bit_offset) + row
                if _missing(source, bits, bit, row, nullable):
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


@always_inline
def _rank_range(
    directory: ReadWords,
    rows: Int,
    stride: Int,
    var lo: Int,
    var hi: Int,
    key: UInt32,
) -> Tuple[Int, Int]:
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
    return (below, hi - lo)


def read_window_order(
    source: Pointer[Int32, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    directory: ReadWords,
    positions: ReadWords,
    bounds: ReadWords,
    length: UInt32,
    width: UInt32,
    needed: UInt32,
    centered: UInt32,
    rank: UInt32,
    order: ReadWords,
    ordinal: UInt32,
    result: WriteWords,
):
    var row = global_idx.x
    var source_rows = Int(length)
    var rows = 3 * source_rows if rank == INDEX_DENSE else source_rows
    if row >= source_rows:
        return
    var stride = 2 * ((rows + 31) // 32) + 1
    var after = 1 if centered == 0 else (Int(width) + 1) // 2
    var lo = max(0, row - (Int(width) - after))
    var hi = row + min(source_rows - row, after)
    if width == 0:
        lo = Int(bounds[unsafe_offset=2 * row])
        hi = Int(bounds[unsafe_offset=2 * row + 1])
    var start = lo
    var stop = hi
    lo -= _ones(directory, 0, lo, rows)
    hi -= _ones(directory, 0, hi, rows)
    var n = hi - lo
    var out_at = 3 * row
    result[unsafe_offset=out_at] = 0
    var missing = (
        directory[unsafe_offset=2 + 2 * (row // 32)] >> UInt32(row % 32)
    ) & 1
    if n == 0 or n < Int(needed) or (rank > 0 and missing != 0):
        return
    result[unsafe_offset=out_at] = UInt32(n)
    if rank == 0:
        var k = Int(positions[unsafe_offset=n])
        var first = _kth(directory, rows, stride, lo, hi, k)
        var second = _kth(directory, rows, stride, lo, hi, min(n - 1, k + 1))
        if ordinal:
            first = (
                order[unsafe_offset=Int(first)] if first
                < length else UInt32.max
            )
            second = (
                order[unsafe_offset=Int(second)] if second
                < length else UInt32.max
            )
        result[unsafe_offset=out_at + 1] = first
        result[unsafe_offset=out_at + 2] = second
        return
    var key = (
        bitcast[DType.uint32](source[unsafe_offset=Int(value_offset) + row])
        ^ SIGN
    )
    if rank == INDEX_DENSE:
        # In [start, stop), count entries before stop minus exits before
        # start. An occurrence at start still belongs to the window.
        var a = source_rows
        var b = 2 * source_rows
        var entries = _rank_range(
            directory,
            rows,
            stride,
            a - _ones(directory, 0, a, rows),
            a + stop - _ones(directory, 0, a + stop, rows),
            key,
        )[0]
        var exits = _rank_range(
            directory,
            rows,
            stride,
            b - _ones(directory, 0, b, rows),
            b + start - _ones(directory, 0, b + start, rows),
            key,
        )[0]
        var dense = UInt32(1 + entries - exits)
        result[unsafe_offset=out_at + 1] = dense
        result[unsafe_offset=out_at + 2] = dense
        return
    var pair = _rank_range(directory, rows, stride, lo, hi, key)
    var below = pair[0]
    # Return the first and last one-based rank of this tie group.
    result[unsafe_offset=out_at + 1] = UInt32(below + 1)
    result[unsafe_offset=out_at + 2] = UInt32(below + pair[1])
