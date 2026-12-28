"""Aligned window prefixes and suffixes for wide integer min and max."""
from max.gpu import global_idx, block_idx, thread_idx
from max.gpu.sync import barrier
from std.memory import Pointer, unsafe_stack_allocation

comptime TILE = 128


@always_inline
def level_rows(rows: Int, width: Int) -> Int:
    return (rows // width) * ((width + TILE - 1) // TILE) + (
        (rows % width) + TILE - 1
    ) // TILE


@always_inline
def _pick[
    D: DType
](
    a: Scalar[D], b: Scalar[D], count: UInt32, added: UInt32, minimum: UInt32
) -> Scalar[D]:
    if added != 0 and (count == 0 or (b < a if minimum else b > a)):
        return b
    return a


def tile_extrema[
    D: DType
](
    source: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    length: UInt32,
    span: UInt32,
    minimum: UInt32,
    base: UInt64,
    previous: UInt64,
    previous_length: UInt32,
    previous_span: UInt32,
    keys: Pointer[Scalar[D], MutUntrackedOrigin],
    counts: Pointer[UInt32, MutUntrackedOrigin],
):
    # Divide each aligned width into independent tiles. The two groups
    # for each tile scan the same input in opposite directions.
    var tile = block_idx.x // 2
    var reverse = (block_idx.x & 1) != 0
    var lane = thread_idx.x
    var rows = Int(length)
    var width = Int(span)
    var tiles = (width + TILE - 1) // TILE
    var run = tile // tiles
    var left = run * width + tile % tiles * TILE
    var right = min(left + TILE, min(rows, (run + 1) * width))
    var row = right - 1 - lane if reverse else left + lane
    var active = lane < right - left
    var count = UInt32(0)
    var best = Scalar[D](0)
    if active:
        if base == 0:
            var bit = Int(bit_offset) + row
            if (
                nullable == 0
                or ((bits[unsafe_offset=bit // 8] >> UInt8(bit % 8)) & 1) != 0
            ):
                count = 1
                best = source[unsafe_offset=Int(value_offset) + row]
        else:
            # The last prefix or first suffix summarizes one child tile.
            var origin = run * Int(previous_span)
            var child = origin + (row - run * width) * TILE
            if not reverse:
                child = (
                    min(
                        child + TILE,
                        min(origin + Int(previous_span), Int(previous_length)),
                    )
                    - 1
                )
            var at = (
                Int(previous) + child + (Int(previous_length) if reverse else 0)
            )
            count = counts[unsafe_offset=at]
            best = keys[unsafe_offset=at]
    var shared = unsafe_stack_allocation[
        TILE, Scalar[D], address_space=.shared
    ]()
    var totals = unsafe_stack_allocation[TILE, UInt32, address_space=.shared]()
    shared[unsafe_offset=lane] = best
    totals[unsafe_offset=lane] = count
    comptime for step in range(7):
        comptime distance = 1 << step
        barrier()
        if lane >= distance:
            var added = totals[unsafe_offset=lane - distance]
            best = _pick[D](
                best,
                shared[unsafe_offset=lane - distance],
                count,
                added,
                minimum,
            )
            count += added
        barrier()
        shared[unsafe_offset=lane] = best
        totals[unsafe_offset=lane] = count
    if active:
        var out_at = Int(base) + row + (rows if reverse else 0)
        keys[unsafe_offset=out_at] = best
        counts[unsafe_offset=out_at] = count


@always_inline
def _edge[
    D: DType, reverse: Bool
](
    keys: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    counts: Pointer[UInt32, UntrackedOrigin[mut=False]],
    minimum: UInt32,
    var rows: Int,
    var width: Int,
    var row: Int,
) -> Tuple[Scalar[D], UInt32]:
    var best = Scalar[D](0)
    var count = UInt32(0)
    var base = 0
    # Each additional level contributes only complete neighboring tiles.
    # With fewer than 2^31 rows the fifth level always fits one tile.
    for _ in range(5):
        var at = base + row + (rows if reverse else 0)
        var added = counts[unsafe_offset=at]
        best = _pick[D](best, keys[unsafe_offset=at], count, added, minimum)
        count += added
        var run = row // width
        var tile = (row % width) // TILE
        comptime if reverse:
            if (tile + 1) * TILE >= min(width, rows - run * width):
                break
            tile += 1
        else:
            if tile == 0:
                break
            tile -= 1
        base += 2 * rows
        rows = level_rows(rows, width)
        width = (width + TILE - 1) // TILE
        row = run * width + tile
    return (best, count)


def rolling_edges[
    D: DType
](
    keys: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    counts: Pointer[UInt32, UntrackedOrigin[mut=False]],
    length: UInt32,
    span: UInt32,
    needed: UInt32,
    centered: UInt32,
    minimum: UInt32,
    output: Pointer[Scalar[D], MutUntrackedOrigin],
    valid: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    var rows = Int(length)
    if row >= rows:
        return
    var width = Int(span)
    var after = 1 if centered == 0 else (width + 1) // 2
    var lo = max(0, row - (width - after))
    var hi = min(rows, row + after) - 1
    var split = lo // width != hi // width
    var best = Scalar[D](0)
    var count = UInt32(0)
    # A clipped window in one run touches at least one end of it.
    if split or lo % width != 0:
        var left = _edge[D, True](keys, counts, minimum, rows, width, lo)
        best = left[0]
        count = left[1]
    if split or lo % width == 0:
        var right = _edge[D, False](keys, counts, minimum, rows, width, hi)
        best = _pick[D](best, right[0], count, right[1], minimum)
        count += right[1]
    output[unsafe_offset=row] = best
    valid[unsafe_offset=row] = UInt8(count != 0 and count >= needed)
