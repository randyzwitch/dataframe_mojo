"""Exact tuple equality, per-probe multiplicity and stable equijoin pair emission."""

from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block
from std.memory import Pointer, bitcast
from .group_tuple_hash import _key_valid, _tuple_value
from .group_state import atomic_or
from .multi_reduce import Bytes
from .lexicographic_sort import compare_codes

comptime ReadWords = Pointer[UInt64, UntrackedOrigin[mut=False]]
comptime WriteWords = Pointer[UInt64, MutUntrackedOrigin]
comptime ReadRows = Pointer[UInt32, UntrackedOrigin[mut=False]]
comptime WriteRows = Pointer[UInt32, MutUntrackedOrigin]
comptime JOIN_SCAN_BLOCK = 256
comptime JOIN_CODE_OUT_OF_DOMAIN = UInt32(1)
comptime JOIN_INVALID_RANGE = UInt32(2)


def encode_join_field(
    values: Bytes,
    bits: Bytes,
    lut: ReadWords,
    descriptor: UInt64,
    domain: UInt32,
    lookup: UInt32,
    rows: UInt32,
    base: UInt32,
    stride: UInt32,
    field: UInt32,
    codes: WriteWords,
    fault: WriteRows,
):
    var local = global_idx.x
    if local >= Int(rows):
        return
    var valid = _key_valid(bits, descriptor, local)
    var word = UInt64(0)
    if valid:
        word = bitcast[DType.uint64](
            _tuple_value[False](values, descriptor, local, lut)
        )
        if domain != UInt32.max:
            if word >= UInt64(domain):
                atomic_or(fault, JOIN_CODE_OUT_OF_DOMAIN)
            elif lookup:
                word = lut[unsafe_offset=Int(lookup - 1) + Int(word)]
    var at = 2 * Int(field) * Int(stride) + Int(base) + local
    codes[unsafe_offset=at] = UInt64(not valid)
    codes[unsafe_offset=at + Int(stride)] = word


def locate_join_ranges(
    probe: ReadWords,
    build: ReadWords,
    sorted_build: ReadRows,
    nprobe: UInt32,
    nbuild: UInt32,
    fields: UInt32,
    starts: WriteRows,
    counts: WriteRows,
):
    var row = global_idx.x
    if row >= Int(nprobe):
        return
    starts[unsafe_offset=row] = UInt32.max
    counts[unsafe_offset=row] = 0
    var planes = 2 * Int(fields)
    for k in range(Int(fields)):
        # Unlike grouping, a tuple with any null never matches (even itself).
        if probe[unsafe_offset=2 * k * Int(nprobe) + row]:
            return
    var lo = 0
    var hi = Int(nbuild)
    # Retain the nearest known-greater key while finding the first match.
    var upper_fence = hi
    var found = False
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var other = Int(sorted_build[unsafe_offset=mid])
        var order = compare_codes(
            build, probe, Int(nbuild), Int(nprobe), planes, other, row
        )
        if order < 0:
            lo = mid + 1
        else:
            hi = mid
            found = order == 0
            if not found:
                upper_fence = mid
    if not found:
        return
    var start = lo
    lo += 1
    hi = upper_fence
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var other = Int(sorted_build[unsafe_offset=mid])
        if (
            compare_codes(
                build, probe, Int(nbuild), Int(nprobe), planes, other, row
            )
            <= 0
        ):
            lo = mid + 1
        else:
            hi = mid
    starts[unsafe_offset=row] = UInt32(start)
    counts[unsafe_offset=row] = UInt32(lo - start)


def scan_join_counts(
    starts: ReadRows,
    counts: WriteRows,
    totals: WriteWords,
    probes: UInt32,
    build_rows: UInt32,
    outer: UInt32,
    fault: WriteRows,
):
    var row = global_idx.x
    var contribution = UInt64(0)
    if row < Int(probes):
        var count = counts[unsafe_offset=row]
        if count > build_rows:
            atomic_or(fault, JOIN_INVALID_RANGE)
        else:
            var start = starts[unsafe_offset=row]
            if (count == 0 and start != UInt32.max) or (
                count != 0 and start > build_rows - count
            ):
                atomic_or(fault, JOIN_INVALID_RANGE)
            contribution = UInt64(max(count, outer))
    var end = block.prefix_sum[block_size=JOIN_SCAN_BLOCK, exclusive=False](
        contribution
    )
    if row < Int(probes):
        # The host checks the wide root total before any ticket is emitted.
        counts[unsafe_offset=row] = UInt32(end)
    if thread_idx.x == JOIN_SCAN_BLOCK - 1:
        totals[unsafe_offset=block_idx.x] = end


def scan_join_tiles(ends: WriteWords, totals: WriteWords, rows: UInt32):
    var row = global_idx.x
    var count = UInt64(0)
    if row < Int(rows):
        count = ends[unsafe_offset=row]
    var end = block.prefix_sum[block_size=JOIN_SCAN_BLOCK, exclusive=False](
        count
    )
    if row < Int(rows):
        ends[unsafe_offset=row] = end
    if thread_idx.x == JOIN_SCAN_BLOCK - 1:
        totals[unsafe_offset=block_idx.x] = end


def carry_join_tiles(ends: WriteWords, tiles: ReadWords, rows: UInt32):
    var row = global_idx.x
    if row < Int(rows) and block_idx.x:
        ends[unsafe_offset=row] += tiles[unsafe_offset=block_idx.x - 1]


def carry_join_counts(ends: WriteRows, tiles: ReadWords, rows: UInt32):
    var row = global_idx.x
    if row < Int(rows) and block_idx.x:
        ends[unsafe_offset=row] += UInt32(tiles[unsafe_offset=block_idx.x - 1])


@always_inline
def _find_probe(ends: ReadRows, lo: Int, hi: Int, output: Int) -> Int:
    var low = lo
    var high = hi
    while low < high:
        var mid = low + (high - low) // 2
        if Int(ends[unsafe_offset=mid]) <= output:
            low = mid + 1
        else:
            high = mid
    return low


def emit_single_outer_build_tickets(
    starts: ReadRows,
    sorted_build: ReadRows,
    probes: UInt32,
    build_tickets: WriteRows,
):
    var row = global_idx.x
    if row < Int(probes):
        var start = starts[unsafe_offset=row]
        build_tickets[unsafe_offset=row] = (
            UInt32.max if start
            == UInt32.max else sorted_build[unsafe_offset=Int(start)]
        )


def emit_join_pairs[
    rows_per_thread: Int
](
    starts: ReadRows,
    ends: ReadRows,
    sorted_build: ReadRows,
    probes: UInt32,
    total: UInt32,
    probe_tickets: WriteRows,
    build_tickets: WriteRows,
):
    # Consecutive output ranks can share their probe interval and prefix
    # lookups. Each thread emits a bounded number, even for a single hot key.
    var first = global_idx.x * rows_per_thread
    if first >= Int(total):
        return
    var probe = _find_probe(ends, 0, Int(probes), first)
    var stop = Int(ends[unsafe_offset=probe])
    var start = starts[unsafe_offset=probe]
    var before = (
        Int(ends[unsafe_offset=probe - 1]) if probe
        and start != UInt32.max else 0
    )
    for output in range(first, min(first + rows_per_thread, Int(total))):
        if output == stop:
            probe += 1
            stop = Int(ends[unsafe_offset=probe])
            if stop <= output:
                # Inner joins can have long stretches with no matches.
                probe = _find_probe(ends, probe + 1, Int(probes), output)
                stop = Int(ends[unsafe_offset=probe])
            start = starts[unsafe_offset=probe]
            before = output
        var ticket = UInt32.max
        if start != UInt32.max:
            ticket = sorted_build[unsafe_offset=Int(start) + output - before]
        probe_tickets[unsafe_offset=output] = UInt32(probe)
        build_tickets[unsafe_offset=output] = ticket
