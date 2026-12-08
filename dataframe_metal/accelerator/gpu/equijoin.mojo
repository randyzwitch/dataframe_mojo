"""Exact tuple equality, per-probe multiplicity and stable equijoin pair emission."""

from max.gpu import global_idx
from std.memory import Pointer, bitcast
from .group_tuple_hash import _key_valid, _tuple_value
from .group_state import atomic_or
from .multi_reduce import Bytes
from .lexicographic_sort import compare_codes

comptime ReadWords = Pointer[UInt64, UntrackedOrigin[mut=False]]
comptime WriteWords = Pointer[UInt64, MutUntrackedOrigin]
comptime ReadRows = Pointer[UInt32, UntrackedOrigin[mut=False]]
comptime WriteRows = Pointer[UInt32, MutUntrackedOrigin]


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
                atomic_or(fault, UInt32(1))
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


def emit_join_pairs(
    starts: ReadRows,
    ends: ReadRows,
    sorted_build: ReadRows,
    probes: UInt32,
    total: UInt32,
    probe_tickets: WriteRows,
    build_tickets: WriteRows,
):
    var outrow = global_idx.x
    if outrow >= Int(total):
        return
    # Find the preserved row's interval. One thread per output keeps a
    # single high-multiplicity probe from serializing a large cross product.
    var lo = 0
    var hi = Int(probes)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if Int(ends[unsafe_offset=mid]) <= outrow:
            lo = mid + 1
        else:
            hi = mid
    var start = starts[unsafe_offset=lo]
    var ticket = UInt32.max
    if start != UInt32.max:
        var previous = Int(ends[unsafe_offset=lo - 1]) if lo else 0
        ticket = sorted_build[unsafe_offset=Int(start) + outrow - previous]
    probe_tickets[unsafe_offset=outrow] = UInt32(lo)
    build_tickets[unsafe_offset=outrow] = ticket
