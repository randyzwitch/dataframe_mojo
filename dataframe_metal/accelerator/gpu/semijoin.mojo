"""Mark preserved rows using exact integer or sorted tuple membership."""

from std.atomic import Atomic
from std.memory import Pointer
from max.gpu import global_idx, thread_idx
from .filter_sum import _valid
from .lexicographic_sort import compare_codes
from .equijoin import ReadWords, ReadRows, WriteRows
from .group_hash import _key_hash
from .group_state import atomic_or
from .multi_reduce import Bytes, read_integer

# Bound both allocated hash storage (24 MiB) and work on pathological chains.
comptime MAX_MEMBERSHIP_SLOTS = 1 << 21
comptime MAX_MEMBERSHIP_PROBES = 512


@always_inline
def _insert(
    values: Bytes,
    tag: UInt32,
    row: Int,
    base: UInt32,
    mask: UInt32,
    owners: Pointer[UInt32, MutUntrackedOrigin],
    keys: Pointer[Int64, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
):
    var key = read_integer(values, tag, row)
    var slot = _key_hash(key) & mask
    var limit = min(Int(mask) + 1, MAX_MEMBERSHIP_PROBES)
    var probes = 0
    while probes < limit:
        var address = owners.unsafe_offset(Int(slot))
        var owner = Atomic[UInt32].load(address)
        if owner == 0:
            var expected = UInt32(0)
            if Atomic[UInt32].compare_exchange[weak=True](
                address, expected, base + UInt32(row) + 1
            ):
                keys[unsafe_offset=Int(slot)] = key
                return
            if expected == 0:
                continue
            owner = expected
        # A ticket from this dispatch identifies an immutable native input.
        # Earlier windows have finished writing their winner's per-slot key.
        # This avoids spinning for a different lane to publish that key.
        var previous = owner - 1
        var other: Int64
        if previous >= base:
            other = read_integer(values, tag, Int(previous - base))
        else:
            other = keys[unsafe_offset=Int(slot)]
        if other == key:
            return
        slot = (slot + 1) & mask
        probes += 1
    atomic_or(control, UInt32(1))


def build_membership(
    values: Bytes,
    validity: Bytes,
    tag: UInt32,
    nullable: UInt32,
    bit_offset: UInt32,
    rows: UInt32,
    base: UInt32,
    mask: UInt32,
    owners: Pointer[UInt32, MutUntrackedOrigin],
    keys: Pointer[Int64, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if UInt32(row) < rows and not Atomic[UInt32].load(control):
        if not nullable or _valid(validity, bit_offset, row):
            _insert(values, tag, row, base, mask, owners, keys, control)
    if thread_idx.x == 0:
        _ = Atomic[UInt32].fetch_add(control.unsafe_offset(1), UInt32(1))


def probe_membership(
    values: Bytes,
    validity: Bytes,
    tag: UInt32,
    nullable: UInt32,
    bit_offset: UInt32,
    rows: UInt32,
    base: UInt32,
    mask: UInt32,
    anti: UInt32,
    owners: Pointer[UInt32, UntrackedOrigin[mut=False]],
    keys: Pointer[Int64, UntrackedOrigin[mut=False]],
    flags: Pointer[UInt32, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if UInt32(row) < rows:
        var found = False
        if not nullable or _valid(validity, bit_offset, row):
            var key = read_integer(values, tag, row)
            var slot = _key_hash(key) & mask
            for _ in range(min(Int(mask) + 1, MAX_MEMBERSHIP_PROBES)):
                if not owners[unsafe_offset=Int(slot)]:
                    break
                if keys[unsafe_offset=Int(slot)] == key:
                    found = True
                    break
                slot = (slot + 1) & mask
        flags[unsafe_offset=Int(base) + row] = UInt32(found != Bool(anti))
    if thread_idx.x == 0:
        _ = Atomic[UInt32].fetch_add(control.unsafe_offset(2), UInt32(1))


def probe_sorted_membership(
    probe: ReadWords,
    build: ReadWords,
    order: ReadRows,
    probes: UInt32,
    builds: UInt32,
    fields: UInt32,
    anti: UInt32,
    flags: WriteRows,
    control: WriteRows,
):
    var row = global_idx.x
    if thread_idx.x == 0:
        _ = Atomic[UInt32].fetch_add(control.unsafe_offset(1), UInt32(1))
    if row >= Int(probes):
        return
    # A tuple containing a null cannot match, even another null tuple.
    flags[unsafe_offset=row] = anti
    for k in range(Int(fields)):
        if probe[unsafe_offset=2 * k * Int(probes) + row]:
            return
    # One equality suffices regardless of duplicate multiplicity. Never
    # expand matches into pairs or allocate a per-probe match list.
    var lo = 0
    var hi = Int(builds)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var other = Int(order[unsafe_offset=mid])
        var cmp = compare_codes[DType.uint64](
            build, probe, Int(builds), Int(probes), 2 * Int(fields), other, row
        )
        if cmp == 0:
            flags[unsafe_offset=row] = 1 - anti
            return
        if cmp < 0:
            lo = mid + 1
        else:
            hi = mid
