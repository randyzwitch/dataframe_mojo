"""Bounded Int32 histogram counts with integer thresholds."""
from max.gpu import global_idx
from std.atomic import Atomic
from std.memory import Pointer


def histogram_int32(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    value_offset: Int64,
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: Int64,
    has_validity: UInt32,
    rows: UInt32,
    first: Int64,
    upper: Pointer[Int64, UntrackedOrigin[mut=False]],
    bins: UInt32,
    counts: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    if has_validity != 0:
        var bit = Int(validity_offset) + row
        if validity[unsafe_offset=bit // 8] & (UInt8(1) << UInt8(bit % 8)) == 0:
            return
    var value = Int64(values[unsafe_offset=Int(value_offset) + row])
    if value < first:
        return
    # Find the first right-closed edge. Multiple fractional edges may
    # map to the same integer. Their intervening bins stay empty.
    var lo = 0
    var hi = Int(bins)
    while lo < hi:
        var mid = (lo + hi) // 2
        if upper[unsafe_offset=mid] < value:
            lo = mid + 1
        else:
            hi = mid
    if lo < Int(bins):
        _ = Atomic[UInt32].fetch_add(counts.unsafe_offset(lo), UInt32(1))
