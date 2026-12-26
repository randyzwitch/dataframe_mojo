"""Exact bin indices for Int32 values and host-normalized Int64 fences."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid


def int_bin_codes(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    thresholds: Pointer[Int64, UntrackedOrigin[mut=False]],
    output: Pointer[UInt32, MutUntrackedOrigin],
    rows: UInt32,
    count: UInt32,
    value_offset: Int64,
    bit_offset: UInt32,
    nullable: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    if nullable != 0 and not _valid(validity, bit_offset, row):
        output[unsafe_offset=row] = UInt32.max
        return
    var value = Int64(values[unsafe_offset=Int(value_offset) + row])
    # Distinct fractional breaks can yield identical integer thresholds.
    # An upper bound crosses all of them, preserving unoccupied bins.
    var lo = 0
    var hi = Int(count)
    while lo < hi:
        var mid = (lo + hi) // 2
        if value >= thresholds[unsafe_offset=mid]:
            lo = mid + 1
        else:
            hi = mid
    output[unsafe_offset=row] = UInt32(lo)
