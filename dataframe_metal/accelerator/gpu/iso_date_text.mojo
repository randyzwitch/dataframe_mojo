"""Parse ISO dates with four to six year digits and an optional sign."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid
from .iso_temporal_helpers import parse_day


def iso_date_text(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    source: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt32,
    has_validity: UInt32,
    rows: UInt32,
    byte_count: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
    valid: Pointer[UInt8, MutUntrackedOrigin],
    failure: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    output[unsafe_offset=row] = 0
    valid[unsafe_offset=row] = 0
    failure[unsafe_offset=row] = 0
    if has_validity and not _valid(validity, validity_offset, row):
        return
    var first = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row] - first
    var right = offsets[unsafe_offset=row + 1] - first
    var size = right - left
    if left < 0 or right > byte_count or size < 10 or size > 13:
        failure[unsafe_offset=row] = 1
        return
    var days, good = parse_day(source, Int(left), Int(right))
    if good:
        output[unsafe_offset=row] = days
        valid[unsafe_offset=row] = 1
    else:
        failure[unsafe_offset=row] = 1
