"""Parse CPU-compatible ISO times to Int64 nanoseconds without floats."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid
from .iso_temporal_helpers import clock_nanos


def iso_time_text(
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
    if left < 0 or right > byte_count or size < 5 or size > 18:
        failure[unsafe_offset=row] = 1
        return
    var value, good = clock_nanos(source, Int(left), Int(size))
    if good:
        output[unsafe_offset=row] = value
        valid[unsafe_offset=row] = 1
    else:
        failure[unsafe_offset=row] = 1
