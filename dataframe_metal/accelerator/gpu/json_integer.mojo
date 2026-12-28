"""JSON integer parsing over native UTF-8 offsets on Metal."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid


def parse_json_integer(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    source: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt32,
    has_validity: UInt32,
    rows: UInt32,
    source_bytes: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    output[unsafe_offset=row] = 0
    if has_validity and not _valid(validity, validity_offset, row):
        return
    var first = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row] - first
    var right = offsets[unsafe_offset=row + 1] - first
    if left < 0 or right <= left or right > source_bytes:
        return
    var negative = source[unsafe_offset=Int(left)] == 45
    var value = Int64(0)
    for i in range(Int(left) + Int(negative), Int(right)):
        value = value * 10 + (Int64(source[unsafe_offset=i]) - 48)
    output[unsafe_offset=row] = -value if negative else value
