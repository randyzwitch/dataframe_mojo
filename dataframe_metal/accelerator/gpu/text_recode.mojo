"""Exact string mapping lookup over native UTF-8 offsets on Metal."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid


def recode_match(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    source: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt32,
    has_validity: UInt32,
    rows: UInt32,
    source_bytes: Int64,
    key_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    keys: Pointer[UInt8, UntrackedOrigin[mut=False]],
    key_valid: Pointer[UInt8, UntrackedOrigin[mut=False]],
    key_count: UInt32,
    null_key: Int32,
    output: Pointer[Int32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    if has_validity and not _valid(validity, validity_offset, row):
        output[unsafe_offset=row] = null_key if null_key >= 0 else Int32(-2)
        return
    var first = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row] - first
    var right = offsets[unsafe_offset=row + 1] - first
    if left < 0 or right < left or right > source_bytes:
        output[unsafe_offset=row] = -1
        return
    var length = right - left
    var found = Int32(-1)
    for key in range(Int(key_count)):
        if key_valid[unsafe_offset=key] == 0:
            continue
        var key_start = key_offsets[unsafe_offset=key]
        var key_end = key_offsets[unsafe_offset=key + 1]
        if key_end - key_start != length:
            continue
        var same = True
        for at in range(Int(length)):
            if (
                source[unsafe_offset=Int(left) + at]
                != keys[unsafe_offset=Int(key_start) + at]
            ):
                same = False
                break
        if same:
            found = Int32(key)
            break
    output[unsafe_offset=row] = found
