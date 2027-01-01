"""Compare each string with the UTF-8 bytes of its own pattern."""
from max.gpu import global_idx
from std.memory import Pointer
from .utf8_literal_predicate import Bytes, _compare


def row_text_flags(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Bytes,
    patterns: Pointer[Int64, UntrackedOrigin[mut=False]],
    needles: Bytes,
    rows: UInt32,
    mode: UInt32,
    flags: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    # Both offset arrays are slices into their original Arrow arrays.
    var start = Int(offsets[unsafe_offset=row] - offsets[])
    var size = Int(offsets[unsafe_offset=row + 1] - offsets[unsafe_offset=row])
    var at = Int(patterns[unsafe_offset=row] - patterns[])
    var width = Int(
        patterns[unsafe_offset=row + 1] - patterns[unsafe_offset=row]
    )
    flags[unsafe_offset=row] = 0
    if width > size:
        return
    if not width:
        flags[unsafe_offset=row] = 1
        return
    var last = size - width
    var first = last if mode == 1 else 0
    if mode == 0:
        last = 0
    for pos in range(first, last + 1):
        if _compare(data, start + pos, width, needles, at, width) == 0:
            flags[unsafe_offset=row] = 1
            return
