"""Non-overlapping literal replacement starts in a bounded UTF-8 window."""
from max.gpu import global_idx
from std.memory import Pointer


def literal_replace_starts(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    pattern: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    width: UInt32,
    limit: Int64,
    extent: Int64,
    starts: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var first = offsets[]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < first or right < left or right - first > extent or not width:
        return
    # Each row owns its byte span. A UTF-8 literal's leading byte cannot
    # match a continuation byte, so byte search respects scalar boundaries.
    var start = Int(left - first)
    var end = Int(right - first)
    var remaining = limit
    var next = start
    for at in range(start, end):
        starts[unsafe_offset=at] = 0
        if at < next or remaining == 0 or end - at < Int(width):
            continue
        var matched = True
        for j in range(Int(width)):
            if data[unsafe_offset=at + j] != pattern[unsafe_offset=j]:
                matched = False
                break
        if matched:
            starts[unsafe_offset=at] = 1
            next = at + Int(width)
            if remaining > 0:
                remaining -= 1
