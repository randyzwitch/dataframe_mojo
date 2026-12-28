"""Non-overlapping literal replacement starts in a bounded UTF-8 window."""
from max.gpu import global_idx
from std.memory import Pointer


def multiple_starts(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    pattern: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    width: UInt32,
    leftmost: Int64,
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
    var next = start
    for pos in range(start, end):
        starts[unsafe_offset=pos] = 0
        if pos < next:
            continue
        var cursor = 0
        var best = 0
        var winner = UInt8(0)
        for i in range(Int(width)):
            var size = Int(pattern[unsafe_offset=cursor])
            cursor += 1
            var at = pos if leftmost else pos + 1 - size
            if at >= next and at + size <= end and size > best:
                var matched = True
                for j in range(size):
                    if (
                        data[unsafe_offset=at + j]
                        != pattern[unsafe_offset=cursor + j]
                    ):
                        matched = False
                        break
                if matched:
                    winner = UInt8(i + 1)
                    best = size
                    if leftmost:
                        break
            cursor += size
        if best:
            next = pos + best if leftmost else pos + 1
            starts[unsafe_offset=next - best] = winner
