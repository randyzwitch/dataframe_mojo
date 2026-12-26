"""Binary search on length-delimited UTF-8 byte spans."""
from std.memory import Pointer
from max.gpu import global_idx


def insert_utf8(
    offsets: Pointer[UInt32, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    count: UInt32,
    rows: UInt32,
    lo: UInt32,
    hi: UInt32,
    null_at: UInt32,
    right: UInt32,
    descending: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var probe = Int(count) + row
    var start = Int(offsets[unsafe_offset=probe])
    var stop = Int(offsets[unsafe_offset=probe + 1])
    if data[unsafe_offset=start] == 0:
        output[unsafe_offset=row] = null_at
        return
    var low = Int(lo)
    var high = Int(hi)
    while low < high:
        var mid = (low + high) // 2
        var i = Int(offsets[unsafe_offset=mid]) + 1
        var end = Int(offsets[unsafe_offset=mid + 1])
        var j = start + 1
        while (
            i < end
            and j < stop
            and data[unsafe_offset=i] == data[unsafe_offset=j]
        ):
            i += 1
            j += 1
        var cmp = (end - i) - (stop - j)
        if i < end and j < stop:
            cmp = Int(data[unsafe_offset=i]) - Int(data[unsafe_offset=j])
        if descending != 0:
            cmp = -cmp
        if cmp < 0 or (cmp == 0 and right != 0):
            low = mid + 1
        else:
            high = mid
    output[unsafe_offset=row] = UInt32(low)
