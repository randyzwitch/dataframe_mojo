"""Copy pre-sized, non-overlapping string spans and delimiters."""
from max.gpu import global_idx
from std.memory import Pointer


def join_rows(
    spans: Pointer[UInt32, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    delimiter: Pointer[UInt8, UntrackedOrigin[mut=False]],
    width: UInt32,
    count: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(count):
        return
    var start = Int(spans[unsafe_offset=3 * row])
    var size = Int(spans[unsafe_offset=3 * row + 1])
    var dest = Int(spans[unsafe_offset=3 * row + 2])
    if row:
        for i in range(Int(width)):
            output[unsafe_offset=dest + i] = delimiter[unsafe_offset=i]
        dest += Int(width)
    for i in range(size):
        output[unsafe_offset=dest + i] = data[unsafe_offset=start + i]
