"""Match daily grid positions to strictly increasing day offsets."""
from max.gpu import global_idx
from std.memory import Pointer


def match_days(
    days: Pointer[Int32, MutUntrackedOrigin],
    output: Pointer[Int32, MutUntrackedOrigin],
    count: Int32,
    rows: Int32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var low = 0
    var high = Int(count)
    while low < high:
        var mid = (low + high) // 2
        if days[unsafe_offset=mid] < Int32(row):
            low = mid + 1
        else:
            high = mid
    # Last input offset equals rows - 1.
    output[unsafe_offset=row] = Int32(low) if days[unsafe_offset=low] == Int32(
        row
    ) else Int32(-1)
