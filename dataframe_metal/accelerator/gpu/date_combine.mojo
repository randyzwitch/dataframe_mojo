from max.gpu import global_idx
from std.memory import Pointer


def combine_ticks(
    days: Pointer[Int64, UntrackedOrigin[mut=False]],
    clocks: Pointer[Int64, UntrackedOrigin[mut=False]],
    day_offset: UInt64,
    clock_offset: UInt64,
    ticks: Int64,
    divisor: Int64,
    rows: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var day = days[unsafe_offset=Int(day_offset) + row]
    var within = clocks[unsafe_offset=Int(clock_offset) + row] % Int64(
        86400000000000
    )
    # Unsigned arithmetic also covers the partial day containing Int64.min.
    output[unsafe_offset=row] = Int64(
        UInt64(day) * UInt64(ticks) + UInt64(within // divisor)
    )
