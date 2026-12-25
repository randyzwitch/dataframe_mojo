"""Integer rolling reductions over ordered timestamps."""
from max.gpu import global_idx
from std.memory import Pointer
from .asof_search import _bound


def rolling_int32_by(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    ticks: Pointer[Int64, UntrackedOrigin[mut=False]],
    tick_offset: Int64,
    shift: Int64,
    closed_left: UInt32,
    closed_right: UInt32,
    value_offset: UInt64,
    bit_offset: UInt64,
    has_validity: UInt32,
    rows: UInt32,
    extrema_mode: UInt32,
    largest: UInt32,
    values_out: Pointer[Int64, MutUntrackedOrigin],
    counts: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var total = Int64(0)
    var count = UInt32(0)
    var found = False
    var best = Int32(0)
    # Search both endpoints independently so all rows at a duplicate
    # timestamp see the same window.
    var tick = ticks[unsafe_offset=Int(tick_offset) + row]
    var begin = _bound[DType.int64](
        ticks, Int(tick_offset), 0, Int(rows), tick + shift, closed_left == 0
    )
    var end = _bound[DType.int64](
        ticks, Int(tick_offset), begin, Int(rows), tick, closed_right != 0
    )
    for item in range(Int(begin), Int(end)):
        if has_validity != 0:
            var bit = bit_offset + UInt64(item)
            if (
                (validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) == 0:
                continue
        var value = values[unsafe_offset=Int(value_offset) + item]
        if extrema_mode != 0:
            if (
                not found
                or (largest == 0 and value < best)
                or (largest != 0 and value > best)
            ):
                best = value
                found = True
        else:
            total += value.cast[DType.int64]()
        count += 1
    counts[unsafe_offset=row] = count
    values_out[unsafe_offset=row] = Int64(best) if extrema_mode else total
