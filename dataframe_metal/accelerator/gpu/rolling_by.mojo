"""Integer rolling reductions over ordered timestamps."""
from dataframe.time.calendar import civil_from_days, days_in_month
from max.gpu import global_idx
from std.memory import Pointer, bitcast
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
    moments_mode: UInt32,
    sum_output: Pointer[Int64, MutUntrackedOrigin],
    counts: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var total = Int64(0)
    var count = UInt32(0)
    var found = False
    var best = Int32(0)
    var square_low = UInt64(0)
    var square_high = UInt64(0)
    # Search both endpoints independently so duplicates share the same window.
    var tick = ticks[unsafe_offset=Int(tick_offset) + row]
    var lower = tick + shift
    if shift == 0:
        # Subtract one month, clamping the day to the preceding month.
        # The planner has checked that the resulting Date fits Int64.
        var date = civil_from_days(tick)
        var january = date[1] == 1
        var year = date[0] - Int64(january)
        var month = Int64(12) if january else date[1] - 1
        var length = days_in_month(year, month)
        lower = tick - (length + max(Int64(0), date[2] - length))
    var begin = _bound[DType.int64](
        ticks, Int(tick_offset), 0, Int(rows), lower, closed_left == 0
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
            var wide = value.cast[DType.int64]()
            total += wide
            if moments_mode != 0:
                # Each Int32 square fits in Int64. Two limbs keep the exact
                # sum even before host-side centered-moment cancellation.
                var square = UInt64(wide * wide)
                var next_low = square_low + square
                if next_low < square_low:
                    square_high += 1
                square_low = next_low
        count += 1
    counts[unsafe_offset=row] = count
    sum_output[unsafe_offset=row] = Int64(best) if extrema_mode else total
    if moments_mode:
        sum_output[unsafe_offset=Int(rows) + row] = bitcast[DType.int64](
            square_low
        )
        sum_output[unsafe_offset=2 * Int(rows) + row] = Int64(square_high)


# Quantiles use a separate kernel so sum, mean, extrema and moments retain
# their compact output allocation. Each row owns a 32-element sort scratch.


def rolling_int32_quantile_by(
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
    positions: Pointer[UInt8, UntrackedOrigin[mut=False]],
    sorted_values: Pointer[Int32, MutUntrackedOrigin],
    output: Pointer[Int32, MutUntrackedOrigin],
    counts: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var base = row * 32
    var count = 0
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
        var at = count
        while at > 0 and sorted_values[unsafe_offset=base + at - 1] > value:
            sorted_values[unsafe_offset=base + at] = sorted_values[
                unsafe_offset=base + at - 1
            ]
            at -= 1
        sorted_values[unsafe_offset=base + at] = value
        count += 1
    counts[unsafe_offset=row] = UInt32(count)
    if count == 0:
        output[unsafe_offset=2 * row] = 0
        output[unsafe_offset=2 * row + 1] = 0
        return
    # One pair of ranks per possible non-null count. No floating-point
    # operations or rounding of the requested quantile on the device.
    var lower = Int(positions[unsafe_offset=2 * (count - 1)])
    var upper = Int(positions[unsafe_offset=2 * (count - 1) + 1])
    output[unsafe_offset=2 * row] = sorted_values[unsafe_offset=base + lower]
    output[unsafe_offset=2 * row + 1] = sorted_values[
        unsafe_offset=base + upper
    ]


# Rank kernels keep every device value integral. The host finishes average ranks.
def rolling_int32_rank_by(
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
    sorted_values: Pointer[Int32, MutUntrackedOrigin],
    rank_counts: Pointer[Int32, MutUntrackedOrigin],
    counts: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var base = row * 32
    var count = 0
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
        var at = count
        while at > 0 and sorted_values[unsafe_offset=base + at - 1] > value:
            sorted_values[unsafe_offset=base + at] = sorted_values[
                unsafe_offset=base + at - 1
            ]
            at -= 1
        sorted_values[unsafe_offset=base + at] = value
        count += 1
    counts[unsafe_offset=row] = UInt32(count)
    var current_valid = True
    if has_validity != 0:
        var bit = bit_offset + UInt64(row)
        current_valid = (
            (validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
        ) != 0
    var base_out = 3 * row
    if not current_valid:
        rank_counts[unsafe_offset=base_out] = -1
        rank_counts[unsafe_offset=base_out + 1] = 0
        rank_counts[unsafe_offset=base_out + 2] = 0
        return
    var current = values[unsafe_offset=Int(value_offset) + row]
    var less = 0
    var equal = 0
    var dense_less = 0
    var previous = Int32(0)
    for i in range(count):
        var value = sorted_values[unsafe_offset=base + i]
        if value < current:
            less += 1
            if i == 0 or value != previous:
                dense_less += 1
        elif value == current:
            equal += 1
        previous = value
    rank_counts[unsafe_offset=base_out] = Int32(less)
    rank_counts[unsafe_offset=base_out + 1] = Int32(equal)
    rank_counts[unsafe_offset=base_out + 2] = Int32(dense_less)
