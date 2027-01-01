"""Signed fixed-width temporal bucket arithmetic."""
from dataframe.time.calendar import civil_from_days, days_from_civil
from max.gpu import global_idx
from std.memory import Pointer, bitcast


def temporal_bucket(
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    step: Int64,
    origin: Int64,
    rounded: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
    faults: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var value = values[unsafe_offset=row]
    if step < 0:
        var months = -step
        if rounded:
            # Match temporal._round's 28-day estimate per month.
            # Check both operations before the shift, even if the final
            # month's midnight would fit. The host ignores null payloads.
            var half_month = 14 * origin
            if months > Int64.max // half_month:
                faults[unsafe_offset=row] = 1
                output[unsafe_offset=row] = 0
                return
            var shift = months * half_month
            if value > Int64.max - shift:
                faults[unsafe_offset=row] = 1
                output[unsafe_offset=row] = 0
                return
            value += shift
        # Align to January of year zero, including years before that origin.
        var date = civil_from_days(value // origin)
        var index = date[0] * 12 + date[1] - 1
        # Subtract the floor remainder so even very large intervals avoid
        # overflowing a negative quotient times the month count.
        var remainder_months = index % months
        if index < Int64.min + remainder_months:
            faults[unsafe_offset=row] = 1
            output[unsafe_offset=row] = 0
            return
        var first = index - remainder_months
        # Reject an unrepresentable midnight before converting civil days
        # or multiplying by ticks per day.
        var earliest = civil_from_days(Int64.min // origin)
        var minimum = earliest[0] * 12 + earliest[1] - 1
        if first < minimum or (
            first == minimum and (earliest[2] != 1 or Int64.min % origin != 0)
        ):
            faults[unsafe_offset=row] = 1
            output[unsafe_offset=row] = 0
            return
        var days = days_from_civil(first // 12, first % 12 + 1, 1)
        output[unsafe_offset=row] = days * origin
        faults[unsafe_offset=row] = 0
        return
    # Avoid subtracting the origin from a potentially minimal timestamp.
    # Distances stay in [0, step). Rounding can select a representable upper
    # boundary even when the lower boundary itself is below Int64.min.
    var remainder = value % step
    if remainder < 0:
        remainder += step
    var distance = remainder - origin
    if distance < 0:
        distance += step
    var up = rounded != 0 and distance >= step - step // 2
    var delta = step - distance if up else -distance
    var bits = bitcast[DType.uint64](value) + bitcast[DType.uint64](delta)
    var result = bitcast[DType.int64](bits)
    output[unsafe_offset=row] = result
    faults[unsafe_offset=row] = UInt32(result < value if up else result > value)
