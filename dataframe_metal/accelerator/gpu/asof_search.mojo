"""Ordered-key backward, forward and nearest as-of row matching."""
from max.gpu import global_idx
from std.memory import Pointer

comptime AsOfTickets = Pointer[UInt32, MutUntrackedOrigin]


@always_inline
def _bound[
    dtype: DType
](
    right: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    offset: Int,
    start: Int,
    stop: Int,
    key: Scalar[dtype],
    upper: Bool,
) -> Int:
    var low = start
    var high = stop
    while low < high:
        var middle = low + (high - low) // 2
        var value = right[unsafe_offset=offset + middle]
        if value < key or (upper and value == key):
            low = middle + 1
        else:
            high = middle
    return low


@always_inline
def _ordered[dtype: DType](value: Scalar[dtype]) -> UInt64:
    comptime if dtype == DType.int32:
        return UInt64(Int64(value) - Int64(Int32.min))
    else:
        return value.cast[DType.uint64]() ^ UInt64(0x8000000000000000)


def asof_search[
    dtype: DType,
](
    left: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    left_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    rows: UInt32,
    right_rows: UInt32,
    left_value_offset: Int64,
    left_bit_offset: Int64,
    right_value_offset: Int64,
    has_left_validity: UInt32,
    is_forward: UInt32,
    nearest: UInt32,
    exact: UInt32,
    has_tolerance: UInt32,
    tolerance: UInt64,
    matches: AsOfTickets,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    matches[unsafe_offset=row] = UInt32.max
    var key_row = Int(left_value_offset) + Int(row)
    if has_left_validity != 0:
        var bit = left_bit_offset + Int64(row)
        var byte = Int(bit // 8)
        var within = UInt8(bit % 8)
        if (left_validity[unsafe_offset=byte] & (UInt8(1) << within)) == 0:
            return
    var key = left[unsafe_offset=key_row]
    var offset = Int(right_value_offset)
    var stop = Int(right_rows)
    var upper = nearest != 0 or is_forward != exact
    var low = _bound[dtype](right, offset, 0, stop, key, upper)
    var chosen = low if is_forward != 0 else low - 1
    if nearest != 0:
        # low is the first greater key. Strict matching skips the entire
        # equal run. Otherwise prefer its last row, as in asof_nearest_probe.
        if (
            exact == 0
            and chosen >= 0
            and right[unsafe_offset=offset + chosen] == key
        ):
            chosen = _bound[dtype](right, offset, 0, low, key, False) - 1
        if low < stop:
            var higher = right[unsafe_offset=offset + low]
            var use_higher = chosen < 0
            if chosen >= 0:
                var below = right[unsafe_offset=offset + chosen]
                var center = _ordered[dtype](key)
                use_higher = _ordered[dtype](
                    higher
                ) - center <= center - _ordered[dtype](below)
            if use_higher:
                # At equal distance CPU takes the higher key and the
                # last row in its run of duplicates.
                chosen = (
                    _bound[dtype](right, offset, low + 1, stop, higher, True)
                    - 1
                )
    if chosen >= 0 and chosen < stop:
        if has_tolerance != 0:
            var ordered_key = _ordered[dtype](key)
            var ordered_match = _ordered[dtype](
                right[unsafe_offset=offset + chosen]
            )
            var distance = (
                ordered_key - ordered_match if ordered_key
                >= ordered_match else ordered_match - ordered_key
            )
            if distance > tolerance:
                return
        matches[unsafe_offset=row] = UInt32(chosen)
