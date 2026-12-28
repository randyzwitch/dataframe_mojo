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


@always_inline
def _match[
    dtype: DType
](
    right: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    offset: Int,
    start: Int,
    stop: Int,
    key: Scalar[dtype],
    is_forward: UInt32,
    nearest: UInt32,
    exact: UInt32,
    has_tolerance: UInt32,
    tolerance: UInt64,
    row: Int,
    stops: Pointer[Int32, UntrackedOrigin[mut=False]],
    marker_base: Int,
    matches: AsOfTickets,
):
    var upper = nearest != 0 or is_forward != exact
    var low = _bound[dtype](right, offset, start, stop, key, upper)
    var chosen = low if is_forward != 0 else low - 1
    if nearest != 0:
        # low is the first greater key. Strict matching skips the entire
        # equal run. Otherwise prefer its last row, as in asof_nearest_probe.
        if chosen >= start and right[unsafe_offset=offset + chosen] == key:
            # A missing key directly after the equal run prevents an
            # exact match. Search strictly below and above in that case.
            if exact == 0 or (
                marker_base != 0
                and Int(stops[unsafe_offset=marker_base + chosen]) == chosen
            ):
                chosen = (
                    _bound[dtype](right, offset, start, low, key, False) - 1
                )
        if low < stop:
            var higher = right[unsafe_offset=offset + low]
            var use_higher = chosen < start
            if chosen >= start:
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
                if marker_base:
                    chosen = min(
                        chosen, Int(stops[unsafe_offset=marker_base + low])
                    )
    if chosen >= start and chosen < stop:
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
    _match[dtype](
        right,
        offset,
        0,
        stop,
        key,
        is_forward,
        nearest,
        exact,
        has_tolerance,
        tolerance,
        Int(row),
        right.unsafe_bitcast[Int32](),
        0,
        matches,
    )


def asof_group_search[
    dtype: DType,
](
    left: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    left_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    group_ids: Pointer[Int32, UntrackedOrigin[mut=False]],
    group_starts: Pointer[Int32, UntrackedOrigin[mut=False]],
    group_stops: Pointer[Int32, UntrackedOrigin[mut=False]],
    rows: UInt32,
    groups: UInt32,
    marker_base: UInt32,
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
    if has_left_validity != 0:
        var bit = left_bit_offset + Int64(row)
        var byte = Int(bit // 8)
        var within = UInt8(bit % 8)
        if (left_validity[unsafe_offset=byte] & (UInt8(1) << within)) == 0:
            return
    var group = group_ids[unsafe_offset=row]
    if group < 0 or UInt32(group) >= groups:
        return
    var start = Int(group_starts[unsafe_offset=Int(group)])
    var stop = Int(group_stops[unsafe_offset=Int(group)])
    if start < 0 or stop < start:
        return
    var key = left[unsafe_offset=Int(left_value_offset) + Int(row)]
    var offset = Int(right_value_offset)
    _match[dtype](
        right,
        offset,
        start,
        stop,
        key,
        is_forward,
        nearest,
        exact,
        has_tolerance,
        tolerance,
        Int(row),
        group_stops,
        Int(marker_base),
        matches,
    )
