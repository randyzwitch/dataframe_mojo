"""Ordered-key backward, forward and nearest as-of row matching."""
from max.gpu import global_idx
from std.memory import Pointer, bitcast
from std.bit import count_leading_zeros
from ...group_key_format import float_key_word
from .soft_binary64 import add_binary64, widen_binary32

comptime AsOfTickets = Pointer[UInt32, MutUntrackedOrigin]


comptime _Keys = Pointer[UInt8, UntrackedOrigin[mut=False]]
comptime _SIGN = UInt64(1) << 63
comptime _INFINITY = UInt64(0x7FF0000000000000)


@always_inline
def _half_word(bits: UInt16) -> UInt64:
    # Exact widening even if the GPU flushes half subnormals.
    var sign = UInt64(bits >> 15) << 63
    var exp = Int((bits >> 10) & 31)
    var fraction = UInt64(bits & 1023)
    if exp == 31:
        return sign | _INFINITY | (fraction << 42)
    if exp:
        return sign | (UInt64(exp + 1008) << 52) | (fraction << 42)
    if not fraction:
        return sign
    var top = 63 - Int(count_leading_zeros(fraction))
    return (
        sign
        | (UInt64(top + 999) << 52)
        | ((fraction << UInt64(52 - top)) & UInt64(0xFFFFFFFFFFFFF))
    )


@always_inline
def _key[D: DType](source: _Keys, at: Int) -> UInt64:
    # Only the comparison word canonicalizes signed zeros and NaNs.
    # The gathered columns retain their original representation.
    comptime if D.is_floating_point():
        var raw: UInt64
        comptime if D == DType.float16:
            raw = _half_word(source.unsafe_bitcast[UInt16]()[unsafe_offset=at])
        elif D == DType.float32:
            raw = widen_binary32(
                source.unsafe_bitcast[UInt32]()[unsafe_offset=at]
            )
        else:
            raw = source.unsafe_bitcast[UInt64]()[unsafe_offset=at]
        var word = float_key_word[64](raw)
        return ~word if word & _SIGN else word ^ _SIGN
    elif D.is_unsigned():
        return UInt64(source.unsafe_bitcast[Scalar[D]]()[unsafe_offset=at])
    else:
        var x = Int64(source.unsafe_bitcast[Scalar[D]]()[unsafe_offset=at])
        return bitcast[DType.uint64](x) ^ _SIGN


@always_inline
def _distance[D: DType](a: UInt64, b: UInt64) -> UInt64:
    comptime if D.is_floating_point():
        # The CPU subtracts in Float64 for every floating width. Positive
        # IEEE words compare in numeric order, with NaN beyond infinity.
        var x = a ^ _SIGN if a & _SIGN else ~a
        var y = b ^ _SIGN if b & _SIGN else ~b
        return add_binary64(x, y ^ _SIGN) & ~_SIGN
    else:
        return a - b if a >= b else b - a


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
def _key_bound[
    D: DType
](
    right: _Keys,
    offset: Int,
    start: Int,
    stop: Int,
    key: UInt64,
    upper: Bool,
) -> Int:
    var low = start
    var high = stop
    while low < high:
        var middle = low + (high - low) // 2
        var value = _key[D](right, offset + middle)
        if value < key or (upper and value == key):
            low = middle + 1
        else:
            high = middle
    return low


@always_inline
def _match[
    D: DType
](
    right: _Keys,
    offset: Int,
    start: Int,
    stop: Int,
    key: UInt64,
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
    var above = _key_bound[D](right, offset, start, stop, key, upper)
    var chosen = above if is_forward != 0 else above - 1
    if nearest:
        # As in asof_nearest_probe, NaN sorts last but is never a
        # strictly greater candidate or an exact match.
        comptime if D.is_floating_point():
            if above < stop and _key[D](right, offset + above) > (
                _SIGN | _INFINITY
            ):
                above = stop
        var same = (
            Bool(exact)
            and above > start
            and _key[D](right, offset + above - 1) == key
            and not (
                marker_base
                and Int(stops[unsafe_offset=marker_base + above - 1])
                == above - 1
            )
        )
        comptime if D.is_floating_point():
            same = same and key <= (_SIGN | _INFINITY)
        if same:
            chosen = above - 1
        else:
            var below = above
            if above > start and _key[D](right, offset + above - 1) >= key:
                below = _key_bound[D](right, offset, start, above, key, False)
            comptime if D.is_floating_point():
                if below < above and _key[D](right, offset + below) > (
                    _SIGN | _INFINITY
                ):
                    below = above
            chosen = below - 1
            if above < stop:
                var higher = _key[D](right, offset + above)
                if chosen < start or _distance[D](higher, key) <= _distance[D](
                    key, _key[D](right, offset + chosen)
                ):
                    # A tie chooses the higher run's final row, up to the
                    # first interruption by a missing right key.
                    chosen = (
                        _key_bound[D](
                            right, offset, above + 1, stop, higher, True
                        )
                        - 1
                    )
                    if marker_base:
                        chosen = min(
                            chosen,
                            Int(stops[unsafe_offset=marker_base + above]),
                        )
    if chosen >= start and chosen < stop:
        if (
            has_tolerance
            and _distance[D](key, _key[D](right, offset + chosen)) > tolerance
        ):
            return
        matches[unsafe_offset=row] = UInt32(chosen)


def asof_search[
    dtype: DType,
](
    left: _Keys,
    left_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: _Keys,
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
    var key = _key[dtype](left, key_row)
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
    left: _Keys,
    left_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: _Keys,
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
    var key = _key[dtype](left, Int(left_value_offset) + Int(row))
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
