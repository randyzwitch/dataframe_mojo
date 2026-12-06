"""As-of matching by an ordered key, retaining exact integer and temporal key
ordering. The right rows are listed by group in key order (input order when
already sorted, otherwise a stable sorted order), and each left row finds its
match on its own by binary search over its group's keys, so the left side
needs no order and any range of left rows can be matched apart from the
rest."""
from std.collections import Optional
from std.memory import Pointer
from std.sys import size_of
from dataframe.storage.column import Column
from .dtype import DataType, BELOW_UINT128, NUMERIC_DTYPES
from .series import Series, sort_indices
from .value import AnyValue


def _less[D: DType](a: Scalar[D], b: Scalar[D]) -> Bool:
    comptime if D.is_floating_point():
        # Match the dataframe's total order: NaNs follow all other values.
        return a < b or (a == a and b != b)
    else:
        return a < b


def _tolerance(
    value: Optional[AnyValue], dtype: DataType
) raises -> Tuple[Bool, Int128, Float64]:
    if not value:
        return (False, 0, 0)
    var scalar = value.value().copy()
    if scalar.is_null():
        raise Error("join_asof tolerance cannot be a null scalar; use None")
    var typ = scalar.dtype()
    var integer: Int128
    var floating: Float64
    if typ.is_duration():
        if not (dtype.is_date() or dtype.is_datetime() or dtype.is_duration()):
            raise Error("join_asof Duration tolerance requires a temporal key")
        integer = Int128(scalar.to_physical())
        if integer < 0:
            raise Error("join_asof tolerance must be nonnegative")
        if dtype.is_date():
            integer //= Int128(86400) * Int128(typ.per_second())
        else:
            integer = (
                integer * Int128(dtype.per_second()) // Int128(typ.per_second())
            )
        floating = Float64(integer)
    elif typ.is_integer():
        integer = Int128(
            scalar._int.cast[DType.uint64]()
        ) if typ.is_unsigned() else Int128(scalar._int)
        floating = Float64(integer)
    elif typ.is_float():
        floating = scalar._float
        if floating != floating or floating < 0:
            raise Error("join_asof tolerance must be nonnegative and not NaN")
        # No supported key can have an integer distance above UInt64.max.
        integer = (
            Int128(UInt64.max) if floating
            >= Float64(UInt64.max) else floating.cast[DType.int128]()
        )
    else:
        raise Error("join_asof tolerance must be numeric or a Duration")
    if integer < 0:
        raise Error("join_asof tolerance must be nonnegative")
    return (True, integer, floating)


def _is_sorted[
    D: DType
](column: Column[Scalar[D]], ids: List[Int], groups: Int) -> Bool:
    """Whether non-null keys ascend within each group."""
    var previous = List[Int](length=groups, fill=-1)
    for row in range(len(column)):
        if not column._valid(row):
            continue
        var group = ids[row] if len(ids) else 0
        var last = previous[group]
        if last >= 0 and _less(column._get(row), column._get(last)):
            return False
        previous[group] = row
    return True


def _sorted_order(key: Series, ids: List[Int]) raises -> List[Int]:
    """Stable row order by (group, key), null keys last in each group."""
    if len(ids) == 0:
        return key.arg_sort(nulls_last=True)
    return sort_indices([ids.copy(), key._sort_ranks(False, True)])


def asof_key_checks(
    left: Series,
    right: Series,
    strategy: String,
    tolerance: Optional[AnyValue],
) raises -> Tuple[Bool, Int128, Float64]:
    """Raise on keys or options an as-of match cannot use; the tolerance
    in key units (whether there is one, as an integer, as a float)."""
    var dtype = left.dtype()
    if dtype != right.dtype():
        raise Error(
            "join_asof key dtypes must match: "
            + dtype.name()
            + " and "
            + right.dtype().name()
        )
    if dtype == DataType.UINT128:
        # Distances between keys are Int128.
        raise Error("join_asof does not support uint128 keys")
    if not (
        dtype.is_integer()
        or dtype.is_float()
        or dtype.is_date()
        or dtype.is_datetime()
        or dtype.is_duration()
    ):
        raise Error(
            "join_asof requires integer, float, Date, Datetime or Duration keys"
        )
    if strategy not in ["backward", "forward", "nearest"]:
        raise Error("join_asof strategy must be backward, forward or nearest")
    return _tolerance(tolerance, dtype)


def asof_buckets(
    right: Series, right_ids: List[Int], matchable: List[Bool], nearest: Bool
) raises -> Tuple[List[Int], List[Int], List[Int]]:
    """The right rows a match may pick, by group in key order: each
    group's first position (then the end), the rows, and for `nearest`
    where null keys sit among them (`asof_nearest_probe`; empty without
    null keys). Rows already in key order within their group keep their
    order; otherwise the group's rows are taken in a stable (group, key)
    order with null keys last. Null keys and groups that cannot match are
    left out. `right` is one array."""
    comptime for k in range(BELOW_UINT128):
        comptime D = NUMERIC_DTYPES[k]
        if right._data.isa[Column[Scalar[D]]]():
            return _buckets(
                right,
                right._data[Column[Scalar[D]]],
                right_ids,
                matchable,
                nearest,
            )
    raise Error("Unsupported join_asof key storage")


def _buckets[
    D: DType
](
    right: Series,
    column: Column[Scalar[D]],
    right_ids: List[Int],
    matchable: List[Bool],
    nearest: Bool,
) raises -> Tuple[List[Int], List[Int], List[Int]]:
    var groups = len(matchable)
    var sequence: List[Int]
    if _is_sorted(column, right_ids, groups):
        sequence = List[Int](capacity=len(column))
        for row in range(len(column)):
            sequence.append(row)
    else:
        sequence = _sorted_order(right, right_ids)
    # Stable buckets by group: total work is linear for any number of
    # groups.
    var starts = List[Int](length=groups + 1, fill=0)
    for row in sequence:
        var g = right_ids[row] if len(right_ids) else 0
        if column._valid(row) and matchable[g]:
            starts[g + 1] += 1
    for g in range(groups):
        starts[g + 1] += starts[g]
    var places = starts.copy()
    var order = List[Int](length=starts[groups], fill=0)
    var marked = nearest and right.null_count() > 0
    # A position is marked with itself when a null key follows its row in
    # the group's sequence before the next non-null key.
    var stops = List[Int]()
    if marked:
        stops = List[Int](length=starts[groups], fill=Int.max)
    for row in sequence:
        var g = right_ids[row] if len(right_ids) else 0
        if not matchable[g]:
            continue
        if column._valid(row):
            order[places[g]] = row
            places[g] += 1
        elif marked and places[g] > starts[g]:
            stops[places[g] - 1] = places[g] - 1
    if marked:
        # Each position's first marked position at or after it in its
        # group (Int.max: none).
        for g in range(groups):
            for i in range(starts[g + 1] - 2, starts[g] - 1, -1):
                if stops[i] != i:
                    stops[i] = stops[i + 1]
    return (starts^, order^, stops^)


def _before[D: DType](key: Scalar[D], value: Scalar[D], past: Bool) -> Bool:
    """Whether `key` lies before the first key above `value` (`past`), or
    the first at or above it."""
    return _less(key, value) or (past and not _less(value, key))


def _seek[
    D: DType
](
    keys: Pointer[Scalar[D], MutAnyOrigin],
    start: Int,
    stop: Int,
    value: Scalar[D],
    past: Bool,
) -> Int:
    """The first position in [start, stop) whose key is above `value`
    (`past`), or at or above it."""
    var lo = start
    var hi = stop
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if _before(keys[unsafe_offset=mid], value, past):
            lo = mid + 1
        else:
            hi = mid
    return lo


def _gallop[
    D: DType
](
    keys: Pointer[Scalar[D], MutAnyOrigin],
    lo: Int,
    stop: Int,
    value: Scalar[D],
    past: Bool,
) -> Int:
    """`_seek` over [lo, stop) when every key before `lo` lies before the
    bound, searching outward from `lo` in doubling steps: the cost grows
    with the distance to the answer, not the range."""
    var low = lo
    var step = 1
    while True:
        var probe = low + step - 1
        if probe >= stop:
            return _seek(keys, low, stop, value, past)
        if not _before(keys[unsafe_offset=probe], value, past):
            return _seek(keys, low, probe, value, past)
        low = probe + 1
        step *= 2


def _resume[
    D: DType
](
    keys: Pointer[Scalar[D], MutAnyOrigin],
    hint: Int,
    start: Int,
    stop: Int,
    value: Scalar[D],
    past: Bool,
) -> Int:
    """`_seek` over [start, stop), resuming from the previous answer
    `hint` of the same group: from it when the key before it still lies
    before the bound, so ascending left keys cost little each, otherwise
    by a search of [start, hint)."""
    if hint > start and not _before(keys[unsafe_offset=hint - 1], value, past):
        return _seek(keys, start, hint, value, past)
    return _gallop(keys, hint, stop, value, past)


def asof_probe[
    D: DType, forward: Bool
](
    left: Column[Scalar[D]],
    keys: Column[Scalar[D]],
    left_ids: List[Int],
    starts: List[Int],
    order: List[Int],
    matchable: List[Bool],
    exact: Bool,
    tolerance: Tuple[Bool, Int128, Float64],
    mut matched: List[Int],
    first: Int,
    end: Int,
):
    """The backward (last key at or below) or forward (first key at or
    above) match of left rows [first, end), each found on its own by
    search over its group's keys in key order (`asof_buckets`; `keys` holds
    the key of each of `order`'s rows), resumed from the group's previous
    answer in the range while its left keys move forward."""
    var nulls = left.null_count() > 0
    var values = left._ptr()
    var at = keys._ptr()
    # Each group's last answer in this range, inverted when it lay before
    # the one before it (padded as in `asof_nearest_probe`). Keys moving
    # forward resume from it; otherwise the whole group is searched, whose
    # first probes are the same for every row and so stay in cache.
    var pad = 64 // size_of[Int]()
    var hints = List[Int](length=len(matchable) + 2 * pad, fill=-1)
    # Forward without exact matches and backward with them look past keys
    # equal to the left key.
    var past = exact != forward
    for row in range(first, end):
        if nulls and not left._valid(row):
            continue
        var g = left_ids[row] if len(left_ids) else 0
        if not matchable[g]:
            continue
        var start = starts[g]
        var stop = starts[g + 1]
        var value = values[unsafe_offset=row]
        var hint = hints[pad + g]
        var pos: Int
        if hint >= 0 and (
            hint == start or _before(at[unsafe_offset=hint - 1], value, past)
        ):
            pos = _gallop(at, hint, stop, value, past)
        else:
            pos = _seek(at, start, stop, value, past)
        hints[pad + g] = pos if pos >= max(hint, ~hint) else ~pos
        var chosen = -1
        comptime if forward:
            if pos < stop:
                chosen = pos
        else:
            if pos > start:
                chosen = pos - 1
        if chosen >= 0 and tolerance[0]:
            if _over_tolerance(value, at[unsafe_offset=chosen], tolerance):
                chosen = -1
        if chosen >= 0:
            matched[row] = order[chosen]


def _over_tolerance[
    D: DType
](
    value: Scalar[D], key: Scalar[D], tolerance: Tuple[Bool, Int128, Float64]
) -> Bool:
    comptime if D.is_floating_point():
        return not (abs(Float64(value) - Float64(key)) <= tolerance[2])
    else:
        return abs(Int128(value) - Int128(key)) > tolerance[1]


def _not_number[D: DType](value: Scalar[D]) -> Bool:
    comptime if D.is_floating_point():
        return value != value
    else:
        return False


def asof_nearest_probe[
    D: DType
](
    left: Column[Scalar[D]],
    keys: Column[Scalar[D]],
    left_ids: List[Int],
    starts: List[Int],
    order: List[Int],
    stops: List[Int],
    matchable: List[Bool],
    exact: Bool,
    tolerance: Tuple[Bool, Int128, Float64],
    mut matched: List[Int],
    first: Int,
    end: Int,
):
    """The nearest match of left rows [first, end), each found on its own
    by search over its group's keys in key order (`asof_buckets`),
    resumed from the group's previous answer in the range.

    The result is the one an ordered scan of the group's rows, null keys
    included, would pick. With `exact`, an equal key matches when it is the
    last non-null key before the first key above the left key and no null
    key sits between them; it is the last row of its run of equal keys.
    Otherwise the candidates are the last key below the left key and the
    first run of keys above it, taking that run's last row up to the first
    null key inside it, and the higher candidate wins at equal distance.
    A NaN key is above every number but never compares above or equal, so
    a NaN in the right keys only matches as the last key, and a NaN left
    key takes the group's last key (which no tolerance keeps). `stops`
    holds each position's first position followed by a null key in its
    group (`Int.max`: none), or is empty without null keys."""
    var marked = len(stops) > 0
    var nulls = left.null_count() > 0
    var values = left._ptr()
    var at = keys._ptr()
    # Each group's last answers in this range (above, then below): rows in
    # key order move forward from them like an ordered scan of both sides.
    # Every row writes them, so a cache line of padding on each side keeps
    # other threads' allocations off their lines.
    var groups = len(matchable)
    var pad = 64 // size_of[Int]()
    var hints = List[Int](length=2 * groups + 2 * pad, fill=-1)
    for row in range(first, end):
        if nulls and not left._valid(row):
            continue
        var g = left_ids[row] if len(left_ids) else 0
        if not matchable[g]:
            continue
        var start = starts[g]
        var stop = starts[g + 1]
        var value = values[unsafe_offset=row]
        var at_above = pad + g
        var at_below = pad + groups + g
        if hints[at_above] < 0:
            hints[at_above] = start
            hints[at_below] = start
        # The first key above the left key; a NaN is never above it.
        var above = _resume(at, hints[at_above], start, stop, value, True)
        hints[at_above] = above
        if above < stop and _not_number(at[unsafe_offset=above]):
            above = stop
        var chosen = -1
        if (
            exact
            and above > start
            and not (marked and stops[above - 1] == above - 1)
            and at[unsafe_offset=above - 1] == value
        ):
            chosen = above - 1
        else:
            # The last key below the left key; a NaN is never at or above
            # it, so a group without keys at or above takes its last key.
            var below = _resume(
                at, min(hints[at_below], above), start, above, value, False
            )
            hints[at_below] = below
            if below < above and _not_number(at[unsafe_offset=below]):
                below = above
            chosen = below - 1 if below > start else -1
            if above < stop:
                var upper = above
                var key = at[unsafe_offset=above]
                if above + 1 < stop and at[unsafe_offset=above + 1] == key:
                    upper = _gallop(at, above + 1, stop, key, True) - 1
                    if marked:
                        upper = min(upper, stops[above])
                if chosen < 0:
                    chosen = upper
                else:
                    var closer: Bool
                    comptime if D.is_floating_point():
                        closer = abs(Float64(key) - Float64(value)) <= abs(
                            Float64(value) - Float64(at[unsafe_offset=chosen])
                        )
                    else:
                        closer = abs(Int128(key) - Int128(value)) <= abs(
                            Int128(value) - Int128(at[unsafe_offset=chosen])
                        )
                    if closer:
                        chosen = upper
        if chosen >= 0 and tolerance[0]:
            if _over_tolerance(value, at[unsafe_offset=chosen], tolerance):
                chosen = -1
        if chosen >= 0:
            matched[row] = order[chosen]
