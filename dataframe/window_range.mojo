"""Window frames whose edges are measured in values of the ordering key.

A frame such as `RANGE BETWEEN 5 PRECEDING AND 2 FOLLOWING` holds, for each
row, the rows of its partition whose key lies from 5 below the row's own key
to 2 above it (above and below swap when the order is descending). The rows
of a partition are in key order, so each frame is a run of consecutive rows
[begin, end). As the current row moves forward, the keys it measures from
only grow (or only shrink, descending), so both ends of its frame only move
forward: every frame of a partition is found in one pass, whatever the
frames' sizes. Each frame's aggregate then comes from the frame machinery
the rolling windows use (`_frames`), which combines partial states instead
of rereading the frame's rows.

A row whose key is null has no value to measure from, so an edge given by
an offset stops at the edge of its peers: the run of rows whose key is null.
NaN is treated the same way: it is equal to itself and above every number,
and no offset from a number reaches it. A row with a key never reaches the
null or NaN rows through an offset; only an UNBOUNDED edge goes past them.

Each edge is written as text: "u" for UNBOUNDED, or a sign and an amount:
"-" for PRECEDING, "+" for FOLLOWING, so CURRENT ROW is "+0". The amount is
a plain number ("5", "2.5"), or for date and timestamp keys a duration as
`dt.offset_by` takes it ("1d", "36h", "3mo").

The functions are named in `node.text`: counts, sums, means, extremes,
values at a row of the frame, and the moments ("std" and "var", with the
delta degrees of freedom in `node.integer`) and quantiles ("quantile_cont",
which interpolates, and "quantile_disc", which picks a value of the frame;
the fraction follows the edges in `node.text2`).
"""
from std.math import isnan

from dataframe.dtype import DataType
from dataframe.expr import (
    Node,
    ROLLING_MAX,
    ROLLING_MEAN,
    ROLLING_MIN,
    ROLLING_STD,
    ROLLING_SUM,
    ROLLING_VAR,
    _bits_float,
)
from dataframe.kernels.binary import validity
from dataframe.kernels.temporal import Offset
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.time.temporal import zone_of
from dataframe.time.windows import shift_time
from dataframe.window import (
    _as_float,
    _contiguous,
    _frames,
    _is_narrow,
    _narrow_sum,
    _widen,
)
from dataframe.window_quantile import quantile_frames

# What each row's key is: a value, NaN, or null.
comptime _VALUE: UInt8 = 0
comptime _NAN: UInt8 = 1
comptime _NULL: UInt8 = 2


@fieldwise_init
struct _Edge(Copyable):
    """One edge of the frame: unbounded, or an amount toward the start of
    the order (`sign` -1, PRECEDING) or toward its end (+1, FOLLOWING)."""

    var unbounded: Bool
    var sign: Int
    var amount: String

    def zero(self) -> Bool:
        return self.amount == "0"

    def duration(self) -> Bool:
        """Whether the amount is a duration ("1d") rather than a number."""
        for byte in self.amount.as_bytes():
            if (byte >= 97 and byte <= 122) or (byte >= 65 and byte <= 90):
                return True
        return False


def _edge(text: String) raises -> _Edge:
    if text == "u":
        return _Edge(True, 0, "")
    if text.byte_length() < 2:
        raise Error("a frame edge needs a sign and an amount: " + text)
    var sign = text.as_bytes()[0]
    if sign != 43 and sign != 45:
        raise Error("a frame edge starts with + or -: " + text)
    var amount = String(text[byte=1:])
    if amount.startswith("-"):
        raise Error("a frame's offset cannot be negative")
    return _Edge(False, -1 if sign == 45 else 1, amount^)


def _scaled(amount: String, scale: Int) raises -> Tuple[Int128, Bool]:
    """A plain decimal number times 10^scale: its whole part, and whether
    a fraction was left over (the amount then lies strictly between that
    whole number and the next)."""
    var whole = Int128(0)
    var fraction = False
    var digits_after = -1
    var any = False
    for byte in amount.as_bytes():
        if byte == 46 and digits_after < 0:
            digits_after = 0
            continue
        if byte < 48 or byte > 57:
            raise Error(
                "a frame's offset must be a plain number, got " + amount
            )
        any = True
        var digit = Int128(Int(byte) - 48)
        if digits_after < 0:
            whole = whole * 10 + digit
        elif digits_after < scale:
            whole = whole * 10 + digit
            digits_after += 1
        elif digit != 0:
            fraction = True
    if not any:
        raise Error("a frame's offset must be a number, got " + amount)
    # Places the amount did not write are zeros.
    for _ in range(max(digits_after, 0), scale):
        whole = whole * 10
    return (whole, fraction)


def _whole_target(
    key: Int128,
    edge: _Edge,
    direction: Int,
    whole: Int128,
    fraction: Bool,
    first: Bool,
) -> Int128:
    """The whole-number edge for `key` moved by the amount `whole` (plus a
    fraction, when `fraction`) toward the start (`edge.sign` -1) or the end
    of an order that ascends (`direction` 1) or descends (-1).

    Keys are whole numbers, so a frame's first edge can be rounded up
    toward the frame (ascending; down when descending) and its last edge
    rounded down (up when descending) without changing which keys lie
    between them."""
    var up = first == (direction > 0)
    if edge.sign * direction > 0:
        # The amount is added.
        return key + whole + (Int128(1) if fraction and up else Int128(0))
    return key - whole - (Int128(1) if fraction and not up else Int128(0))


def _sweep[
    D: DType
](
    keys: List[Scalar[D]],
    kinds: List[UInt8],
    first_targets: List[Scalar[D]],
    last_targets: List[Scalar[D]],
    first: _Edge,
    last: _Edge,
    starts: List[Int],
    descending: Bool,
    mut begins: List[Int],
    mut ends: List[Int],
) raises:
    """Each row's frame [begin, end) within its partition, given the key
    each of its offset edges reaches (`first_targets`, `last_targets`, read
    only at rows whose key is a value)."""
    for p in range(len(starts) - 1):
        var start = starts[p]
        var stop = starts[p + 1]
        # The rows with a value are one run, the nulls and NaN outside it.
        var lo = start
        while lo < stop and kinds[lo] != _VALUE:
            lo += 1
        var hi = lo
        while hi < stop and kinds[hi] == _VALUE:
            hi += 1
        for r in range(hi, stop):
            if kinds[r] == _VALUE:
                raise Error("a RANGE frame's keys are not in order")
        for r in range(lo + 1, hi):
            if descending:
                if keys[r] > keys[r - 1]:
                    raise Error("a RANGE frame's keys are not in order")
            elif keys[r] < keys[r - 1]:
                raise Error("a RANGE frame's keys are not in order")
        var at_first = lo
        var at_last = lo
        var row = start
        while row < stop:
            if kinds[row] != _VALUE:
                # Null or NaN keys: an offset edge stops at their peers.
                var run_end = row
                while run_end < stop and kinds[run_end] == kinds[row]:
                    run_end += 1
                for r in range(row, run_end):
                    begins[r] = start if first.unbounded else row
                    ends[r] = stop if last.unbounded else run_end
                row = run_end
                continue
            var begin = start
            if not first.unbounded:
                var target = first_targets[row]
                # The edges move forward with the rows; moving back covers
                # keys whose shifted values are not in order (a clock change
                # in a time zone).
                while at_first > lo and _inside(
                    keys[at_first - 1], target, descending
                ):
                    at_first -= 1
                while at_first < hi and not _inside(
                    keys[at_first], target, descending
                ):
                    at_first += 1
                begin = at_first
            var end = stop
            if not last.unbounded:
                var target = last_targets[row]
                while at_last > lo and _past(
                    keys[at_last - 1], target, descending
                ):
                    at_last -= 1
                while at_last < hi and not _past(
                    keys[at_last], target, descending
                ):
                    at_last += 1
                end = at_last
            begins[row] = begin
            ends[row] = max(end, begin)
            row += 1


@always_inline
def _inside[
    D: DType
](key: Scalar[D], target: Scalar[D], descending: Bool) -> Bool:
    """Whether `key` is at or after the frame's first edge `target`."""
    return key <= target if descending else key >= target


@always_inline
def _past[
    D: DType
](key: Scalar[D], target: Scalar[D], descending: Bool) -> Bool:
    """Whether `key` is after the frame's last edge `target`."""
    return key < target if descending else key > target


def range_frame_bounds(
    key: Series,
    starts: List[Int],
    first_text: String,
    last_text: String,
    descending: Bool,
) raises -> Tuple[List[Int], List[Int]]:
    """Each row's frame [begin, end) in rows, for partitions that are the
    row ranges at `starts`, each in order of `key`."""
    var first = _edge(first_text)
    var last = _edge(last_text)
    var n = len(key)
    var begins = List[Int](unsafe_uninit_length=n)
    var ends = List[Int](unsafe_uninit_length=n)
    var dtype = key.dtype()
    var valid = validity(key)
    var kinds = List[UInt8](unsafe_uninit_length=n)
    for i in range(n):
        kinds[i] = _VALUE if valid[i] else _NULL
    var direction = -1 if descending else 1
    if dtype.is_float():
        if first.duration() or last.duration():
            raise Error(
                "an INTERVAL frame offset needs a date or timestamp ORDER BY"
            )
        var keys_series = key.cast(DataType.FLOAT64)
        ref column = keys_series._data[Column[Float64]]
        var keys = List[Float64](unsafe_uninit_length=n)
        var at_first = List[Float64](unsafe_uninit_length=n)
        var at_last = List[Float64](unsafe_uninit_length=n)
        var by_first = Float64(0)
        var by_last = Float64(0)
        if not first.unbounded:
            by_first = Float64(first.sign * direction) * atof(first.amount)
        if not last.unbounded:
            by_last = Float64(last.sign * direction) * atof(last.amount)
        for i in range(n):
            var value = column._get(i)
            keys[i] = value
            if kinds[i] == _VALUE and isnan(value):
                kinds[i] = _NAN
            at_first[i] = value + by_first
            at_last[i] = value + by_last
        _sweep[DType.float64](
            keys,
            kinds,
            at_first,
            at_last,
            first,
            last,
            starts,
            descending,
            begins,
            ends,
        )
        return (begins^, ends^)
    var scale = 0
    var source = key.copy()
    var integer = dtype.is_integer()
    var temporal = dtype.is_date() or dtype.is_datetime()
    var durations = first.duration() or last.duration()
    if dtype.is_decimal():
        scale = dtype.scale()
        source = key._decimal128()
    elif integer:
        source = key.cast(DataType.INT128)
    elif not temporal:
        raise Error(
            "a RANGE frame with an offset needs a numeric, date or timestamp"
            " ORDER BY, not " + dtype.name()
        )
    if durations and not temporal:
        raise Error(
            "an INTERVAL frame offset needs a date or timestamp ORDER BY"
        )
    # Dates measured by a duration are compared as timestamps, which a
    # duration of hours can reach.
    var shifted_type = dtype.copy()
    var per_key = Int128(1)
    if dtype.is_date() and durations:
        shifted_type = DataType.datetime("us")
        per_key = Int128(86400) * Int128(1000000)
        # A number of days beside a duration is a duration of days.
        if not first.unbounded and not first.duration() and not first.zero():
            first.amount += "d"
        if not last.unbounded and not last.duration() and not last.zero():
            last.amount += "d"
    var low = Int128.min
    var high = Int128.max
    if integer:
        if dtype.is_signed():
            low = -(Int128(1) << Int128(dtype.bit_width() - 1))
            high = (Int128(1) << Int128(dtype.bit_width() - 1)) - 1
        else:
            low = 0
            high = (Int128(1) << Int128(dtype.bit_width())) - 1
    var keys = List[Int128](unsafe_uninit_length=n)
    if temporal:
        ref column = source._data[Column[Int64]]
        for i in range(n):
            keys[i] = Int128(column._get(i)) * per_key
    else:
        ref column = source._data[Column[Int128]]
        for i in range(n):
            keys[i] = column._get(i)
    var at_first = List[Int128](unsafe_uninit_length=n)
    var at_last = List[Int128](unsafe_uninit_length=n)
    _targets(
        keys,
        kinds,
        first,
        direction,
        True,
        scale,
        shifted_type,
        integer,
        low,
        high,
        dtype,
        at_first,
    )
    _targets(
        keys,
        kinds,
        last,
        direction,
        False,
        scale,
        shifted_type,
        integer,
        low,
        high,
        dtype,
        at_last,
    )
    _sweep[DType.int128](
        keys,
        kinds,
        at_first,
        at_last,
        first,
        last,
        starts,
        descending,
        begins,
        ends,
    )
    return (begins^, ends^)


def _targets(
    keys: List[Int128],
    kinds: List[UInt8],
    edge: _Edge,
    direction: Int,
    first: Bool,
    scale: Int,
    shifted_type: DataType,
    integer: Bool,
    low: Int128,
    high: Int128,
    key_type: DataType,
    mut out: List[Int128],
) raises:
    """The key each row's `edge` reaches, at the rows whose key is a
    value. An integer key that would leave its type's range there is an
    overflow, as the key's own arithmetic would be."""
    if edge.unbounded:
        return
    var n = len(keys)
    if edge.zero():
        for i in range(n):
            out[i] = keys[i]
        return
    if edge.duration():
        var by = edge.amount.copy()
        if edge.sign * direction < 0:
            by = String("-", edge.amount)
        var zoned = (
            shifted_type.is_datetime() and shifted_type.time_zone() != ""
        )
        var offset = Offset(shifted_type, by)
        var zone = zone_of(shifted_type)
        for i in range(n):
            if kinds[i] != _VALUE:
                continue
            var time = Int64(keys[i])
            out[i] = Int128(
                shift_time(
                    time, shifted_type, by, zone
                ) if zoned else offset.apply(time)
            )
        return
    var amount = _scaled(edge.amount, scale)
    if key_type.is_datetime():
        raise Error("a RANGE frame over timestamps needs INTERVAL offsets")
    for i in range(n):
        if kinds[i] != _VALUE:
            continue
        var target = _whole_target(
            keys[i], edge, direction, amount[0], amount[1], first
        )
        if integer and not amount[1] and (target < low or target > high):
            raise Error(
                "Out of Range: the frame edge "
                + String(keys[i])
                + (" + " if edge.sign * direction > 0 else " - ")
                + edge.amount
                + " is outside "
                + key_type.name()
            )
        out[i] = target


def _valid_counts(input: Series) -> List[Int]:
    """The number of valid values before each row, and in all of them."""
    var valid = validity(input)
    var counts = List[Int](unsafe_uninit_length=len(valid) + 1)
    counts[0] = 0
    for i in range(len(valid)):
        counts[i + 1] = counts[i] + Int(valid[i])
    return counts^


def _reduced(
    node: Node,
    input: Series,
    begins: List[Int],
    ends: List[Int],
    starts: List[Int],
    quantile: Float64,
) raises -> Series:
    """The function `node.text` names over each row's frame of `input`;
    `quantile` is the fraction the quantile functions take."""
    var how = node.text
    var n = len(input)
    if how == "count_rows" or how == "count":
        var counts = List[Int64](unsafe_uninit_length=n)
        if how == "count_rows":
            for i in range(n):
                counts[i] = Int64(ends[i] - begins[i])
        else:
            var before = _valid_counts(input)
            for i in range(n):
                counts[i] = Int64(before[ends[i]] - before[begins[i]])
        return Series("", Column[Int64](counts^))
    if how == "first" or how == "last" or how == "nth":
        var source = List[Int](unsafe_uninit_length=n)
        for i in range(n):
            var at = begins[i] + Int(node.integer) - 1
            if how == "first":
                at = begins[i]
            elif how == "last":
                at = ends[i] - 1
            source[i] = at if at >= begins[i] and at < ends[i] else -1
        return input.take_or_null(source)
    if how == "first_valid" or how == "last_valid" or how == "nth_valid":
        # The valid rows in order; a frame's valid rows are a run of them.
        var before = _valid_counts(input)
        var places = List[Int](capacity=before[n])
        for i in range(n):
            if before[i + 1] > before[i]:
                places.append(i)
        var source = List[Int](unsafe_uninit_length=n)
        for i in range(n):
            var lo = before[begins[i]]
            var hi = before[ends[i]]
            var k = lo + Int(node.integer) - 1
            if how == "first_valid":
                k = lo
            elif how == "last_valid":
                k = hi - 1
            source[i] = places[k] if k >= lo and k < hi else -1
        return input.take_or_null(source)
    if how == "std" or how == "var":
        var spec = node.copy()
        spec.op = ROLLING_STD if how == "std" else ROLLING_VAR
        # The delta degrees of freedom: a frame needs more values than that.
        spec.min_count = Int(node.integer)
        return _frames(spec, input, begins, ends, starts, 1)
    if how == "quantile_cont":
        return quantile_frames(
            input, begins, ends, starts, 1, quantile, "linear"
        )
    if how == "quantile_disc":
        return _discrete_quantiles(input, begins, ends, starts, quantile)
    var op: Int
    if how == "sum":
        op = ROLLING_SUM
    elif how == "mean":
        op = ROLLING_MEAN
    elif how == "min":
        op = ROLLING_MIN
    elif how == "max":
        op = ROLLING_MAX
    else:
        raise Error("there is no frame function " + how)
    var spec = node.copy()
    spec.op = op
    spec.min_count = 0
    if op == ROLLING_SUM and _is_narrow(input.dtype()):
        if input.dtype() == DataType.UINT64:
            return _frames(spec, input, begins, ends, starts, 1)
        var total = _frames(spec, _widen(input), begins, ends, starts, 1)
        return _narrow_sum(total, input.dtype().sum_type())
    if op == ROLLING_MEAN and (
        _is_narrow(input.dtype()) or input.dtype().is_decimal()
    ):
        return _frames(spec, _as_float(input), begins, ends, starts, 1)
    return _frames(spec, input, begins, ends, starts, 1)


def _discrete_quantiles(
    input: Series,
    begins: List[Int],
    ends: List[Int],
    starts: List[Int],
    quantile: Float64,
) raises -> Series:
    """Each frame's value at the fraction `quantile` of its sorted values,
    without interpolation: the smallest value that at least that fraction
    of the frame's values are at or below, so the position ceil(c * q) - 1
    (at least 0) among the frame's c values in order. The value is one of
    the frame's own, of any type that sorts: the quantile is taken of each
    value's rank in sort order, and the rank is then read back as a row
    that holds it."""
    var ranks = input._sort_ranks(False, True)
    var n = len(ranks)
    var valid = validity(input)
    var rank_column = List[Float64](capacity=n)
    var row_of = List[Int](length=n + 2, fill=-1)
    for i in range(n):
        rank_column.append(Float64(ranks[i]))
        if valid[i] and row_of[ranks[i]] < 0:
            row_of[ranks[i]] = i
    var as_ranks = Series("", Column[Float64](rank_column^, valid))
    var picked = quantile_frames(
        as_ranks, begins, ends, starts, 1, quantile, "equiprobable"
    )
    ref chosen = picked._data[Column[Float64]]
    var source = List[Int](length=n, fill=-1)
    for j in range(n):
        if chosen._valid(j):
            source[j] = row_of[Int(chosen._get(j))]
    return input.take_or_null(source)


def range_frame_op(
    node: Node, input: Series, key: Series, ids: List[Int]
) raises -> Series:
    """A frame function over frames bounded by values of `key`, within each
    partition `ids` gives (none: one partition). Within a partition the
    rows must be in order of `key`: ascending, or descending when bit 0 of
    `node.min_count` is set, nulls together at one end. `node.text2` holds
    the two edges, separated by ";"."""
    if input.is_chunked() or key.is_chunked():
        return range_frame_op(node, input.rechunk(), key.rechunk(), ids)
    var n = len(input)
    var edges = node.text2.split(";")
    if len(edges) != 2 and len(edges) != 3:
        raise Error("a frame needs two edges: " + node.text2)
    var quantile = Float64(0.5)
    if len(edges) == 3:
        quantile = _bits_float(String(edges[2]))
    var descending = (node.min_count & 1) != 0
    var parts = _contiguous(n, ids)
    var values = input.copy()
    var keys = key.copy()
    if len(parts.order) > 0:
        values = input.take(parts.order)
        keys = key.take(parts.order)
    var bounds = range_frame_bounds(
        keys, parts.starts, String(edges[0]), String(edges[1]), descending
    )
    var result = _reduced(
        node, values, bounds[0], bounds[1], parts.starts, quantile
    )
    if len(parts.order) == 0:
        return result^
    var inverse = List[Int](unsafe_uninit_length=n)
    for k in range(n):
        inverse[parts.order[k]] = k
    return result.take(inverse)
