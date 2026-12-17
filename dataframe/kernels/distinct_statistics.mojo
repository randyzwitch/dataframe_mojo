"""Approximate distinct-count statistics for columns in loaded tables.

As rows are appended, each column hashes a sample: the first 614 rows of
each 2,048-row chunk for integer types and the first 204 rows for other
types. A 64-register HyperLogLog sketch summarizes those hashes. A
Good-Turing correction scales the sample estimate to the full column.
Statistics are computed on first planner request and shared with copies
of the loaded table. Frames built by other routes do not carry these
statistics.
"""
from std.atomic import Atomic
from std.bit import count_trailing_zeros
from std.math import sqrt
from std.memory import ArcPointer, Pointer, bitcast
from std.sys import size_of

from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.dtype import NUMERIC_DTYPES, is_wide
from dataframe.series import Series
from dataframe.storage.string import StringColumn

# A HyperLogLog sketch of 2^P = 64 registers, indexed by P hash bits; the other
# Q = 64 - P bits give the leading-zero count. 64 one-byte registers give about
# 13% standard error (1.04 / sqrt(64)), enough to tell a join key's distinct
# count apart by orders of magnitude, at 64 bytes a column. _ALPHA is the
# sketch's standard bias correction.
comptime _P = 6
comptime _M = 64
comptime _Q = 58
comptime _ALPHA = 0.721347520444481703680
# Rows per vector, and how many of each vector's rows are hashed: 30% of integer
# rows, 10% of others, whose hashing costs more. A sample keeps the sketch cheap
# to build at load time; the rates are empirical choices.
comptime _VECTOR = 2048
comptime _INTEGRAL_SAMPLE = 614
comptime _BASE_SAMPLE = 204
comptime _MULTIPLIER = UInt64(0xD6E8FEB86659FD93)


@always_inline
def _mix(value: UInt64) -> UInt64:
    """Mix a 64-bit value with xor-shifts and odd multiplications."""
    var x = value
    x ^= x >> 32
    x *= _MULTIPLIER
    x ^= x >> 32
    x *= _MULTIPLIER
    x ^= x >> 32
    return x


@always_inline
def _fold(value: UInt64) -> UInt64:
    """The two halves of `value` times an odd constant, combined. A product's
    low half alone carries a bit only upwards, so a change in the top bits
    of one word would stay there and a change in the next word could undo
    it; the high half brings those bits back down."""
    var product = UInt128(value) * UInt128(_MULTIPLIER)
    return UInt64(product & UInt128(UInt64.max)) ^ UInt64(product >> 64)


def _hash_bytes(bytes: Span[UInt8, _]) -> UInt64:
    """Hash bytes as little-endian 8-byte words, zero-padding the last
    partial word."""
    var n = len(bytes)
    var h = UInt64(0xE17A1465) ^ (UInt64(n) * UInt64(0xC6A4A7935BD1E995))
    var at = 0
    while at + 8 <= n:
        var word = UInt64(0)
        for b in range(8):
            word |= UInt64(bytes[at + b]) << UInt64(8 * b)
        h = _fold(h ^ word)
        at += 8
    if at < n:
        var word = UInt64(0)
        for b in range(n - at):
            word |= UInt64(bytes[at + b]) << UInt64(8 * b)
        h = _fold(h ^ word)
    return _mix(h)


@always_inline
def _hash_value[D: DType](value: Scalar[D]) -> UInt64:
    """Hash one fixed-width value: 32-bit and narrower values through
    `uint32`, 64-bit values directly, and 128-bit values by mixing the high
    half into the low one (apart from it, equal halves would cancel and 0
    and -1 hash alike). Treat -0.0 as 0.0 and all NaNs as one value."""
    comptime if is_wide(D):
        var wide = value.cast[DType.uint128]()
        var low = UInt64(wide & UInt128(0xFFFFFFFFFFFFFFFF))
        var high = UInt64(wide >> 64)
        return _mix(low ^ _mix(high + UInt64(0x9E3779B97F4A7C15)))
    elif D.is_floating_point():
        # -0.0 hashes as 0.0 and every NaN as the quiet NaN.
        var x = value
        if x == 0:
            x = 0
        comptime if D == DType.float64:
            if x != x:
                return _mix(UInt64(0x7FF8000000000000))
            return _mix(bitcast[DType.uint64](rebind[Float64](x)))
        else:
            var single = x.cast[DType.float32]()
            if single != single:
                return _mix(UInt64(0x7FC00000))
            return _mix(bitcast[DType.uint32](single).cast[DType.uint64]())
    elif size_of[Scalar[D]]() == 8:
        return _mix(value.cast[DType.uint64]())
    else:
        return _mix(
            value.cast[DType.int32]().cast[DType.uint32]().cast[DType.uint64]()
        )


struct HyperLogLog(Copyable, Movable):
    """A 64-register HyperLogLog cardinality sketch."""

    var registers: List[UInt8]

    def __init__(out self):
        self.registers = List[UInt8](length=_M, fill=0)

    @always_inline
    def insert(mut self, hash: UInt64):
        var index = Int(hash & UInt64(_M - 1))
        var rest = (hash >> UInt64(_P)) | (UInt64(1) << UInt64(_Q))
        var rank = UInt8(count_trailing_zeros(rest) + 1)
        if rank > self.registers[index]:
            self.registers[index] = rank

    def count(self) -> Int:
        """Estimate cardinality from the harmonic register sum, with the
        high-range correction using register value Q."""
        var c = List[Float64](length=_Q + 2, fill=0)
        for r in self.registers:
            c[Int(r)] += 1
        var m = Float64(_M)
        var z = m * _tau((m - c[_Q]) / m)
        for k in range(_Q, 0, -1):
            z += c[k]
            z *= 0.5
        z += m * _sigma(c[0] / m)
        return Int(round(_ALPHA * m * m / z))


def _sigma(value: Float64) -> Float64:
    if value == 1.0:
        return Float64.max
    var x = value
    var y = 1.0
    var z = x
    while True:
        x *= x
        var previous = z
        z += x * y
        y += y
        if previous == z:
            return z


def _tau(value: Float64) -> Float64:
    if value == 0.0 or value == 1.0:
        return 0.0
    var x = value
    var y = 1.0
    var z = 1.0 - x
    while True:
        x = sqrt(x)
        var previous = z
        y *= 0.5
        z -= (1.0 - x) * (1.0 - x) * y
        if previous == z:
            return z / 3.0


def _integral(series: Series) -> Bool:
    """Select the higher sampling rate for integer logical types;
    decimals, dates, and timestamps use the base rate."""
    var dtype = series.dtype()
    return dtype.is_integer()


def distinct_estimate(series: Series) raises -> Int:
    """The column's distinct-count estimate after appending its rows, or -1 for
    a type without statistics (Boolean, nested). Every 2,048 rows of each chunk
    give their first 614 rows (integers) or 204 (anything else) to the sketch;
    nulls count as sampled rows but are not hashed. The estimate is `u + u^3 (n
    - s) / s^3` for u distinct among s sampled of n rows: the unsampled rows add
    values in proportion to (u / s)^3, near 1 when nearly every sampled value
    was distinct (likely a near-unique column) and near 0 when few were (the
    sample has likely seen most values). An empirical estimator."""
    if series._data.isa[BoolColumn]() or series.dtype().is_nested():
        return -1
    var take = _INTEGRAL_SAMPLE if _integral(series) else _BASE_SAMPLE
    var sketch = HyperLogLog()
    var sampled = 0
    var total = 0
    var parts = series.chunks() if series.is_chunked() else [series.copy()]
    for part in parts:
        var rows = len(part)
        var start = 0
        while start < rows:
            var window = min(_VECTOR, rows - start)
            var count = min(take, window)
            _sample(part, start, count, sketch)
            sampled += count
            total += window
            start += window
    if sampled == 0 or total == 0:
        return 0
    var u = Float64(min(sketch.count(), sampled))
    var s = Float64(sampled)
    var n = Float64(total)
    var unique_once = (u / s) * (u / s) * u
    var estimate = Int(u + unique_once / s * (n - s))
    return min(estimate, total)


def _sample(
    part: Series, start: Int, count: Int, mut sketch: HyperLogLog
) raises:
    """Hash rows [start, start + count) of one chunk into the sketch."""
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if part._data.isa[Column[Scalar[D]]]():
            ref column = part._data[Column[Scalar[D]]]
            for i in range(start, start + count):
                if column._valid(i):
                    sketch.insert(_hash_value[D](column._get(i)))
            return
    if part._data.isa[Column[Int128]]():
        ref column = part._data[Column[Int128]]
        for i in range(start, start + count):
            if column._valid(i):
                sketch.insert(_hash_value[DType.int128](column._get(i)))
        return
    if part._data.isa[StringColumn]():
        ref column = part._data[StringColumn]
        for i in range(start, start + count):
            if column._valid(i):
                sketch.insert(_hash_bytes(column._row_bytes(i)))
        return


@fieldwise_init
struct _ColumnCount(Copyable, Movable):
    var name: String
    # The column's storage when counted: a count belongs to these rows only.
    var identity: Int
    var rows: Int
    var count: Int


@fieldwise_init
struct _ColumnSample(Copyable, Movable):
    var name: String
    var identity: Int
    var rows: Int
    var runs: Int
    var run: Int
    var sample: Series


struct TableStatistics(Movable):
    """Distinct counts and row samples of one loaded table's columns,
    shared by every copy of the table and filled on first request. Each entry remembers the storage it was taken over, so a column
    replaced in a copy is taken again rather than read from the original."""

    var lock: Atomic[Int64]
    var counts: List[_ColumnCount]
    var samples: List[_ColumnSample]

    def __init__(out self):
        self.lock = Atomic[Int64](0)
        self.counts = List[_ColumnCount]()
        self.samples = List[_ColumnSample]()


def _shared(
    statistics: ArcPointer[TableStatistics],
) -> ref[MutAnyOrigin] TableStatistics:
    """The statistics every copy of a table shares, reached through their
    address. Plans run at once (a query's shared subplans) ask for one
    table's counts on several workers, so the lists are read and changed
    only under `lock`, through this reference, never through a `mut self`
    argument: a method's `mut self` promises sole access, and the counts
    it read before the lock could then be kept and used after it."""
    return Pointer[TableStatistics, MutAnyOrigin](
        unsafe_from_address=Int(Pointer(to=statistics[]))
    )[]


def _acquire(statistics: ArcPointer[TableStatistics]):
    ref lock = _shared(statistics).lock
    while True:
        var expected = Int64(0)
        if lock.compare_exchange(expected, 1):
            return


def _release(statistics: ArcPointer[TableStatistics]):
    _shared(statistics).lock.store(0)


def statistics_distinct(
    statistics: ArcPointer[TableStatistics], series: Series
) raises -> Int:
    """The column's distinct count, estimated once per column storage."""
    var identity = _identity(series)
    var rows = len(series)
    _acquire(statistics)
    for entry in _shared(statistics).counts:
        if (
            entry.name == series.name()
            and entry.identity == identity
            and entry.rows == rows
        ):
            var known = entry.count
            _release(statistics)
            return known
    _release(statistics)
    var count = distinct_estimate(series)
    _acquire(statistics)
    _shared(statistics).counts.append(
        _ColumnCount(series.name(), identity, rows, count)
    )
    _release(statistics)
    return count


def statistics_sample(
    statistics: ArcPointer[TableStatistics],
    series: Series,
    runs: Int,
    run: Int,
) raises -> Series:
    """`runs` evenly spaced runs of `run` rows of the column, end to
    end in one array. Evenly spaced runs, not a prefix: tables are often
    stored in date or key order, which a prefix would misjudge. The
    zero-copy slices are merged once; the planner's row estimates read
    the kept copy afterwards instead of merging them again."""
    var identity = _identity(series)
    var rows = len(series)
    _acquire(statistics)
    for entry in _shared(statistics).samples:
        if (
            entry.name == series.name()
            and entry.identity == identity
            and entry.rows == rows
            and entry.runs == runs
            and entry.run == run
        ):
            var known = entry.sample.copy()
            _release(statistics)
            return known^
    _release(statistics)
    var parts = List[Series](capacity=runs)
    for k in range(runs):
        parts.append(series.slice(k * (rows // runs), run))
    var merged = Series._from_chunks(parts).rechunk()
    _acquire(statistics)
    _shared(statistics).samples.append(
        _ColumnSample(series.name(), identity, rows, runs, run, merged.copy())
    )
    _release(statistics)
    return merged^


def statistics_known(
    statistics: ArcPointer[TableStatistics],
    name: String,
    identity: Int,
    rows: Int,
) -> Int:
    """The count kept for column `name` over this storage, or -1."""
    _acquire(statistics)
    for entry in _shared(statistics).counts:
        if (
            entry.name == name
            and entry.identity == identity
            and entry.rows == rows
        ):
            var count = entry.count
            _release(statistics)
            return count
    _release(statistics)
    return -1


def statistics_record(
    statistics: ArcPointer[TableStatistics],
    name: String,
    identity: Int,
    rows: Int,
    count: Int,
):
    """Keep a count of column `name` over this storage, taken from
    another copy of its rows."""
    _acquire(statistics)
    _shared(statistics).counts.append(_ColumnCount(name, identity, rows, count))
    _release(statistics)


def _identity(series: Series) -> Int:
    """The address of the series' storage: its chunk list when chunked,
    else its payload buffer."""
    if series.is_chunked():
        return Int(series._chunked.value().ptr())
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if series._data.isa[Column[Scalar[D]]]():
            return Int(series._data[Column[Scalar[D]]]._data.ptr())
    if series._data.isa[Column[Int128]]():
        return Int(series._data[Column[Int128]]._data.ptr())
    if series._data.isa[StringColumn]():
        return Int(series._data[StringColumn]._offsets.ptr())
    return 0
