"""Calendar-aware bounds shared by rolling expressions and time grouping."""
from std.collections import Optional
from std.memory import ArcPointer, Pointer
from dataframe.storage.column import Column
from dataframe.dtype import DataType
from dataframe.parallel import Job, partitions, run_jobs, worker_count
from dataframe.series import Series
from dataframe.time.temporal import (
    parse_interval,
    zone_of,
    to_local,
    relocalize,
)
from dataframe.kernels.temporal import Offset, _offset, _offset_in, _truncate
from dataframe.time.timezone import TimeZone
from dataframe.vector.types import STANDARD_VECTOR_SIZE


@fieldwise_init
struct _Shift(Copyable):
    """An `Offset` applied to times in ascending order. A calendar month
    moves the date and keeps the time of day, so times on the same day
    shift by the same amount: the date arithmetic runs once per day, not
    once per row."""

    var offset: Offset
    var per_day: Int64
    var day: Int64
    var moved: Int64

    def __init__(out self, dtype: DataType, by: String) raises:
        self.offset = Offset(dtype, by)
        self.per_day = (
            Int64(1) if dtype.is_date() else Int64(86400) * dtype.per_second()
        )
        self.day = Int64.min
        self.moved = 0

    @staticmethod
    def unused(dtype: DataType) -> Self:
        return Self(
            offset=Offset.unused(dtype),
            per_day=Int64(1),
            day=Int64.min,
            moved=0,
        )

    def apply(mut self, time: Int64) raises -> Int64:
        if self.offset.months == 0:
            return self.offset.apply(time)
        var day = time // self.per_day
        if day != self.day:
            var start = day * self.per_day
            self.day = day
            self.moved = self.offset.apply(start) - start
        return time + self.moved


def positive_period(period: String) raises:
    var parts = parse_interval(period)
    if (
        parts[0] < 0
        or parts[1] < 0
        or parts[2] < 0
        or (parts[0] == 0 and parts[1] == 0 and parts[2] == 0)
    ):
        raise Error("window duration must be positive: " + period)


def ewm_half_life(half_life: String, index: DataType) raises -> Float64:
    """`half_life` in the units of `index` (days for a Date, its ticks for
    a Datetime). A half-life must be positive and fixed: months vary in
    length."""
    var parts = parse_interval(half_life)
    if parts[0] != 0:
        raise Error(
            "ewm half_life must be a fixed duration (no months): " + half_life
        )
    var nanoseconds = Float64(parts[1]) * 86400e9 + Float64(parts[2])
    if not nanoseconds > 0:
        raise Error("ewm half_life must be positive: " + half_life)
    if index.is_date():
        return nanoseconds / 86400e9
    return nanoseconds * Float64(index.per_second()) / 1e9


def closed_sides(closed: String) raises -> Tuple[Bool, Bool]:
    if closed not in ["left", "right", "both", "none"]:
        raise Error("closed must be left, right, both or none")
    return (
        closed == "left" or closed == "both",
        closed == "right" or closed == "both",
    )


def negate_period(period: String) -> String:
    return (
        String(period[byte=1:]) if (
            period.byte_length() > 0 and period.as_bytes()[0] == 45
        ) else "-"
        + period
    )


def shift_time(
    value: Int64, dtype: DataType, period: String, zone: TimeZone
) raises -> Int64:
    if dtype.is_datetime() and dtype.time_zone() != "":
        return _offset_in(value, dtype, period, zone)
    return _offset(value, dtype, period)


def truncate_time(
    value: Int64, dtype: DataType, every: String, zone: TimeZone
) raises -> Int64:
    if dtype.is_datetime() and dtype.time_zone() != "":
        return relocalize(
            _truncate(to_local(value, dtype, zone), dtype, every),
            value,
            dtype,
            zone,
        )
    return _truncate(value, dtype, every)


def check_time_index(index: Series, groups: List[List[Int]]) raises -> Bool:
    """Raise on a non-temporal or null index; return whether each group's
    rows already appear in index order."""
    if not (index.dtype().is_date() or index.dtype().is_datetime()):
        raise Error(
            "time windows require a Date or Datetime index: " + index.name()
        )
    ref values = index._data[Column[Int64]]
    var ordered = True
    for rows in groups:
        for j in range(len(rows)):
            var row = rows[j]
            if not values._valid(row):
                raise Error("time window index contains nulls: " + index.name())
            if j > 0 and values._get(row) < values._get(rows[j - 1]):
                ordered = False
    return ordered


def sort_time_groups(index: Series, mut groups: List[List[Int]]) raises:
    """Put each group's rows in stable index order (equal times keep row
    order), so unsorted input forms the same windows as sorted input."""
    ref values = index._data[Column[Int64]]
    for g in range(len(groups)):
        ref rows = groups[g]
        var ordered = True
        for j in range(1, len(rows)):
            if values._get(rows[j]) < values._get(rows[j - 1]):
                ordered = False
                break
        if ordered:
            continue
        var order = index.take(rows).arg_sort()
        var sorted = List[Int](capacity=len(rows))
        for k in order:
            sorted.append(rows[k])
        groups[g] = sorted^


def search_time(
    values: Column[Int64], rows: List[Int], value: Int64, after_equal: Bool
) -> Int:
    var lo = 0
    var hi = len(rows)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var x = values._get(rows[mid])
        if x < value or (after_equal and x == value):
            lo = mid + 1
        else:
            hi = mid
    return lo


def rolling_bounds(
    index: Series,
    mut groups: List[List[Int]],
    period: String,
    offset: String,
    closed: String,
) raises -> Tuple[List[Int], List[Int]]:
    """Each row's window as [lower, upper) positions in its group's rows.

    Groups not already in index order are reordered in place first, and the
    positions refer to that order.
    """
    positive_period(period)
    _ = parse_interval(offset)
    var sides = closed_sides(closed)
    if not check_time_index(index, groups):
        sort_time_groups(index, groups)
    var lower = List[Int](length=len(index), fill=0)
    var upper = List[Int](length=len(index), fill=0)
    var dtype = index.dtype()
    var zone = zone_of(dtype)
    ref values = index._data[Column[Int64]]
    var times = values._ptr()
    var default_offset = offset == negate_period(period)
    # A naive index shifts by an interval parsed once; one in a time zone
    # shifts in local time, row by row.
    var naive = (
        not (dtype.is_datetime() and dtype.time_zone() != "") and len(index) > 0
    )
    var shift_start = _Shift(dtype, offset) if naive else _Shift.unused(dtype)
    var shift_end = _Shift.unused(dtype)
    if naive and not default_offset:
        shift_end = _Shift(dtype, period)
    for rows in groups:
        # Sweep each ascending run. Month-end clamping and repeated local
        # hours can move a shifted boundary behind its previous position.
        # A custom offset can reverse the upper boundary as well.
        var lo = 0
        var hi = 0
        var m = len(rows)
        for row in rows:
            var time = times[unsafe_offset=row]
            var start = shift_start.apply(time) if naive else shift_time(
                time, dtype, offset, zone
            )
            # Calendar month subtraction then addition need not round-trip.
            var end = time
            if not default_offset:
                end = shift_end.apply(start) if naive else shift_time(
                    start, dtype, period, zone
                )
            # Times are integers, so an open start (or a closed end) is a
            # strict comparison with the next integer: one test a step.
            var below = start + Int64(0 if sides[0] else 1)
            var until = end + Int64(1 if sides[1] else 0)
            if lo and times[unsafe_offset=rows[lo - 1]] >= below:
                lo = search_time(values, rows, below, False)
            if hi and times[unsafe_offset=rows[hi - 1]] >= until:
                hi = search_time(values, rows, until, False)
            while lo < m and times[unsafe_offset=rows[lo]] < below:
                lo += 1
            hi = max(hi, lo)
            while hi < m and times[unsafe_offset=rows[hi]] < until:
                hi += 1
            lower[row] = lo
            upper[row] = hi
    return (lower^, upper^)


@always_inline
def _first_not_before(
    times: Pointer[Int64, MutAnyOrigin],
    start: Int,
    end: Int,
    keys: Pointer[Int64, MutAnyOrigin],
    count: Int,
    into: Pointer[Int, MutAnyOrigin],
) -> Int:
    """For each of `count` ascending keys, the first position in [start,
    end) whose time is not before it (`end` for none), and the last of
    those positions. Each step either passes a time or answers a key, by
    arithmetic on one comparison: how many times lie between two keys does
    not decide a branch, so uneven gaps cost what even ones do."""
    var at = start
    var k = 0
    while k < count and at < end:
        into[unsafe_offset=k] = at
        var before = Int(times[unsafe_offset=at] < keys[unsafe_offset=k])
        at += before
        k += 1 - before
    for rest in range(k, count):
        into[unsafe_offset=rest] = end
    return at


def _position(
    times: Pointer[Int64, MutAnyOrigin], start: Int, end: Int, key: Int64
) -> Int:
    """The first position in [start, end) whose time is not before `key`."""
    var lo = start
    var hi = end
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if times[unsafe_offset=mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo


struct _BoundsJob(Job):
    """The windows of rows [first, last) (`sorted_range_bounds`), or, with
    no output yet, whether their times ascend within each partition."""

    var index: Series
    var starts: ArcPointer[List[Int]]
    var period: String
    # What an open start adds to a window's start, and a closed end to its
    # end: times are integers, so either is a strict comparison with the
    # next integer, one test a step.
    var open_start: Int64
    var closed_end: Int64
    var first: Int
    var last: Int
    var ascending: Bool
    # Addresses of the rows' bounds; 0 for the check.
    var begins: Int
    var ends: Int

    def __init__(
        out self,
        index: Series,
        starts: ArcPointer[List[Int]],
        period: String,
        open_start: Int64,
        closed_end: Int64,
        first: Int,
        last: Int,
    ):
        self.index = index.copy()
        self.starts = starts.copy()
        self.period = period
        self.open_start = open_start
        self.closed_end = closed_end
        self.first = first
        self.last = last
        self.ascending = True
        self.begins = 0
        self.ends = 0

    def run(mut self) raises:
        ref starts = self.starts[]
        # The partition of the first row: the last that starts by it.
        var p = 0
        var after = len(starts) - 1
        while after - p > 1:
            var mid = p + (after - p) // 2
            if starts[mid] <= self.first:
                p = mid
            else:
                after = mid
        var dtype = self.index.dtype()
        # A naive index shifts by an interval parsed once; one in a time
        # zone shifts in local time, row by row.
        var naive = not (dtype.is_datetime() and dtype.time_zone() != "")
        var offset = negate_period(self.period)
        var shift = _Shift(dtype, offset) if naive else _Shift.unused(dtype)
        var zone = zone_of(dtype)
        var keys = List[Int64]()
        if self.begins != 0:
            keys.resize(min(STANDARD_VECTOR_SIZE, self.last - self.first), 0)
        var row = self.first
        while row < self.last:
            var end = starts[p + 1]
            var stop = min(end, self.last)
            if row < stop:
                if self.begins == 0:
                    self._check(starts[p], row, stop)
                    if not self.ascending:
                        return
                else:
                    self._sweep(
                        starts[p],
                        end,
                        row,
                        stop,
                        shift,
                        naive,
                        offset,
                        zone,
                        keys,
                    )
            row = max(row, stop)
            p += 1

    def _check(mut self, start: Int, first: Int, last: Int):
        var times = self.index._data[Column[Int64]]._ptr()
        for row in range(max(first, start + 1), last):
            if times[unsafe_offset=row] < times[unsafe_offset=row - 1]:
                self.ascending = False
                return

    def _sweep(
        self,
        start: Int,
        end: Int,
        first: Int,
        last: Int,
        mut shift: _Shift,
        naive: Bool,
        offset: String,
        zone: TimeZone,
        mut keys: List[Int64],
    ) raises:
        """The windows of rows [first, last) of the partition [start, end).
        End keys ascend. Calendar start keys may move backwards."""
        ref values = self.index._data[Column[Int64]]
        var times = values._ptr()
        var dtype = self.index.dtype()
        var begins = Pointer[Int, MutAnyOrigin](unsafe_from_address=self.begins)
        var ends = Pointer[Int, MutAnyOrigin](unsafe_from_address=self.ends)
        var key = keys.unsafe_ptr()
        var lower = -1
        var upper = -1
        var at = first
        while at < last:
            var count = min(STANDARD_VECTOR_SIZE, last - at)
            for k in range(count):
                var time = times[unsafe_offset=at + k]
                key[unsafe_offset=k] = self.open_start + (
                    shift.apply(time) if naive else shift_time(
                        time, dtype, offset, zone
                    )
                )
            # The first key can reverse across a vector boundary. Within
            # a vector keep the linear sweep for each ascending run.
            if lower < 0 or (
                lower > start and times[unsafe_offset=lower - 1] >= key[]
            ):
                lower = _position(times, start, end, key[])
            var run = 0
            if not naive or shift.offset.months:
                for k in range(1, count):
                    if key[unsafe_offset=k] < key[unsafe_offset=k - 1]:
                        _ = _first_not_before(
                            times,
                            lower,
                            end,
                            key.unsafe_offset(run),
                            k - run,
                            begins.unsafe_offset(at + run),
                        )
                        run = k
                        lower = _position(
                            times, start, end, key[unsafe_offset=k]
                        )
            lower = _first_not_before(
                times,
                lower,
                end,
                key.unsafe_offset(run),
                count - run,
                begins.unsafe_offset(at + run),
            )
            for k in range(count):
                key[unsafe_offset=k] = (
                    times[unsafe_offset=at + k] + self.closed_end
                )
            if upper < 0:
                upper = _position(times, start, end, key[])
            upper = _first_not_before(
                times, upper, end, key, count, ends.unsafe_offset(at)
            )
            for k in range(at, at + count):
                ends[unsafe_offset=k] = max(
                    ends[unsafe_offset=k], begins[unsafe_offset=k]
                )
            at += count


def sorted_range_bounds(
    index: Series, starts: List[Int], period: String, closed: String
) raises -> Optional[Tuple[List[Int], List[Int]]]:
    """Each row's window (the `period` before its time) as [begin, end) row
    positions when the partitions are the row ranges at `starts` and each
    range's times already ascend without nulls: the rows are then used where
    they are, with no layout into time order and back. None otherwise (the
    caller lays the rows out and uses `rolling_bounds`)."""
    if not (index.dtype().is_date() or index.dtype().is_datetime()):
        return None
    if index._data[Column[Int64]].null_count() > 0:
        return None
    positive_period(period)
    var sides = closed_sides(closed)
    var n = len(index)
    # Each job locates its own first bound, even across clock changes.
    var workers = worker_count(n)
    var rows = partitions(n, workers, 1)
    var shared = ArcPointer(starts.copy())
    var jobs = List[_BoundsJob](capacity=workers)
    for w in range(workers):
        jobs.append(
            _BoundsJob(
                index,
                shared,
                period,
                Int64(0 if sides[0] else 1),
                Int64(1 if sides[1] else 0),
                rows[w],
                rows[w + 1],
            )
        )
    run_jobs(jobs)
    for w in range(workers):
        if not jobs[w].ascending:
            return None
    var begins = List[Int](unsafe_uninit_length=n)
    var ends = List[Int](unsafe_uninit_length=n)
    for w in range(workers):
        jobs[w].begins = Int(begins.unsafe_ptr())
        jobs[w].ends = Int(ends.unsafe_ptr())
    run_jobs(jobs)
    return (begins^, ends^)
