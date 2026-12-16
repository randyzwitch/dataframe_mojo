"""Histogram counts: how many values fall in each bin, empty bins included.

The column is read in blocks, each converted to Float64 on its own, so the
memory used beside it does not grow with its length. Equal-width bins take
one pass for the range and one to count; given edges take the second alone.
Workers each count into their own bins, added up at the end.
"""
from std.math import isfinite, isnan
from dataframe.dtype import DataType
from dataframe.parallel import Job, run_jobs, worker_count
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.storage.nested import StructColumn

# Rows converted to Float64 at a time: 512 KiB.
comptime _BLOCK = 65536
comptime _LANES = 8


@no_inline
def _rounded_product(a: Float64, b: Float64) -> Float64:
    """`a * b` rounded to Float64. Never inlined, so that it is not fused
    with a following add into one operation that rounds once: that can leave
    an edge just below a value equal to it, which then counts one bin up."""
    return a * b


def _uniform_edges(
    low: Float64, high: Float64, bin_count: Int
) -> List[Float64]:
    """`bin_count` equal-width bins from `low` to `high`, the smallest and
    the largest finite value (`low > high` when there is none). One distinct
    value gets a unit-wide range around it, and no value the range [0, 1].
    The last edge is the largest value itself, so rounding in the width
    never leaves it out. Edges never decrease, but over a range of few
    representable values neighbours can be equal: the bins between them are
    empty."""
    var offset: Float64
    var upper: Float64
    if low > high:
        offset = 0
        upper = 1
    elif low == high:
        offset = low - 0.5
        upper = high + 0.5
    else:
        offset = low
        upper = high
    # The range of two finite values can exceed the largest Float64; that of
    # their halves cannot.
    var half = not isfinite(upper - offset)
    var start = offset / 2 if half else offset
    var width = ((upper / 2 if half else upper) - start) / Float64(bin_count)
    var edges = List[Float64](capacity=bin_count + 1)
    for k in range(bin_count):
        var edge = _rounded_product(Float64(k), width) + start
        edges.append(edge * 2 if half else edge)
    edges.append(upper)
    return edges^


def _bin_of(edges: List[Float64], value: Float64) -> Int:
    """The bin holding `value`, or -1 outside the edges: the first bin is
    closed at both ends, the others at the right only."""
    var bins = len(edges) - 1
    if isnan(value) or value < edges[0] or value > edges[bins]:
        return -1
    # The first edge at or above the value closes its bin.
    var lo = 1
    var hi = bins
    while lo < hi:
        var mid = (lo + hi) // 2
        if edges[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def _pieces(input: Series, jobs: Int) raises -> List[List[Series]]:
    """The rows of `input`, in blocks that each lie in one chunk, dealt out
    to `jobs` lists. Blocks are views: nothing is copied."""
    var result = List[List[Series]](length=jobs, fill=List[Series]())
    var next = 0
    for chunk in input.chunks():
        for start in range(0, len(chunk), _BLOCK):
            result[next % jobs].append(
                chunk.slice(start, min(_BLOCK, len(chunk) - start))
            )
            next += 1
    return result^


struct _BoundsJob(Job):
    """The smallest and largest finite values of some blocks."""

    var blocks: List[Series]
    var low: Float64
    var high: Float64

    def __init__(out self, var blocks: List[Series]):
        self.blocks = blocks^
        self.low = Float64.max
        self.high = Float64.min

    def run(mut self) raises:
        for block in self.blocks:
            var floats = block.cast(DataType.FLOAT64)
            self._read(floats._data[Column[Float64]])

    def _read(mut self, values: Column[Float64]):
        var n = len(values)
        var i = 0
        if values.null_count() == 0:
            var at = values._ptr()
            var lows = SIMD[DType.float64, _LANES](Float64.max)
            var highs = SIMD[DType.float64, _LANES](Float64.min)
            while i + _LANES <= n:
                var lanes = at.unsafe_load[width=_LANES](i)
                # False for NaN and the infinities.
                var finite = abs(lanes).le(Float64.max_finite)
                lows = min(lows, finite.select(lanes, lows))
                highs = max(highs, finite.select(lanes, highs))
                i += _LANES
            self.low = min(self.low, lows.reduce_min())
            self.high = max(self.high, highs.reduce_max())
        while i < n:
            if values._valid(i):
                var value = values._get(i)
                if isfinite(value):
                    self.low = min(self.low, value)
                    self.high = max(self.high, value)
            i += 1


struct _CountJob(Job):
    """How many values of some blocks fall in each bin."""

    var blocks: List[Series]
    var edges: List[Float64]
    var counts: List[UInt64]
    # Bins per unit of value when the bins are equally wide, else 0.
    var per_unit: Float64

    def __init__(
        out self,
        var blocks: List[Series],
        edges: List[Float64],
        per_unit: Float64,
    ):
        self.blocks = blocks^
        self.edges = edges.copy()
        self.counts = List[UInt64](length=len(edges) - 1, fill=0)
        self.per_unit = per_unit

    def run(mut self) raises:
        for block in self.blocks:
            var floats = block.cast(DataType.FLOAT64)
            ref values = floats._data[Column[Float64]]
            if values.null_count() == 0:
                self._read[False](values)
            else:
                self._read[True](values)

    def _read[nulls: Bool](mut self, values: Column[Float64]):
        for i in range(len(values)):
            comptime if nulls:
                if not values._valid(i):
                    continue
            var value = values._get(i)
            var bin = _uniform_bin_of(
                self.edges, value, self.per_unit
            ) if self.per_unit > 0 else _bin_of(self.edges, value)
            if bin >= 0:
                self.counts[bin] += 1


def _uniform_bin_of(
    edges: List[Float64], value: Float64, per_unit: Float64
) -> Int:
    """`_bin_of` for equal-width bins. The value's distance from the first
    edge gives its bin up to rounding; the edges decide between that bin and
    its neighbours. Where edges round together it may be further off, and
    the search finds it."""
    var bins = len(edges) - 1
    if not (value >= edges[0] and value <= edges[bins]):
        return -1
    var bin = min(Int((value - edges[0]) * per_unit), bins - 1)
    if bin > 0 and value <= edges[bin]:
        bin -= 1
    elif value > edges[bin + 1]:
        bin += 1
    if value <= edges[bin + 1] and (bin == 0 or value > edges[bin]):
        return bin
    return _bin_of(edges, value)


def _bins_per_unit(edges: List[Float64]) -> Float64:
    """What `_uniform_bin_of` multiplies by, or 0 when the range is too wide
    or too narrow for it."""
    var bins = len(edges) - 1
    var result = Float64(bins) / (edges[bins] - edges[0])
    return result if isfinite(result) else Float64(0)


def output_counts(counts: List[UInt64]) raises -> List[UInt32]:
    """The counts as the result's UInt32. A count that does not fit raises."""
    var result = List[UInt32](capacity=len(counts))
    for count in counts:
        if count > UInt64(UInt32.max):
            raise Error(
                "hist: a bin holds "
                + String(count)
                + " values, more than its UInt32 count can"
            )
        result.append(UInt32(count))
    return result^


def histogram(
    input: Series,
    bins: List[Float64],
    explicit: Bool,
    bin_count: Int,
    include_breakpoint: Bool,
) raises -> Series:
    """Counts per bin as UInt32, with the bins' upper edges as a
    `breakpoint` Float64 field when `include_breakpoint`. With `explicit`,
    `bins` are edges, which must increase; fewer than two give no bins.
    Otherwise `bin_count` equal-width bins span the finite values. Nulls,
    NaN and values outside the edges are not counted."""
    var edges = List[Float64]()
    var per_unit = Float64(0)
    var jobs = worker_count(len(input))
    if explicit:
        for i in range(1, len(bins)):
            if not bins[i] > bins[i - 1]:
                raise Error("hist bins must increase monotonically")
        if len(bins) > 1:
            edges = bins.copy()
    elif bin_count < 0:
        raise Error("hist bin_count must be nonnegative")
    elif bin_count > 0:
        var bounds = List[_BoundsJob](capacity=jobs)
        for blocks in _pieces(input, jobs):
            bounds.append(_BoundsJob(blocks.copy()))
        run_jobs(bounds)
        var low = Float64.max
        var high = Float64.min
        for j in range(len(bounds)):
            low = min(low, bounds[j].low)
            high = max(high, bounds[j].high)
        # Adding zero makes a negative zero positive, whichever was read last.
        edges = _uniform_edges(low + 0.0, high + 0.0, bin_count)
        per_unit = _bins_per_unit(edges)
    var count = max(len(edges) - 1, 0)
    var totals = List[UInt64](length=count, fill=0)
    if count > 0:
        # Every worker has counts of its own for all the bins: no more of
        # them than rows.
        jobs = min(jobs, max(1, len(input) // count))
        var counting = List[_CountJob](capacity=jobs)
        for blocks in _pieces(input, jobs):
            counting.append(_CountJob(blocks.copy(), edges, per_unit))
        run_jobs(counting)
        for j in range(len(counting)):
            for k in range(count):
                totals[k] += counting[j].counts[k]
    var counted = Series("count", Column[UInt32](output_counts(totals)))
    if not include_breakpoint:
        return counted^
    var upper = List[Float64](capacity=count)
    for k in range(count):
        upper.append(edges[k + 1])
    var breakpoints = Series("breakpoint", Column[Float64](upper^))
    return Series("", StructColumn([breakpoints^, counted^]))
