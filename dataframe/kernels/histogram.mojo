"""Histogram counts: how many values fall in each bin, empty bins included."""
from std.math import isnan
from dataframe.dtype import DataType
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.storage.nested import StructColumn


def _floats(input: Series) raises -> Series:
    var series = input.rechunk() if input.is_chunked() else input.copy()
    if series.dtype() != DataType.FLOAT64:
        series = series.cast(DataType.FLOAT64)
    return series^


@no_inline
def _rounded_product(a: Float64, b: Float64) -> Float64:
    """`a * b` rounded to Float64. Never inlined, so that it is not fused
    with a following add into one operation that rounds once: that can leave
    an edge just below a value equal to it, which then counts one bin up."""
    return a * b


def _uniform_edges(values: Column[Float64], bin_count: Int) -> List[Float64]:
    """`bin_count` equal-width bins from the smallest to the largest value.
    One distinct value gets a unit-wide range around it, and no value the
    range [0, 1]. The last edge is the largest value itself, so rounding in
    the width never leaves it out."""
    var low = Float64(0)
    var high = Float64(0)
    var seen = 0
    for i in range(len(values)):
        if not values._valid(i):
            continue
        var value = values._get(i)
        if isnan(value):
            continue
        if seen == 0:
            low = value
            high = value
        else:
            low = min(low, value)
            high = max(high, value)
        seen += 1
    var offset: Float64
    var upper: Float64
    if seen == 0:
        offset = 0
        upper = 1
    elif low == high:
        offset = low - 0.5
        upper = high + 0.5
    else:
        offset = low
        upper = high
    var width = (upper - offset) / Float64(bin_count)
    var edges = List[Float64](capacity=bin_count + 1)
    for k in range(bin_count):
        edges.append(_rounded_product(Float64(k), width) + offset)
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
    Otherwise `bin_count` equal-width bins span the values. Nulls, NaN and values
    outside the edges are not counted."""
    var floats = _floats(input)
    ref values = floats._data[Column[Float64]]
    var edges: List[Float64]
    if explicit:
        for i in range(1, len(bins)):
            if not bins[i] > bins[i - 1]:
                raise Error("hist bins must increase monotonically")
        edges = bins.copy() if len(bins) > 1 else List[Float64]()
    else:
        if bin_count < 0:
            raise Error("hist bin_count must be nonnegative")
        edges = (
            _uniform_edges(values, bin_count) if bin_count
            > 0 else List[Float64]()
        )
    var count = max(len(edges) - 1, 0)
    var counts = List[UInt32](length=count, fill=0)
    if count > 0:
        for i in range(len(values)):
            if not values._valid(i):
                continue
            var bin = _bin_of(edges, values._get(i))
            if bin >= 0:
                counts[bin] += 1
    var counted = Series("count", Column[UInt32](counts^))
    if not include_breakpoint:
        return counted^
    var upper = List[Float64](capacity=count)
    for k in range(count):
        upper.append(edges[k + 1])
    var breakpoints = Series("breakpoint", Column[Float64](upper^))
    return Series("", StructColumn([breakpoints^, counted^]))
