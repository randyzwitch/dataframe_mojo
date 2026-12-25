"""Skewness, kurtosis, correlation and covariance of sliding frames.

Central moments cannot be taken out of a running state without losing
precision (subtracting a value's contribution cancels digits), so frames
are kept as a queue of two stacks instead. Values entering the frame are
added to one running state (the back). When the oldest value must leave
and the front stack is empty, the back's values are replayed newest first,
pushing the running state after each, so the front's top holds the
moments of every value it covers and popping it drops the oldest. A
frame's moments are then the back's state merged with the front's top;
every value is added once and replayed at most once, so a frame costs a
constant amount of work on average whatever its size.
"""
from std.collections import Optional
from std.math import isfinite, sqrt

from dataframe.aggregation.scalar_states import CoMomentState, MomentState
from dataframe.dtype import DataType
from dataframe.series import Series
from dataframe.storage.column import Column


struct _MomentQueue(Movable):
    """The two stacks over frame [start, end) of one column. NaN and
    infinity enter as 0.0 so the other states stay finite; they are
    counted, and a frame holding any is NaN."""

    var front: List[MomentState]
    var back: List[Float64]
    var agg_back: MomentState
    var non_finite: Int
    var start: Int
    var end: Int

    def __init__(out self):
        self.front = List[MomentState]()
        self.back = List[Float64]()
        self.agg_back = MomentState()
        self.non_finite = 0
        self.start = 0
        self.end = 0

    def reset(mut self, at: Int):
        self.front.clear()
        self.back.clear()
        self.agg_back = MomentState()
        self.non_finite = 0
        self.start = at
        self.end = at

    def push(mut self, value: Float64):
        var x = value
        if not isfinite(value):
            x = 0
            self.non_finite += 1
        self.back.append(x)
        self.agg_back.add(x)

    def pop(mut self, value: Float64):
        if len(self.front) == 0:
            var agg = MomentState()
            while len(self.back) > 0:
                agg.add(self.back.pop())
                self.front.append(agg.copy())
            self.agg_back = MomentState()
        _ = self.front.pop()
        if not isfinite(value):
            self.non_finite -= 1

    def moments(self) -> MomentState:
        var state = self.agg_back.copy()
        if len(self.front) > 0:
            state.merge(self.front[len(self.front) - 1])
        return state^


def _standardized(
    state: MomentState, kurtosis: Bool, fisher: Bool, bias: Bool
) -> Optional[Float64]:
    """Skewness or kurtosis of the moments, null where it is undefined
    (no values, or too few for the sample-size correction). A variance no
    larger than the rounding error of the mean means the values are equal
    up to rounding, and the ratio is NaN rather than amplified noise."""
    var n = Float64(state.count)
    if state.count == 0:
        return None
    if not bias and state.count <= Int64(3 if kurtosis else 2):
        return None
    var m2 = state.m2 / n
    var rounding = 2.220446049250313e-16 * state.mean
    var flat = m2 <= rounding * rounding
    var nan = Float64(0) / Float64(0)
    if not kurtosis:
        var g1 = nan if flat else (state.m3 / n) / (m2 * sqrt(m2))
        if bias:
            return g1
        return g1 * sqrt(n * (n - 1)) / (n - 2)
    var g2 = nan if flat else (state.m4 / n) / (m2 * m2)
    if not bias:
        g2 = (n - 1) / (n - 2) * (
            (n + 1) / (n - 3) * g2 - 3 * (n - 1) / (n - 3)
        ) + 3
    return g2 - 3 if fisher else g2


def moment_frames(
    input: Series,
    begins: List[Int],
    ends: List[Int],
    needed: Int,
    kurtosis: Bool,
    fisher: Bool,
    bias: Bool,
) raises -> Series:
    """The skewness (or kurtosis) of each row's frame [begins, ends) of
    `input`, as Float64. Frames that move forward reuse the queue; one
    that starts before the last frame, or past its end, starts over (a
    new partition). Fewer than `needed` valid values give null."""
    var floats = input.cast(DataType.FLOAT64)
    ref column = floats._data[Column[Float64]]
    var values = column._ptr()
    var n = len(begins)
    var out = List[Float64](unsafe_uninit_length=n)
    var ok = List[Bool](unsafe_uninit_length=n)
    var queue = _MomentQueue()
    for j in range(n):
        var begin = begins[j]
        var end = max(ends[j], begin)
        if begin < queue.start or begin >= queue.end or end < queue.end:
            queue.reset(begin)
        while queue.start < begin:
            if column._valid(queue.start):
                queue.pop(values[unsafe_offset=queue.start])
            queue.start += 1
        while queue.end < end:
            if column._valid(queue.end):
                queue.push(values[unsafe_offset=queue.end])
            queue.end += 1
        var state = queue.moments()
        out[j] = 0
        ok[j] = False
        if Int(state.count) >= needed:
            var value = _standardized(state, kurtosis, fisher, bias)
            if value:
                out[j] = value.value()
                if queue.non_finite > 0:
                    out[j] = Float64(0) / Float64(0)
                ok[j] = True
    return Series("", Column[Float64](out^, ok))


struct _CoMomentQueue(Movable):
    """The two stacks of `_MomentQueue` over (x, y) pairs: co-moments
    cannot drop a pair without cancellation either."""

    var front: List[CoMomentState]
    var back_x: List[Float64]
    var back_y: List[Float64]
    var agg_back: CoMomentState
    var non_finite: Int
    var start: Int
    var end: Int

    def __init__(out self):
        self.front = List[CoMomentState]()
        self.back_x = List[Float64]()
        self.back_y = List[Float64]()
        self.agg_back = CoMomentState()
        self.non_finite = 0
        self.start = 0
        self.end = 0

    def reset(mut self, at: Int):
        self.front.clear()
        self.back_x.clear()
        self.back_y.clear()
        self.agg_back = CoMomentState()
        self.non_finite = 0
        self.start = at
        self.end = at

    def push(mut self, x: Float64, y: Float64):
        var a = x
        var b = y
        if not isfinite(x) or not isfinite(y):
            a = 0
            b = 0
            self.non_finite += 1
        self.back_x.append(a)
        self.back_y.append(b)
        self.agg_back.add(a, b)

    def pop(mut self, x: Float64, y: Float64):
        if len(self.front) == 0:
            var agg = CoMomentState()
            while len(self.back_x) > 0:
                var b = self.back_y.pop()
                agg.add(self.back_x.pop(), b)
                self.front.append(agg.copy())
            self.agg_back = CoMomentState()
        _ = self.front.pop()
        if not isfinite(x) or not isfinite(y):
            self.non_finite -= 1

    def moments(self) -> CoMomentState:
        var state = self.agg_back.copy()
        if len(self.front) > 0:
            state.merge(self.front[len(self.front) - 1])
        return state^


def _integer_comoment_frames(
    x: Column[Int32],
    y: Column[Int32],
    begins: List[Int],
    ends: List[Int],
    needed: Int,
    correlation: Bool,
    ddof: Int,
) raises -> Series:
    """Exact moving sums for pairs of Int32 columns.

    With fewer than 2**31 rows, a sum of products has magnitude below
    2**93. Both terms of n * sum(x*y) - sum(x) * sum(y) fit in Int128,
    including the subtraction. Removing rows is exact, so this path
    needs no queue and no floating point update of a large running mean.
    """
    var n = len(begins)
    var values = List[Float64](length=n, fill=0)
    var valid = List[Bool](length=n, fill=False)
    var count = Int128(0)
    var sx = Int128(0)
    var sy = Int128(0)
    var xy = Int128(0)
    var xx = Int128(0)
    var yy = Int128(0)
    var first = 0
    var last = 0
    for j in range(n):
        var left = begins[j]
        var right = max(left, ends[j])
        if left < first or left >= last or right < last:
            first = left
            last = left
            count = 0
            sx = 0
            sy = 0
            xy = 0
            xx = 0
            yy = 0
        comptime for side in range(2):
            comptime remove = side == 0
            comptime sign = Int128(-1 if remove else 1)
            for i in range(
                first if remove else last, left if remove else right
            ):
                if x._valid(i) and y._valid(i):
                    var a = Int128(x._get(i))
                    var b = Int128(y._get(i))
                    count += sign
                    sx += sign * a
                    sy += sign * b
                    xy += sign * a * b
                    if correlation:
                        xx += sign * a * a
                        yy += sign * b * b
        first = left
        last = right
        if count < Int128(needed) or count < Int128(2 if correlation else 1):
            continue
        valid[j] = True
        var numerator = count * xy - sx * sy
        if correlation:
            var vx = count * xx - sx * sx
            var vy = count * yy - sy * sy
            values[j] = Float64(numerator) / sqrt(Float64(vx) * Float64(vy))
        else:
            var denominator = count * (count - Int128(ddof))
            values[j] = Float64(numerator) / Float64(denominator)
    return Series("", Column[Float64](values^, valid))


def comoment_frames(
    x: Series,
    y: Series,
    begins: List[Int],
    ends: List[Int],
    needed: Int,
    correlation: Bool,
    ddof: Int,
) raises -> Series:
    """The correlation (or covariance) of the (x, y) pairs in each row's
    frame [begins, ends), as Float64, skipping pairs with a null side.
    Fewer than `needed` pairs, or none, give null; a correlation also
    needs two pairs. A covariance divides the co-moment by pairs - ddof
    whatever its sign (zero over zero is NaN). A frame holding NaN or
    infinity is NaN."""
    # The two sides are fields of one struct, and each keeps its own chunks.
    if (
        x.dtype() == DataType.INT32
        and y.dtype() == DataType.INT32
        and len(x) <= Int(Int32.max)
    ):
        var xi = x.rechunk()
        var yi = y.rechunk()
        return _integer_comoment_frames(
            xi._data[Column[Int32]],
            yi._data[Column[Int32]],
            begins,
            ends,
            needed,
            correlation,
            ddof,
        )
    var xf = x.rechunk().cast(DataType.FLOAT64)
    var yf = y.rechunk().cast(DataType.FLOAT64)
    ref xc = xf._data[Column[Float64]]
    ref yc = yf._data[Column[Float64]]
    var xs = xc._ptr()
    var ys = yc._ptr()
    var n = len(begins)
    var out = List[Float64](unsafe_uninit_length=n)
    var ok = List[Bool](unsafe_uninit_length=n)
    var queue = _CoMomentQueue()
    for j in range(n):
        var begin = begins[j]
        var end = max(ends[j], begin)
        if begin < queue.start or begin >= queue.end or end < queue.end:
            queue.reset(begin)
        while queue.start < begin:
            var k = queue.start
            if xc._valid(k) and yc._valid(k):
                queue.pop(xs[unsafe_offset=k], ys[unsafe_offset=k])
            queue.start += 1
        while queue.end < end:
            var k = queue.end
            if xc._valid(k) and yc._valid(k):
                queue.push(xs[unsafe_offset=k], ys[unsafe_offset=k])
            queue.end += 1
        var state = queue.moments()
        var count = Int(state.count)
        out[j] = 0
        ok[j] = (
            count >= needed and count > 0 and (not correlation or count >= 2)
        )
        if not ok[j]:
            continue
        if queue.non_finite > 0:
            out[j] = Float64(0) / Float64(0)
        elif correlation:
            out[j] = state.correlation()
        else:
            out[j] = state.covariance_over(Float64(count - ddof))
    return Series("", Column[Float64](out^, ok))
