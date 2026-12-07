"""A mergeable sketch of a distribution for approximate quantiles (a
t-digest).

The sketch summarizes values as centroids, each a mean and a weight (the
values it stands for), kept in order of their means. Centroids near the
middle of the distribution may hold many values and those near either end
only a few, so the tails stay sharp. The size rule is a scale function
k(q) = (d / pi) * (asin(2q - 1) + pi / 2) over the rank fraction q, with
compression d: neighbouring values join one centroid only while the
centroid covers at most one unit of k. Since dk/dq = d / (pi * sqrt(q(1 -
q))), a centroid around rank fraction q covers at most
pi * sqrt(q(1 - q)) / d of the values, which bounds the rank error of a
quantile read inside it: at most 1.6% of the count at the median for
d = 100, and less toward the ends.

New values wait in a buffer and are folded in, sorted, once it holds
`_BUFFER` values or a quantile is read. Two sketches merge by folding one's
centroids and buffer into the other, so per-worker sketches combine into
the sketch of all their values. A sketch holds at most about 2d centroids
plus its buffer, whatever the number of values.
"""
from std.ffi import external_call

comptime pi: Float64 = 3.141592653589793


@always_inline
def asin(x: Float64) -> Float64:
    return external_call["asin", Float64](x)


@always_inline
def sin(x: Float64) -> Float64:
    return external_call["sin", Float64](x)


comptime COMPRESSION: Float64 = 100.0
comptime _BUFFER = 800


def _merge_sorted(
    a_means: List[Float64],
    a_weights: List[Float64],
    b_means: List[Float64],
    b_weights: List[Float64],
) -> Tuple[List[Float64], List[Float64]]:
    """Two mean-ordered centroid lists as one, in mean order."""
    var means = List[Float64](capacity=len(a_means) + len(b_means))
    var weights = List[Float64](capacity=len(a_means) + len(b_means))
    var i = 0
    var j = 0
    while i < len(a_means) or j < len(b_means):
        if j >= len(b_means) or (i < len(a_means) and a_means[i] <= b_means[j]):
            means.append(a_means[i])
            weights.append(a_weights[i])
            i += 1
        else:
            means.append(b_means[j])
            weights.append(b_weights[j])
            j += 1
    return (means^, weights^)


@always_inline
def _location(q: Float64) -> Float64:
    """The scale function k(q)."""
    return COMPRESSION * (asin(2.0 * q - 1.0) + pi / 2) / pi


@always_inline
def _fraction(k: Float64) -> Float64:
    """The rank fraction q at which k(q) = k (k capped at the compression)."""
    return (sin(min(k, COMPRESSION) * pi / COMPRESSION - pi / 2) + 1) / 2


struct TDigest(Copyable, Movable):
    var means: List[Float64]
    var weights: List[Float64]
    var total: Float64
    var buffer: List[Float64]
    var low: Float64
    var high: Float64

    def __init__(out self):
        self.means = List[Float64]()
        self.weights = List[Float64]()
        self.total = 0
        self.buffer = List[Float64]()
        self.low = Float64(1) / Float64(0)
        self.high = -Float64(1) / Float64(0)

    def count(self) -> Float64:
        return self.total + Float64(len(self.buffer))

    def add(mut self, value: Float64):
        """One value; NaN is skipped."""
        if value != value:
            return
        self.buffer.append(value)
        self.low = min(self.low, value)
        self.high = max(self.high, value)
        if len(self.buffer) >= _BUFFER:
            self.process()

    def merge(mut self, other: Self):
        """Fold in another sketch's values."""
        if other.count() == 0:
            return
        self.low = min(self.low, other.low)
        self.high = max(self.high, other.high)
        self.buffer.extend(other.buffer.copy())
        sort(self.buffer)
        var merged = _merge_sorted(
            self.means, self.weights, other.means, other.weights
        )
        self._fold(merged[0], merged[1])

    def process(mut self):
        """Fold the buffered values into the centroids."""
        if len(self.buffer) == 0:
            return
        sort(self.buffer)
        var means = self.means.copy()
        var weights = self.weights.copy()
        self._fold(means, weights)

    def _fold(mut self, means: List[Float64], weights: List[Float64]):
        """Rebuild the centroids from mean-ordered `means`/`weights` and the
        sorted buffer, joining neighbours while the scale rule allows."""
        var ones = List[Float64](length=len(self.buffer), fill=1)
        var all = _merge_sorted(means, weights, self.buffer, ones)
        self.buffer = List[Float64]()
        ref all_means = all[0]
        ref all_weights = all[1]
        var total = Float64(0)
        for w in all_weights:
            total += w
        self.total = total
        self.means = List[Float64]()
        self.weights = List[Float64]()
        if len(all_means) == 0:
            return
        var mean = all_means[0]
        var weight = all_weights[0]
        var so_far = weight
        var limit = total * _fraction(1.0)
        for i in range(1, len(all_means)):
            var w = all_weights[i]
            if so_far + w <= limit:
                # Joins the current centroid: a running weighted mean.
                weight += w
                mean += (all_means[i] - mean) * w / weight
                so_far += w
            else:
                self.means.append(mean)
                self.weights.append(weight)
                var k = _location(so_far / total)
                limit = total * _fraction(k + 1.0)
                mean = all_means[i]
                weight = w
                so_far += w
        self.means.append(mean)
        self.weights.append(weight)

    def quantile(mut self, q: Float64) -> Float64:
        """The value at rank fraction q, interpolated between centroid
        means (and the extremes at either end); NaN when empty."""
        self.process()
        var n = len(self.means)
        if n == 0:
            return Float64(0) / Float64(0)
        if n == 1:
            return self.means[0]
        var index = q * self.total
        var first = self.weights[0]
        if index <= first / 2:
            return self.low + 2 * index / first * (self.means[0] - self.low)
        # A centroid's mean sits at the middle of its weight.
        var before = first / 2
        for i in range(1, n):
            var at = before + (self.weights[i - 1] + self.weights[i]) / 2
            if index <= at:
                var share = (index - before) / (at - before)
                return self.means[i - 1] + share * (
                    self.means[i] - self.means[i - 1]
                )
            before = at
        var last = self.weights[n - 1]
        var tail = (index - (self.total - last / 2)) / (last / 2)
        return self.means[n - 1] + min(tail, 1.0) * (
            self.high - self.means[n - 1]
        )
