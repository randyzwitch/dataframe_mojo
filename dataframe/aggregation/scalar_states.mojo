"""Mergeable reduction states, independent of execution scheduling.

At most Int.max Int64 inputs fit exactly in a signed 128-bit accumulator.
This allows arbitrary partitions and merge trees without intermediate overflow.
"""
from std.collections import Optional
from std.math import isfinite, sqrt

from dataframe.checked import OVERFLOW

comptime WideInt = SIMD[DType.int128, 1]


@fieldwise_init
struct IntSumState(Copyable):
    var total: WideInt
    var count: Int64

    def __init__(out self):
        self.total = 0
        self.count = 0

    def add(mut self, value: Int64):
        self.total += value.cast[DType.int128]()
        self.count += 1

    def add_wide(mut self, value: WideInt):
        """Add a value outside Int64 (UInt64 inputs)."""
        self.total += value
        self.count += 1

    def merge(mut self, other: Self):
        """Combine states for disjoint partitions of one input."""
        self.total += other.total
        self.count += other.count

    def value(self) raises -> Int64:
        if self.total > WideInt(9223372036854775807) or self.total < WideInt(
            -9223372036854775808
        ):
            raise Error("Int64 expression sum" + OVERFLOW)
        return self.total.cast[DType.int64]()


@fieldwise_init
struct FloatSumState(Copyable):
    var total: Float64
    var count: Int64

    def __init__(out self):
        self.total = 0
        self.count = 0

    def add(mut self, value: Float64):
        self.total += value
        self.count += 1

    def merge(mut self, other: Self):
        """Reassociation is allowed; bitwise reproducibility is not promised."""
        self.total += other.total
        self.count += other.count


@fieldwise_init
struct LogicState(Copyable):
    """Kleene any/all over Bool values; merges are order-independent."""

    var saw_true: Bool
    var saw_false: Bool
    var saw_null: Bool

    def __init__(out self):
        self.saw_true = False
        self.saw_false = False
        self.saw_null = False

    def add(mut self, valid: Bool, value: Bool):
        if not valid:
            self.saw_null = True
        elif value:
            self.saw_true = True
        else:
            self.saw_false = True

    def merge(mut self, other: Self):
        self.saw_true = self.saw_true or other.saw_true
        self.saw_false = self.saw_false or other.saw_false
        self.saw_null = self.saw_null or other.saw_null

    def any(self, ignore_nulls: Bool) -> Optional[Bool]:
        if self.saw_true:
            return True
        if not ignore_nulls and self.saw_null:
            return None
        return False

    def all(self, ignore_nulls: Bool) -> Optional[Bool]:
        if self.saw_false:
            return False
        if not ignore_nulls and self.saw_null:
            return None
        return True


# A variance or moment state holds its values times a power of two, so that
# squares and fourth powers of very large or very small inputs neither
# overflow nor vanish. The power is set by the largest magnitude seen, which
# falls in one of seven bands of 400 binary orders each; band 3 holds
# magnitudes from 2^-190 up to 2^210 and its factor is 1, and each band above
# or below it scales by another 2^-400 or 2^400. The largest scaled value is
# then between 2^-190 and 2^210. Two different values near it differ by at
# least 2^-53 of it, so a fourth power stays above 2^-972, and 2^63 rows of
# fourth powers stay below 2^903. Factors are powers of two, so scaling
# rounds nothing that counts beside the largest value.
comptime MOMENT_BAND_ONE: Int64 = 3
comptime _BAND_TOP: Int64 = 6
comptime _BAND_DOWN = Float64(2.0) ** -400
comptime _BAND_UP = Float64(2.0) ** 400
# Magnitudes below this are in a band under MOMENT_BAND_ONE.
comptime MOMENT_ONE_FROM = Float64(2.0) ** -190
# Magnitudes from this up are in a band over MOMENT_BAND_ONE.
comptime MOMENT_ONE_BELOW = Float64(2.0) ** 210


def moment_band(value: Float64) -> Int64:
    """The band a value of this magnitude needs. Zero needs the lowest, and
    so do NaN and infinity: no factor makes them finite."""
    if not isfinite(value):
        return 0
    var size = abs(value)
    if size < MOMENT_ONE_FROM:
        if size >= Float64(2.0) ** -590:
            return 2
        return 1 if size >= Float64(2.0) ** -990 else 0
    if size < MOMENT_ONE_BELOW:
        return MOMENT_BAND_ONE
    if size < Float64(2.0) ** 610:
        return 4
    if size < Float64(2.0) ** 1010:
        return 5
    return _BAND_TOP


def moment_scaled(value: Float64, band: Int64) -> Float64:
    """`value` times the factor of `band`."""
    var scaled = value
    for _ in range(Int(abs(band - MOMENT_BAND_ONE))):
        scaled *= _BAND_DOWN if band > MOMENT_BAND_ONE else _BAND_UP
    return scaled


def moment_unscaled(value: Float64, band: Int64, power: Int) -> Float64:
    """A result of dimension values^power, computed from values scaled for
    `band`, in the units of the values themselves."""
    var result = value
    for _ in range(Int(abs(band - MOMENT_BAND_ONE)) * power):
        result *= _BAND_UP if band > MOMENT_BAND_ONE else _BAND_DOWN
    return result


@always_inline
def squares_trusted(squares: Float64, centre: Float64) -> Bool:
    """Whether a sum of squared deviations from `centre`, computed on the
    values as they are, can be used: nothing overflowed and no square that
    matters vanished. False for NaN, and for a zero sum around a centre too
    small to tell equal values from squares that all vanished; the caller
    then computes again on scaled values (`VarState.add`)."""
    var size = abs(centre)
    if not (size < MOMENT_ONE_BELOW):
        return False
    if squares == 0:
        return size >= MOMENT_ONE_FROM
    return squares >= Float64(2.0) ** -500 and squares <= Float64(2.0) ** 430


struct VarState(Copyable):
    """Welford running moments; `merge` uses Chan's parallel update.

    Merging partitions in any order gives results equal up to rounding.
    `mean` and `m2` are of the values times the factor of `band` (above);
    `variance` and `std` account for it. Every field zero is the empty
    state."""

    var count: Int64
    var mean: Float64
    var m2: Float64
    var band: Int64

    def __init__(out self):
        self.count = 0
        self.mean = 0
        self.m2 = 0
        self.band = 0

    def __init__(
        out self, count: Int64, mean: Float64, m2: Float64, band: Int64
    ):
        self.count = count
        self.mean = mean
        self.m2 = m2
        self.band = band

    def _raise_band(mut self, band: Int64):
        """Bring the state to at least `band`. What this rounds away is too
        small to count beside the value that needs it."""
        while self.band < band:
            self.mean *= _BAND_DOWN
            self.m2 = self.m2 * _BAND_DOWN * _BAND_DOWN
            self.band += 1

    @always_inline
    def add(mut self, value: Float64):
        # Zero is itself at every scale, so it never needs the slow route.
        if (
            self.band == MOMENT_BAND_ONE and abs(value) < MOMENT_ONE_BELOW
        ) or value == 0:
            self._add_scaled(value)
        else:
            self._add_rescaling(value)

    @no_inline
    def _add_rescaling(mut self, value: Float64):
        self._raise_band(moment_band(value))
        self._add_scaled(moment_scaled(value, self.band))

    @always_inline
    def _add_scaled(mut self, value: Float64):
        self.count += 1
        var delta = value - self.mean
        self.mean += delta / Float64(self.count)
        self.m2 += delta * (value - self.mean)

    def merge(mut self, other: Self):
        if other.count == 0:
            return
        if self.count == 0:
            self = other.copy()
            return
        var added = other.copy()
        self._raise_band(added.band)
        added._raise_band(self.band)
        var total = self.count + added.count
        var delta = added.mean - self.mean
        var weight = Float64(added.count) / Float64(total)
        self.mean += delta * weight
        self.m2 += added.m2 + delta * delta * Float64(self.count) * Float64(
            added.count
        ) / Float64(total)
        self.count = total

    def variance(self, ddof: Int) -> Optional[Float64]:
        """Null when fewer than ddof + 1 values were seen."""
        if self.count - Int64(ddof) <= 0:
            return None
        return moment_unscaled(
            self.m2 / Float64(self.count - Int64(ddof)), self.band, 2
        )

    def std(self, ddof: Int) -> Optional[Float64]:
        """The root of `variance`, taken before the scale is undone: it is
        in range whenever the values are, where the variance may not be."""
        if self.count - Int64(ddof) <= 0:
            return None
        return moment_unscaled(
            sqrt(self.m2 / Float64(self.count - Int64(ddof))), self.band, 1
        )


struct MomentState(Copyable):
    """Running central moments up to the fourth, for skew and kurtosis.

    `add` is Terriberry's online update and `merge` Pébay's pairwise
    combination, so partitions merge in any order up to rounding. The mean
    and moments are of the values times the factor of `band` (above), which
    skewness and kurtosis do not depend on.
    """

    var count: Int64
    var mean: Float64
    var m2: Float64
    var m3: Float64
    var m4: Float64
    var band: Int64

    def __init__(out self):
        self.count = 0
        self.mean = 0
        self.m2 = 0
        self.m3 = 0
        self.m4 = 0
        self.band = 0

    def _raise_band(mut self, band: Int64):
        """Bring the state to at least `band`. What this rounds away is too
        small to count beside the value that needs it."""
        while self.band < band:
            self.mean *= _BAND_DOWN
            self.m2 = self.m2 * _BAND_DOWN * _BAND_DOWN
            self.m3 = self.m3 * _BAND_DOWN * _BAND_DOWN * _BAND_DOWN
            self.m4 = (
                self.m4 * _BAND_DOWN * _BAND_DOWN * _BAND_DOWN * _BAND_DOWN
            )
            self.band += 1

    # Mojo lets LLVM fuse a float multiply and add into one FMA, and an
    # inlined copy of this update fuses its many products differently in
    # each caller, so two routes over the same rows rounded apart. One
    # compiled body gives every caller the same rounding.
    @no_inline
    def add(mut self, value: Float64):
        var x = value
        # Zero is itself at every scale.
        if not (
            (self.band == MOMENT_BAND_ONE and abs(x) < MOMENT_ONE_BELOW)
            or x == 0
        ):
            self._raise_band(moment_band(x))
            x = moment_scaled(x, self.band)
        var before = Float64(self.count)
        self.count += 1
        var n = Float64(self.count)
        var delta = x - self.mean
        var delta_n = delta / n
        var delta_n2 = delta_n * delta_n
        var term = delta * delta_n * before
        self.mean += delta_n
        self.m4 += (
            term * delta_n2 * (n * n - 3 * n + 3)
            + 6 * delta_n2 * self.m2
            - 4 * delta_n * self.m3
        )
        self.m3 += term * delta_n * (n - 2) - 3 * delta_n * self.m2
        self.m2 += term

    def merge(mut self, other: Self):
        if other.count == 0:
            return
        if self.count == 0:
            self = other.copy()
            return
        var added = other.copy()
        self._raise_band(added.band)
        added._raise_band(self.band)
        var a = Float64(self.count)
        var b = Float64(added.count)
        var n = a + b
        var delta = added.mean - self.mean
        var delta2 = delta * delta
        var m2 = self.m2 + added.m2 + delta2 * a * b / n
        var m3 = (
            self.m3
            + added.m3
            + delta2 * delta * a * b * (a - b) / (n * n)
            + 3 * delta * (a * added.m2 - b * self.m2) / n
        )
        var m4 = (
            self.m4
            + added.m4
            + delta2 * delta2 * a * b * (a * a - a * b + b * b) / (n * n * n)
            + 6 * delta2 * (a * a * added.m2 + b * b * self.m2) / (n * n)
            + 4 * delta * (a * added.m3 - b * self.m3) / n
        )
        self.mean += delta * b / n
        self.m2 = m2
        self.m3 = m3
        self.m4 = m4
        self.count += added.count

    def skew(self, bias: Bool) -> Optional[Float64]:
        """Sample skewness: null with no values, or with fewer than three
        when bias is corrected; NaN for constant input."""
        if self.count == 0 or (not bias and self.count < 3):
            return None
        var n = Float64(self.count)
        var g1 = sqrt(n) * self.m3 / (self.m2 * sqrt(self.m2))
        if bias:
            return g1
        return g1 * sqrt(n * (n - 1)) / (n - 2)

    def kurtosis(self, fisher: Bool, bias: Bool) -> Optional[Float64]:
        """Sample kurtosis (excess when fisher): null with no values, or with
        fewer than four when bias is corrected; NaN for constant input."""
        if self.count == 0 or (not bias and self.count < 4):
            return None
        var n = Float64(self.count)
        var g2 = n * self.m4 / (self.m2 * self.m2)
        var excess = g2 - 3
        if not bias:
            excess = ((n + 1) * excess + 6) * (n - 1) / ((n - 2) * (n - 3))
        return excess if fisher else excess + 3


# A co-moment state holds its values times a power of two, so that squares of
# very large or very small inputs neither overflow nor vanish. The scale is
# one of three, set by the largest magnitude seen: the factor is 2^682 below
# 2^-340, 1 up to 2^340, and 2^-682 above that, which puts the largest value
# between 2^-392 and 2^342. Two different values near it differ by at least
# 2^-53 of it, so a square stays above 2^-900, and 2^63 rows of squares stay
# below 2^800. Factors are powers of two, so scaling rounds nothing.
comptime _SCALE_TINY: UInt32 = 0
comptime _SCALE_ONE: UInt32 = 1
comptime _SCALE_HUGE: UInt32 = 2
comptime _TINY_BELOW = Float64(2.0) ** -340
comptime _HUGE_ABOVE = Float64(2.0) ** 340
comptime _STEP_DOWN = Float64(2.0) ** -682
comptime _STEP_UP = Float64(2.0) ** 682


def _scale_for(value: Float64) -> UInt32:
    """The scale a value of this magnitude needs; NaN needs none."""
    var size = abs(value)
    if size > _HUGE_ABOVE:
        return _SCALE_HUGE
    return _SCALE_ONE if size >= _TINY_BELOW else _SCALE_TINY


def _scaled(value: Float64, scale: UInt32) -> Float64:
    if scale == _SCALE_ONE:
        return value
    return value * (_STEP_UP if scale == _SCALE_TINY else _STEP_DOWN)


struct CoMomentState(Copyable):
    """Running means, co-moment and second moments of (x, y) pairs, for
    Pearson correlation and covariance; `merge` is the pairwise update.

    The means and moments are of x and y each times its column's scale
    (above). `correlation` and `covariance_over` account for it. Every bit
    zero is the empty state: the group-by table keeps this struct in its
    zeroed rows, `WORDS` words each."""

    comptime WORDS = 7

    var count: Int64
    var mean_x: Float64
    var mean_y: Float64
    var cxy: Float64
    var m2x: Float64
    var m2y: Float64
    var scale_x: UInt32
    var scale_y: UInt32

    def __init__(out self):
        self.count = 0
        self.mean_x = 0
        self.mean_y = 0
        self.cxy = 0
        self.m2x = 0
        self.m2y = 0
        self.scale_x = _SCALE_TINY
        self.scale_y = _SCALE_TINY

    def _raise_scales(mut self, x: UInt32, y: UInt32):
        """Bring each column to at least the given scale. What this rounds
        away is too small to count beside the value that needs it."""
        while self.scale_x < x:
            self.mean_x *= _STEP_DOWN
            self.cxy *= _STEP_DOWN
            self.m2x = self.m2x * _STEP_DOWN * _STEP_DOWN
            self.scale_x += 1
        while self.scale_y < y:
            self.mean_y *= _STEP_DOWN
            self.cxy *= _STEP_DOWN
            self.m2y = self.m2y * _STEP_DOWN * _STEP_DOWN
            self.scale_y += 1

    @always_inline
    def add(mut self, x: Float64, y: Float64):
        if (
            self.scale_x == _SCALE_ONE
            and self.scale_y == _SCALE_ONE
            and abs(x) <= _HUGE_ABOVE
            and abs(y) <= _HUGE_ABOVE
        ):
            self._add_scaled(x, y)
        else:
            self._add_rescaling(x, y)

    @no_inline
    def _add_rescaling(mut self, x: Float64, y: Float64):
        self._raise_scales(_scale_for(x), _scale_for(y))
        self._add_scaled(_scaled(x, self.scale_x), _scaled(y, self.scale_y))

    @always_inline
    def _add_scaled(mut self, x: Float64, y: Float64):
        self.count += 1
        var n = Float64(self.count)
        var dx = x - self.mean_x
        self.mean_x += dx / n
        var dy = y - self.mean_y
        self.mean_y += dy / n
        self.cxy += dx * (y - self.mean_y)
        self.m2x += dx * (x - self.mean_x)
        self.m2y += dy * (y - self.mean_y)

    def merge(mut self, other: Self):
        if other.count == 0:
            return
        if self.count == 0:
            self = other.copy()
            return
        var added = other.copy()
        self._raise_scales(added.scale_x, added.scale_y)
        added._raise_scales(self.scale_x, self.scale_y)
        var a = Float64(self.count)
        var b = Float64(added.count)
        var n = a + b
        var dx = added.mean_x - self.mean_x
        var dy = added.mean_y - self.mean_y
        self.cxy += added.cxy + dx * dy * a * b / n
        self.m2x += added.m2x + dx * dx * a * b / n
        self.m2y += added.m2y + dy * dy * a * b / n
        self.mean_x += dx * b / n
        self.mean_y += dy * b / n
        self.count += added.count

    def correlation(self) -> Float64:
        """Pearson's r; NaN below two pairs or for a constant side."""
        if self.count < 2 or self.m2x == 0 or self.m2y == 0:
            return Float64(0) / Float64(0)
        # One root rounds less than two, but the product of two finite
        # second moments can leave Float64's range.
        var product = self.m2x * self.m2y
        if product >= 1e-290 and product <= 1e290:
            return self.cxy / sqrt(product)
        return self.cxy / sqrt(self.m2x) / sqrt(self.m2y)

    def covariance_over(self, divisor: Float64) -> Float64:
        """The co-moment over `divisor`, of the values before scaling."""
        var value = self.cxy / divisor
        # The factors of x and y are undone together: one may cancel the
        # other, and undoing it alone could overflow.
        var steps = Int(self.scale_x + self.scale_y) - 2
        for _ in range(abs(steps)):
            value *= _STEP_UP if steps > 0 else _STEP_DOWN
        return value

    def covariance(self, ddof: Int) -> Optional[Float64]:
        """Null with no pairs; 0.0 when pairs do not exceed ddof;
        otherwise the co-moment over (pairs - ddof)."""
        if self.count == 0:
            return None
        if self.count <= Int64(ddof):
            return Float64(0)
        return self.covariance_over(Float64(self.count - Int64(ddof)))
