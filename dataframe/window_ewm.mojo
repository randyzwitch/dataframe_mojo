"""Exponentially weighted means, variances, standard deviations and sums.

Each row's result weighs the values up to it by (1 - alpha) for every step
back, so one pass over a partition's rows carries the whole state forward:
a weighted mean and its total weight, and for a variance the weighted
mean squared deviation with the sums of the weights and of their squares
(for the unbiased correction). With `adjust`, the weights are those of an
infinite series cut at the first value (1, 1 - alpha, (1 - alpha)^2, ...,
normalized by their sum); without it, each new value enters with weight
alpha and the earlier ones keep 1 - alpha of theirs. A null row stays null
and, unless nulls are ignored, still ages the earlier values by one step.
A row is null until `min_samples` values have been seen.

A variance or deviation is right wherever it fits the type: a partition
whose values are too large or too small to square is computed in units of
a power of two.

With a time index (`ewm_mean_by`, `ewm_sum_by`), the earlier result decays
by 0.5^(elapsed / half_life) between consecutive rows in time order.
"""
from std.math import abs, sqrt, exp, log, isfinite
from dataframe.storage.column import Column
from .dtype import DataType
from .series import Series


@no_inline
def _product[D: DType](a: Scalar[D], b: Scalar[D]) -> Scalar[D]:
    """`a * b` rounded on its own. Kept out of line so the compiler cannot
    fuse it with a following addition into one multiply-add, which rounds
    once: in Float32 a recurrence that subtracts nearly equal terms would
    then drift from the same steps rounded one by one."""
    return a * b


def _two_to[D: DType](power: Int) -> Scalar[D]:
    """2 to `power`, which must fit the type."""
    var result = Scalar[D](1)
    var factor = Scalar[D](2) if power > 0 else Scalar[D](0.5)
    for _ in range(power if power > 0 else -power):
        result *= factor
    return result


def _unit[
    D: DType
](column: Column[Scalar[D]], first: Int, last: Int) -> Scalar[D]:
    """The power of two that brings the largest finite size among rows
    [first, last) of `column` to between 1/2 and 1 (or as near as a factor
    of the type's range can), or 1 when the squares of sizes like it keep
    their precision as they are (and when there is no such value, or it is
    zero).

    The squares are safe from 2^-400 to 2^500 of Float64's 2^-1022 to
    2^1024, and from 2^-20 to 2^58 of Float32's 2^-126 to 2^128: the room
    left is for the weights that multiply them."""
    comptime T = Scalar[D]
    comptime narrow = D == DType.float32
    var nulls = column.null_count() > 0
    var top = T(0)
    for j in range(first, last):
        if nulls and not column._valid(j):
            continue
        var size = abs(column._get(j))
        if size > top and isfinite(size):
            top = size
    if not top > 0:
        return T(1)
    if top >= _two_to[D](-20 if narrow else -400) and top <= _two_to[D](
        58 if narrow else 500
    ):
        return T(1)
    # The most steps a factor can take and still have its inverse, like
    # itself, among the type's normal numbers.
    var steps = 126 if narrow else 1022
    var unit = T(1)
    while top * unit >= 1 and steps > 0:
        unit *= T(0.5)
        steps -= 1
    while top * unit < T(0.5) and steps > 0:
        unit *= T(2)
        steps -= 1
    return unit


comptime EWM_KIND_MEAN = 0
comptime EWM_KIND_VAR = 1
comptime EWM_KIND_STD = 2
comptime EWM_KIND_SUM = 3
comptime EWM_KINDS = 4


def ewm_kind(name: String) raises -> Int:
    if name == "mean":
        return EWM_KIND_MEAN
    if name == "var":
        return EWM_KIND_VAR
    if name == "std":
        return EWM_KIND_STD
    if name == "sum":
        return EWM_KIND_SUM
    raise Error("unknown exponentially weighted function: " + name)


def ewm_frames(
    input: Series,
    starts: List[Int],
    kind: Int,
    alpha: Float64,
    adjust: Bool,
    bias: Bool,
    min_samples: Int,
    ignore_nulls: Bool,
) raises -> Series:
    """The exponentially weighted `kind` of `input` within each partition
    (row ranges at `starts`). Float32 is computed and returned as Float32,
    other numbers as Float64. Float16 is computed in Float64 and rounded
    once to Float16."""
    if input.dtype() == DataType.FLOAT16:
        return ewm_frames(
            input.cast(DataType.FLOAT64),
            starts,
            kind,
            alpha,
            adjust,
            bias,
            min_samples,
            ignore_nulls,
        ).cast(DataType.FLOAT16)
    if input.dtype() == DataType.FLOAT32:
        var narrow = input.rechunk()
        ref column = narrow._data[Column[Float32]]
        comptime for k in range(EWM_KINDS):
            if kind == k:
                return _ewm[DType.float32, k, False](
                    column,
                    starts,
                    alpha,
                    adjust,
                    bias,
                    min_samples,
                    ignore_nulls,
                    List[Float32](),
                )
        raise Error("unknown exponentially weighted function")
    var floats = input.cast(DataType.FLOAT64).rechunk()
    ref column = floats._data[Column[Float64]]
    comptime for k in range(EWM_KINDS):
        if kind == k:
            return _ewm[DType.float64, k, False](
                column,
                starts,
                alpha,
                adjust,
                bias,
                min_samples,
                ignore_nulls,
                List[Float64](),
            )
    raise Error("unknown exponentially weighted function")


def _ewm[
    D: DType, kind: Int, scaled: Bool
](
    column: Column[Scalar[D]],
    starts: List[Int],
    alpha_: Float64,
    adjust: Bool,
    bias: Bool,
    min_samples: Int,
    ignore_nulls: Bool,
    units: List[Scalar[D]],
) raises -> Series:
    """The kernel of one function, compiled for it: a mean carries no
    state of a variance, and the other way round.

    A variance squares the distance between a value and the mean, and the
    square of a number leaves the type's range long before the number
    does: in Float64, sizes past about 1e154 square to infinity and those
    under about 1e-154 to zero, though the deviation is as large as the
    values are. Multiplying every value by one power of two changes no
    digit of any sum, product or quotient below, only their exponents. So
    the plain kernel (`scaled` false) computes every partition as it
    stands, and at the end of each looks at the state it is left with: a
    sum of squares that is not finite, or a mean too small to square. Only
    then are the partition's values read again for their largest size, and
    partitions that need it are computed once more by the scaled kernel,
    which multiplies each value by its partition's entry in `units` (1
    for a partition to leave alone) and the results back. The plain
    kernel does nothing per row for this."""
    comptime T = Scalar[D]
    comptime spread = kind == EWM_KIND_VAR or kind == EWM_KIND_STD
    var n = len(column)
    var out = List[T](length=n, fill=T(0))
    var ok = List[Bool](length=n, fill=False)
    var alpha = T(alpha_)
    var keep = T(1) - alpha
    # The weight a new value enters with.
    var fresh = T(1) if adjust else alpha
    var needed = max(min_samples, 1)
    var nulls = column.null_count() > 0
    # For the plain kernel: the units of the partitions to compute again
    # (filled in once there is one), and the least size of a mean whose
    # values can be squared as they are (see `_unit`).
    var again = List[T]()
    var smallest = _two_to[D](-20 if D == DType.float32 else -400)
    for p in range(len(starts) - 1):
        # For the scaled kernel: what a value is multiplied by, and a
        # result multiplied back by (the inverse of a power of two is
        # exact).
        var unit = T(1)
        var back = T(1)
        comptime if scaled:
            unit = units[p]
            if unit == T(1):
                continue
            back = T(1) / unit
        var seen = 0
        # The mean is `mean + carry`: its rounding error is carried along, as
        # values large against their spread would lose the spread to it.
        var mean = T(0)
        var carry = T(0)
        var weight = T(0)
        var cov = T(0)
        var weights = T(0)
        var squares = T(0)
        var total = T(0)
        for j in range(starts[p], starts[p + 1]):
            var valid = not nulls or column._valid(j)
            comptime if kind == EWM_KIND_SUM:
                if valid:
                    var x = column._get(j)
                    total = x if seen == 0 else _product[D](total, keep) + x
                    seen += 1
                elif seen > 0 and not ignore_nulls:
                    total *= keep
                if valid and seen >= needed:
                    out[j] = total
                    ok[j] = True
            else:
                if seen == 0 and valid:
                    var x = column._get(j)
                    comptime if scaled:
                        x *= unit
                    seen = 1
                    mean = x
                    weight = T(1)
                    cov = T(0)
                    weights = T(1)
                    squares = T(1)
                else:
                    if valid or not ignore_nulls:
                        comptime if spread:
                            weights *= keep
                            squares *= keep * keep
                        weight *= keep
                    if valid:
                        var x = column._get(j)
                        comptime if scaled:
                            x *= unit
                        seen += 1
                        var grown = weight + fresh
                        var share = fresh / grown
                        var next_mean: T
                        comptime if spread:
                            var apart = (x - mean) - carry
                            var step = share * apart + carry
                            next_mean = mean + step
                            # The last term is 0, or NaN once a value is not
                            # finite: there is no spread around such a mean.
                            cov = weight / grown * (
                                cov + share * apart * apart
                            ) + (next_mean - next_mean)
                            # What rounding left out of the sum, exactly.
                            var added = next_mean - mean
                            carry = (mean - (next_mean - added)) + (
                                step - added
                            )
                            weights += fresh
                            squares += fresh * fresh
                            if not adjust:
                                weights /= grown
                                squares /= grown * grown
                        else:
                            next_mean = mean + _product[D](x - mean, share)
                        mean = next_mean
                        weight = grown if adjust else T(1)
                if not valid or seen < needed:
                    continue
                comptime if spread:
                    var variance = cov
                    if not bias:
                        var numerator = weights * weights
                        var denominator = numerator - squares
                        if not denominator > 0:
                            continue
                        variance = numerator / denominator * cov
                    comptime if kind == EWM_KIND_STD:
                        variance = sqrt(variance)
                        comptime if scaled:
                            variance *= back
                    else:
                        # A variance is in the square of the values' unit,
                        # undone a factor at a time: the square of the
                        # factor may not fit where the variance does.
                        comptime if scaled:
                            variance = variance * back * back
                    out[j] = variance
                else:
                    out[j] = mean
                ok[j] = True
        comptime if spread and not scaled:
            # The mean lies among the values, so it is small whenever all
            # of them are; and a sum of squares that overflowed stays
            # infinite or not a number, as it does after a value that is
            # itself not finite.
            if not isfinite(cov) or not abs(mean) >= smallest:
                var wanted = _unit[D](column, starts[p], starts[p + 1])
                if wanted != T(1):
                    if len(again) == 0:
                        again = List[T](length=len(starts) - 1, fill=T(1))
                    again[p] = wanted
    comptime if spread and not scaled:
        if len(again) > 0:
            var redone = _ewm[D, kind, True](
                column,
                starts,
                alpha_,
                adjust,
                bias,
                min_samples,
                ignore_nulls,
                again,
            )
            ref values = redone._data[Column[T]]
            for p in range(len(starts) - 1):
                if again[p] == T(1):
                    continue
                for j in range(starts[p], starts[p + 1]):
                    if ok[j]:
                        out[j] = values._get(j)
    return Series("", Column[T](out^, ok))


def ewm_by_frames(
    input: Series,
    times: Column[Int64],
    starts: List[Int],
    visit: List[Int],
    half_life: Float64,
    mean: Bool,
) raises -> Series:
    """`ewm_mean_by` (mean) or `ewm_sum_by` of `input`: partition p's rows
    are visited at positions [starts[p], starts[p + 1]) of `visit` (or of
    the rows themselves when `visit` is empty), in time order; `times`
    and `half_life` share a unit. A row whose value or time is null stays
    null and leaves the state as it is. Float32 is computed and returned
    as Float32, other numbers as Float64. Float16 is computed in Float64 and
    rounded once to Float16."""
    if input.dtype() == DataType.FLOAT16:
        return ewm_by_frames(
            input.cast(DataType.FLOAT64),
            times,
            starts,
            visit,
            half_life,
            mean,
        ).cast(DataType.FLOAT16)
    if input.dtype() == DataType.FLOAT32:
        var narrow = input.rechunk()
        return _ewm_by[DType.float32](
            narrow._data[Column[Float32]],
            times,
            starts,
            visit,
            half_life,
            mean,
        )
    var floats = input.cast(DataType.FLOAT64).rechunk()
    return _ewm_by[DType.float64](
        floats._data[Column[Float64]],
        times,
        starts,
        visit,
        half_life,
        mean,
    )


def _ewm_by[
    D: DType
](
    column: Column[Scalar[D]],
    times: Column[Int64],
    starts: List[Int],
    visit: List[Int],
    half_life: Float64,
    mean: Bool,
) raises -> Series:
    comptime T = Scalar[D]
    var n = len(column)
    var out = List[T](length=n, fill=T(0))
    var ok = List[Bool](length=n, fill=False)
    var span = T(half_life)
    var vp = column._ptr()
    var tp = times._ptr()
    var checks = column.null_count() > 0 or times.null_count() > 0
    var reorder = len(visit) > 0
    # Each row's decay from the row before it in time, for all rows at
    # once: the gaps are gathered in one pass and their powers taken a
    # vector at a time (0.5^r as exp(-r ln 2), in Float64, rounded once to
    # the values' type), so the recurrence below only multiplies and adds.
    var decays = List[Float64](length=n, fill=1)
    var dp = decays.unsafe_ptr()
    for p in range(len(starts) - 1):
        var started = False
        var last = Int64(0)
        for k in range(starts[p], starts[p + 1]):
            var j = visit[k] if reorder else k
            if checks and not (column._valid(j) and times._valid(j)):
                continue
            var t = tp[unsafe_offset=j]
            if started:
                dp[unsafe_offset=k] = (T(t - last) / span).cast[DType.float64]()
            else:
                dp[unsafe_offset=k] = 0
                started = True
            last = t
    comptime width = 8
    var scale = -log(Float64(2))
    var k = 0
    while k + width <= n:
        dp.unsafe_store(k, exp(dp.unsafe_load[width=width](k) * scale))
        k += width
    while k < n:
        dp[unsafe_offset=k] = exp(dp[unsafe_offset=k] * scale)
        k += 1
    for p in range(len(starts) - 1):
        var started = False
        var previous = T(0)
        for k in range(starts[p], starts[p + 1]):
            var j = visit[k] if reorder else k
            if checks and not (column._valid(j) and times._valid(j)):
                continue
            var x = vp[unsafe_offset=j]
            if not started:
                previous = x
                started = True
            elif not (mean and x == previous):
                var decay = dp[unsafe_offset=k].cast[D]()
                var gain = T(1) - decay if mean else T(1)
                previous = _product[D](decay, previous) + _product[D](gain, x)
            out[j] = previous
            ok[j] = True
    _ = decays^
    if checks:
        return Series("", Column[T](out^, ok))
    return Series("", Column[T](out^))
