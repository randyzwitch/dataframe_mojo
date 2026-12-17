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

With a time index (`ewm_mean_by`, `ewm_sum_by`), the earlier result decays
by 0.5^(elapsed / half_life) between consecutive rows in time order.
"""
from std.math import sqrt, exp, log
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


comptime EWM_KIND_MEAN = 0
comptime EWM_KIND_VAR = 1
comptime EWM_KIND_STD = 2
comptime EWM_KIND_SUM = 3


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
        return _ewm[DType.float32](
            narrow._data[Column[Float32]],
            starts,
            kind,
            alpha,
            adjust,
            bias,
            min_samples,
            ignore_nulls,
        )
    var floats = input.cast(DataType.FLOAT64).rechunk()
    return _ewm[DType.float64](
        floats._data[Column[Float64]],
        starts,
        kind,
        alpha,
        adjust,
        bias,
        min_samples,
        ignore_nulls,
    )


def _ewm[
    D: DType
](
    column: Column[Scalar[D]],
    starts: List[Int],
    kind: Int,
    alpha_: Float64,
    adjust: Bool,
    bias: Bool,
    min_samples: Int,
    ignore_nulls: Bool,
) raises -> Series:
    comptime T = Scalar[D]
    var n = len(column)
    var out = List[T](length=n, fill=T(0))
    var ok = List[Bool](length=n, fill=False)
    var alpha = T(alpha_)
    var keep = T(1) - alpha
    # The weight a new value enters with.
    var fresh = T(1) if adjust else alpha
    var needed = max(min_samples, 1)
    var nulls = column.null_count() > 0
    for p in range(len(starts) - 1):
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
            if kind == EWM_KIND_SUM:
                if valid:
                    var x = column._get(j)
                    total = x if seen == 0 else _product[D](total, keep) + x
                    seen += 1
                elif seen > 0 and not ignore_nulls:
                    total *= keep
                if valid and seen >= needed:
                    out[j] = total
                    ok[j] = True
                continue
            if seen == 0 and valid:
                var x = column._get(j)
                seen = 1
                mean = x
                weight = T(1)
                cov = T(0)
                weights = T(1)
                squares = T(1)
            else:
                if valid or not ignore_nulls:
                    weights *= keep
                    squares *= keep * keep
                    weight *= keep
                if valid:
                    var x = column._get(j)
                    seen += 1
                    var grown = weight + fresh
                    var share = fresh / grown
                    var next_mean: T
                    if kind == EWM_KIND_MEAN:
                        next_mean = mean + _product[D](x - mean, share)
                    else:
                        var apart = (x - mean) - carry
                        var step = share * apart + carry
                        next_mean = mean + step
                        # The last term is 0, or NaN once a value is not
                        # finite: there is no spread around such a mean.
                        cov = weight / grown * (cov + share * apart * apart) + (
                            next_mean - next_mean
                        )
                        # What rounding left out of the sum, exactly.
                        var added = next_mean - mean
                        carry = (mean - (next_mean - added)) + (step - added)
                        weights += fresh
                        squares += fresh * fresh
                        if not adjust:
                            weights /= grown
                            squares /= grown * grown
                    mean = next_mean
                    weight = grown if adjust else T(1)
            if not valid or seen < needed:
                continue
            if kind == EWM_KIND_MEAN:
                out[j] = mean
                ok[j] = True
                continue
            var variance = cov
            if not bias:
                var numerator = weights * weights
                var denominator = numerator - squares
                if not denominator > 0:
                    continue
                variance = numerator / denominator * cov
            out[j] = sqrt(variance) if kind == EWM_KIND_STD else variance
            ok[j] = True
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
