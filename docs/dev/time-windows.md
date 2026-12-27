# Time windows

For a worked example that combines sorting, lags, trailing windows and a
backward as-of join without reading future rows, see
[Time-series features without future data](time-series-features.md).

Row-count moments use a sliding Welford calculation with removal, translated
by a finite input value to preserve small variance around a large common
offset. Each value enters and leaves the state once. Null values do not count
toward `min_samples` or `ddof`.

```mojo
col("price").rolling_std(20, min_samples=5, ddof=1)
col("price").rolling_var(20, ddof=0)
```

`min_samples` defaults to the window size for row-count windows. A window with
at most `ddof` non-null samples produces null. The result is Float64.

For irregular sampling, the `rolling_*_by` expressions use a Date or
Datetime index, which need not be sorted. The `by` argument accepts a name or expression.

```mojo
col("price").rolling_mean_by("time", "1h30m")
col("price").rolling_std_by(col("time"), "7d", ddof=1)
col("price").rolling_sum_by("time", "1mo").over("symbol")
```

Available functions are sum, mean, min, max, std, var, median and quantile
(`rolling_quantile_by(by, window_size, quantile, interpolation="nearest")`,
types as for `rolling_quantile`). `min_samples` defaults
to one; `closed="right"` means `(time - window_size, time]`. `left`, `both` and
`none` select the other endpoint combinations. All rows with the same timestamp
see the same window, including duplicate timestamps later in input order.
An index out of order within a partition is handled by forming windows over
that partition's rows in stable index order; results stay in input row order.
A null index raises. Lazy expressions perform these checks when collected.

Durations use `ns`, `us`, `ms`, `s`, `m`, `h`, `d`, `w`, `mo`, `q` and `y`, including
combinations such as `1h30m`. Months and years use the Gregorian calendar and
clamp to the target month's last day. Calendar days preserve local wall-clock
time across daylight-saving changes; `24h` is always 24 elapsed hours. Duration
units finer than the index's physical resolution raise. This shares the
arithmetic and timezone rules of `dt.offset_by` and `dt.truncate`.

Dataframe time grouping returns a request with `.agg(...)`, accepting one or a
list of aggregate expressions. An expression that does not reduce a window's
rows (`col("price")`, `col("price").cum_sum()`) gives the list of them, in the
window's time order:

```mojo
var monthly = df.group_by_dynamic(
    "time", every="1mo", group_by="symbol"
).agg([col("price").mean(), col("volume").sum()])

var trailing = df.rolling("time", period="7d").agg(
    col("price").std().alias("volatility")
)
```

`group_by_dynamic` aligns the first window to `every`, applies `offset`
(default zero), then advances by `every`. `period` defaults to `every`; longer
periods overlap and shorter periods leave gaps. `closed` defaults to `left`.
`label` selects the left boundary, right boundary or first datapoint. Empty
windows are omitted. Monthly windows include all of February in leap years.

`rolling` produces one window per input timestamp. Its default offset is
negative `period`; an explicit offset changes the interval to
`(time + offset, time + offset + period]`. Empty windows remain, with each
aggregate's normal empty-input result. Both requests accept `group_by` as a
name, a list of names, or `None`. The index need not be sorted: each group's
rows are taken in stable index order. `rolling` output keeps input row order
within each group; `group_by_dynamic` returns groups in first-appearance order
and each group's windows in time order.

Time grouping gathers overlapping row membership once, then uses the existing
grouped expression reducers. Memory grows with total membership across windows.
Duration expression bounds use binary searches; sum, mean, min and max scan
each window, while std and var reuse sliding moments for monotone bounds.
These eager dataframe requests do not add lazy grouping operators.

Run `pixi run test --contracts expr.temporal expr.order_windows`. The maintained
Mojo contracts use independent civil-calendar arithmetic and explicit interval
membership for irregular/duplicate timestamps, endpoint options, periods,
offsets and partitioned windows. Explicit timezone transitions and two-pass
rolling moments anchor their respective semantics. See the
[coverage guide](design/test-coverage-plan.md) for reference and dimension requirements.
