# Time-series features without future data

A prediction made at 12:00 may use only what was known at 12:00. A feature
that reads a later measurement makes a model look good in testing and fail
in use. This is called leakage. This walkthrough builds lagged and trailing
features from irregular readings and attaches them to prediction times so
that no feature can see the future. It then checks that claim.

The program is
[`examples/time_series_features.mojo`](../../examples/time_series_features.mojo).
It builds its tables in code and needs no files. Run it from the repository
root:

```sh
pixi run mojo run -I . examples/time_series_features.mojo
```

The output shown here is pasted from a run. The program asserts both feature
tables in full.

## The data

Two tables share a `machine` column and a `time` column.

**Readings** are temperature measurements from two machines, `a` and `b`,
listed in the order they arrived:

| machine | time | temp |
| --- | --- | ---: |
| a | 08:00 | 20 |
| a | 10:00 | 24 |
| a | 09:00 | 22 |
| b | 09:30 | 50 |
| a | 11:00 | null |
| b | 08:30 | 48 |
| a | 12:00 | 30 |
| a | 15:00 | 40 |
| b | 12:00 | 54 |
| a | 13:30 | null |

The rows are out of time order. Machine `a` has two readings with no value,
at 11:00 and 13:30. Machine `b` has no reading between 09:30 and 12:00.

**Events** are the times at which a prediction is made:

| machine | time |
| --- | --- |
| a | 12:00 |
| b | 08:00 |
| a | 09:30 |
| b | 11:45 |
| b | 12:30 |
| a | 16:00 |

All times are on 2026-03-01.

## Time zones

Both `time` columns are parsed with `time_zone="UTC"`, which gives the type
`datetime[us, UTC]`: microsecond precision, stored as UTC. An as-of join
requires both keys to have the same type, unit and time zone, and raises an
error otherwise. Parse both tables the same way, as `with_times` does:

```mojo
comptime STAMP = "%Y-%m-%d %H:%M"
# As-of tolerances on a datetime key count the key's unit: microseconds.
comptime TWO_HOURS = 2 * 60 * 60 * 1_000_000


def with_times(frame: DataFrame, name: String) raises -> DataFrame:
    """Parse a text column as UTC datetimes with microsecond precision."""
    return frame.with_columns(
        col(name).str().to_datetime(STAMP, time_zone="UTC")
    )
```

Window lengths such as `"3h"` are elapsed time. In a zone with daylight
saving, `"1d"` keeps the local clock time while `"24h"` is always 24 elapsed
hours; see [Time windows](time-windows.md).

## 1. Features per reading

```mojo
def reading_features(raw: DataFrame) raises -> DataFrame:
    """One row per reading, with features that look only backward."""
    # Sort first: `shift` reads the previous row, so row order is the
    # time order only after this sort.
    return raw.sort(["machine", "time"]).with_columns(
        # Which reading a prediction ends up using.
        col("time").alias("reading_time"),
        # The reading before this one on the same machine.
        col("temp").shift(1).over("machine").alias("prev_temp"),
        # Mean of the readings in (time - 3h, time]: the start is excluded,
        # the row's own time is included. Fewer than two values give null.
        col("temp")
        .rolling_mean_by("time", "3h", closed="right", min_samples=2)
        .over("machine")
        .alias("mean_3h"),
    )
```

**Sorting.** `shift(1)` returns the value one row earlier. It knows nothing
about time, so the frame is sorted by machine and time first.
`over("machine")` keeps each machine's rows separate, so the first reading
of `b` does not take a value from `a`.

**Lag.** `prev_temp` is the previous *row's* temperature, missing or not.
The 12:00 reading on `a` has a null `prev_temp` because the 11:00 reading
has no value.

**Trailing mean.** `rolling_mean_by("time", "3h", closed="right")` averages
the readings whose time lies in the interval (time − 3h, time]. The start
is excluded and the row's own time is included. The window is measured in
time, not rows, so a gap in the readings makes the window hold fewer values
instead of reaching further back.

**Minimum samples.** `min_samples=2` gives null when the window holds fewer
than two non-null values. A null reading does not count.

```text
shape: (10, 6)
┌─────────┬─────────────────────────┬──────┬─────────────────────────┬───────────┬─────────┐
│ machine ┆ time                    ┆ temp ┆ reading_time            ┆ prev_temp ┆ mean_3h │
│ ---     ┆ ---                     ┆ ---  ┆ ---                     ┆ ---       ┆ ---     │
│ str     ┆ datetime[us, UTC]       ┆ f64  ┆ datetime[us, UTC]       ┆ f64       ┆ f64     │
╞═════════╪═════════════════════════╪══════╪═════════════════════════╪═══════════╪═════════╡
│ a       ┆ 2026-03-01 08:00:00 UTC ┆ 20.0 ┆ 2026-03-01 08:00:00 UTC ┆ null      ┆ null    │
│ a       ┆ 2026-03-01 09:00:00 UTC ┆ 22.0 ┆ 2026-03-01 09:00:00 UTC ┆ 20.0      ┆ 21.0    │
│ a       ┆ 2026-03-01 10:00:00 UTC ┆ 24.0 ┆ 2026-03-01 10:00:00 UTC ┆ 22.0      ┆ 22.0    │
│ a       ┆ 2026-03-01 11:00:00 UTC ┆ null ┆ 2026-03-01 11:00:00 UTC ┆ 24.0      ┆ 23.0    │
│ a       ┆ 2026-03-01 12:00:00 UTC ┆ 30.0 ┆ 2026-03-01 12:00:00 UTC ┆ null      ┆ 27.0    │
│ a       ┆ 2026-03-01 13:30:00 UTC ┆ null ┆ 2026-03-01 13:30:00 UTC ┆ 30.0      ┆ null    │
│ a       ┆ 2026-03-01 15:00:00 UTC ┆ 40.0 ┆ 2026-03-01 15:00:00 UTC ┆ null      ┆ null    │
│ b       ┆ 2026-03-01 08:30:00 UTC ┆ 48.0 ┆ 2026-03-01 08:30:00 UTC ┆ null      ┆ null    │
│ b       ┆ 2026-03-01 09:30:00 UTC ┆ 50.0 ┆ 2026-03-01 09:30:00 UTC ┆ 48.0      ┆ 49.0    │
│ b       ┆ 2026-03-01 12:00:00 UTC ┆ 54.0 ┆ 2026-03-01 12:00:00 UTC ┆ 50.0      ┆ 52.0    │
└─────────┴─────────────────────────┴──────┴─────────────────────────┴───────────┴─────────┘
```

Three rows show the rules:

- `a` at 08:00 and `b` at 08:30 have one value in the window, so `mean_3h`
  is null.
- `a` at 11:00 averages 09:00 and 10:00 to get 23. The 08:00 reading is
  exactly three hours earlier, on the excluded start of the window. The
  11:00 reading itself is null and is skipped.
- `a` at 15:00 has two readings in its window, 13:30 and 15:00, but only
  one of them has a value, so `mean_3h` is null. The same holds at 13:30.

Every feature on a row uses that row and earlier rows only.

## 2. Attach features to events with a backward as-of join

An as-of join matches each left row to the nearest right row by an ordered
key instead of an equal one. With `strategy="backward"` the match is the
last reading whose time is less than or equal to the event's time. A
backward match can never be a later reading.

```mojo
def event_features(
    raw: DataFrame, at: DataFrame, exact: Bool = True
) raises -> DataFrame:
    """For each event, the newest reading at or before it, if recent."""
    return at.join_asof(
        reading_features(raw),
        on="time",
        by="machine",
        strategy="backward",
        tolerance=TWO_HOURS,
        allow_exact_matches=exact,
    )


var features = event_features(readings(40.0), events())
```

- `by="machine"` matches within one machine.
- `tolerance` rejects a match that is too old. On a datetime key a plain
  number counts the key's unit, here microseconds, so two hours is
  `2 * 60 * 60 * 1_000_000`.
- The result has one row per event, in the events' own order.

```text
shape: (6, 6)
┌─────────┬─────────────────────────┬──────┬─────────────────────────┬───────────┬─────────┐
│ machine ┆ time                    ┆ temp ┆ reading_time            ┆ prev_temp ┆ mean_3h │
│ ---     ┆ ---                     ┆ ---  ┆ ---                     ┆ ---       ┆ ---     │
│ str     ┆ datetime[us, UTC]       ┆ f64  ┆ datetime[us, UTC]       ┆ f64       ┆ f64     │
╞═════════╪═════════════════════════╪══════╪═════════════════════════╪═══════════╪═════════╡
│ a       ┆ 2026-03-01 12:00:00 UTC ┆ 30.0 ┆ 2026-03-01 12:00:00 UTC ┆ null      ┆ 27.0    │
│ b       ┆ 2026-03-01 08:00:00 UTC ┆ null ┆ null                    ┆ null      ┆ null    │
│ a       ┆ 2026-03-01 09:30:00 UTC ┆ 22.0 ┆ 2026-03-01 09:00:00 UTC ┆ 20.0      ┆ 21.0    │
│ b       ┆ 2026-03-01 11:45:00 UTC ┆ null ┆ null                    ┆ null      ┆ null    │
│ b       ┆ 2026-03-01 12:30:00 UTC ┆ 54.0 ┆ 2026-03-01 12:00:00 UTC ┆ 50.0      ┆ 52.0    │
│ a       ┆ 2026-03-01 16:00:00 UTC ┆ 40.0 ┆ 2026-03-01 15:00:00 UTC ┆ null      ┆ null    │
└─────────┴─────────────────────────┴──────┴─────────────────────────┴───────────┴─────────┘
```

- `b` at 08:00 comes before any reading of `b`, so every feature is null.
- `b` at 11:45 would match the 09:30 reading, but that is two hours and a
  quarter old and the tolerance is two hours. The features are null instead
  of stale.
- `a` at 12:00 matches the reading stamped 12:00 exactly.

`join_asof` does not need sorted input; it orders each side itself and
returns the left rows in their original order.

## What is known at prediction time

The backward join treats a reading as known from its timestamp onward. That
is right when readings arrive at once. Two cases need more care.

**A reading stamped exactly at the prediction time.** It may not have
arrived yet. `allow_exact_matches=False` uses strictly earlier readings
only:

```mojo
var strict = event_features(readings(40.0), events(), exact=False)
print("== 12:00 event, strictly earlier readings only ==")
print(strict.head(1))
```

```text
shape: (1, 6)
┌─────────┬─────────────────────────┬──────┬─────────────────────────┬───────────┬─────────┐
│ machine ┆ time                    ┆ temp ┆ reading_time            ┆ prev_temp ┆ mean_3h │
│ ---     ┆ ---                     ┆ ---  ┆ ---                     ┆ ---       ┆ ---     │
│ str     ┆ datetime[us, UTC]       ┆ f64  ┆ datetime[us, UTC]       ┆ f64       ┆ f64     │
╞═════════╪═════════════════════════╪══════╪═════════════════════════╪═══════════╪═════════╡
│ a       ┆ 2026-03-01 12:00:00 UTC ┆ null ┆ 2026-03-01 11:00:00 UTC ┆ 24.0      ┆ 23.0    │
└─────────┴─────────────────────────┴──────┴─────────────────────────┴───────────┴─────────┘
```

The 12:00 event now gets the 11:00 reading. Its `temp` is null, because the
as-of join matches rows, not values. To use the last *measured* value
instead, drop rows with a null `temp` before the join.

**Readings that arrive late.** If a reading becomes available some time
after its timestamp, join on the time it became available, not on the time
it describes.

## 3. Check that later data cannot change earlier features

The program builds the features a second time with the 15:00 reading
changed from 40 to 99. Every event before 15:00 must get exactly the same
features. Only the 16:00 event may change.

```mojo
var changed = event_features(readings(99.0), events())
assert_true(changed.head(5).equals(features.head(5)))
assert_true(changed.item(5, "temp").float64() == 99.0)
assert_true(not changed.equals(features))
```

A check like this is worth keeping next to any feature code. The choices
that would break it are easy to make: `strategy="nearest"` or `"forward"`
in the as-of join, a negative `shift`, or a centered row window
(`rolling_mean(3, center=True)`). Each of them reads rows after the current
one.

See also [Time windows](time-windows.md), [As-of joins](join-asof.md) and
[Window functions](window-functions.md).
