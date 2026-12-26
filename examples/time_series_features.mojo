"""Build features for a prediction time from readings known by that time.

Run from the repository root:
`pixi run mojo run -I . examples/time_series_features.mojo`.
The walkthrough is in docs/dev/time-series-features.md.
"""
from std.testing import assert_true
from dataframe import Column, DataFrame, Series, col

comptime STAMP = "%Y-%m-%d %H:%M"
# As-of tolerances on a datetime key count the key's unit: microseconds.
comptime TWO_HOURS = 2 * 60 * 60 * 1_000_000


def with_times(frame: DataFrame, name: String) raises -> DataFrame:
    """Parse a text column as UTC datetimes with microsecond precision."""
    return frame.with_columns(
        col(name).str().to_datetime(STAMP, time_zone="UTC")
    )


def on_day(clock: List[String]) -> List[String]:
    """Put clock times such as "08:00" on 2026-03-01. "" stays empty."""
    var stamps = List[String]()
    for time in clock:
        stamps.append("2026-03-01 " + time if time != "" else "")
    return stamps^


def readings(last_temp: Float64) raises -> DataFrame:
    """Temperature readings from two machines, in arrival order.

    Rows are not in time order, and machine a has two readings with no
    value (11:00 and 13:30). `last_temp` is machine a's 15:00 reading, so a
    test can change the latest value.
    """
    var machine: List[String] = [
        "a",
        "a",
        "a",
        "b",
        "a",
        "b",
        "a",
        "a",
        "b",
        "a",
    ]
    var clock: List[String] = [
        "08:00",
        "10:00",
        "09:00",
        "09:30",
        "11:00",
        "08:30",
        "12:00",
        "15:00",
        "12:00",
        "13:30",
    ]
    var temp: List[Float64] = [20, 24, 22, 50, 0, 48, 30, last_temp, 54, 0]
    var measured: List[Bool] = [
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
        False,
    ]
    return with_times(
        DataFrame(
            [
                Series("machine", Column[String](machine^)),
                Series("time", Column[String](on_day(clock))),
                Series("temp", Column[Float64](temp^, measured)),
            ]
        ),
        "time",
    )


def events() raises -> DataFrame:
    """The times at which a prediction is made, one row each."""
    var machine: List[String] = ["a", "b", "a", "b", "b", "a"]
    var clock: List[String] = [
        "12:00",
        "08:00",
        "09:30",
        "11:45",
        "12:30",
        "16:00",
    ]
    return with_times(
        DataFrame(
            [
                Series("machine", Column[String](machine^)),
                Series("time", Column[String](on_day(clock))),
            ]
        ),
        "time",
    )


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


def main() raises:
    var per_reading = reading_features(readings(40.0))
    print("== features per reading ==")
    print(per_reading)
    var sorted_machine: List[String] = [
        "a",
        "a",
        "a",
        "a",
        "a",
        "a",
        "a",
        "b",
        "b",
        "b",
    ]
    var sorted_clock: List[String] = [
        "08:00",
        "09:00",
        "10:00",
        "11:00",
        "12:00",
        "13:30",
        "15:00",
        "08:30",
        "09:30",
        "12:00",
    ]
    var sorted_temp: List[Float64] = [20, 22, 24, 0, 30, 0, 40, 48, 50, 54]
    var sorted_measured: List[Bool] = [
        True,
        True,
        True,
        False,
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    var prev_temp: List[Float64] = [0, 20, 22, 24, 0, 30, 0, 0, 48, 50]
    var prev_known: List[Bool] = [
        False,
        True,
        True,
        True,
        False,
        True,
        False,
        False,
        True,
        True,
    ]
    # a at 11:00 averages 09:00 and 10:00 only: 08:00 sits on the excluded
    # start of the window, and the 11:00 reading itself has no value. a at
    # 13:30 and at 15:00 have one value in the window, so there is no mean.
    var mean_3h: List[Float64] = [0, 21, 22, 23, 27, 0, 0, 0, 49, 52]
    var mean_known: List[Bool] = [
        False,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        True,
        True,
    ]
    var expected_readings = with_times(
        with_times(
            DataFrame(
                [
                    Series("machine", Column[String](sorted_machine^)),
                    Series("time", Column[String](on_day(sorted_clock))),
                    Series(
                        "temp", Column[Float64](sorted_temp^, sorted_measured)
                    ),
                    Series(
                        "reading_time", Column[String](on_day(sorted_clock))
                    ),
                    Series(
                        "prev_temp", Column[Float64](prev_temp^, prev_known)
                    ),
                    Series("mean_3h", Column[Float64](mean_3h^, mean_known)),
                ]
            ),
            "time",
        ),
        "reading_time",
    )
    assert_true(per_reading.equals(expected_readings))

    var features = event_features(readings(40.0), events())
    print("== features per event ==")
    print(features)
    var event_machine: List[String] = ["a", "b", "a", "b", "b", "a"]
    var event_clock: List[String] = [
        "12:00",
        "08:00",
        "09:30",
        "11:45",
        "12:30",
        "16:00",
    ]
    var used_clock: List[String] = ["12:00", "", "09:00", "", "12:00", "15:00"]
    var matched: List[Bool] = [True, False, True, False, True, True]
    var event_temp: List[Float64] = [30, 0, 22, 0, 54, 40]
    var event_prev: List[Float64] = [0, 0, 20, 0, 50, 0]
    var event_prev_known: List[Bool] = [False, False, True, False, True, False]
    var event_mean: List[Float64] = [27, 0, 21, 0, 52, 0]
    var event_mean_known: List[Bool] = [True, False, True, False, True, False]
    var expected = with_times(
        with_times(
            DataFrame(
                [
                    Series("machine", Column[String](event_machine^)),
                    Series("time", Column[String](on_day(event_clock))),
                    Series("temp", Column[Float64](event_temp^, matched)),
                    Series(
                        "reading_time",
                        Column[String](on_day(used_clock), matched),
                    ),
                    Series(
                        "prev_temp",
                        Column[Float64](event_prev^, event_prev_known),
                    ),
                    Series(
                        "mean_3h",
                        Column[Float64](event_mean^, event_mean_known),
                    ),
                ]
            ),
            "time",
        ),
        "reading_time",
    )
    # The result keeps the events' own order, so rows compare in place.
    assert_true(features.equals(expected))

    # A reading stamped exactly at the prediction time may not have arrived
    # yet. `allow_exact_matches=False` uses only strictly earlier readings:
    # the 12:00 event on machine a then gets the 11:00 reading, whose
    # temperature is missing.
    var strict = event_features(readings(40.0), events(), exact=False)
    print("== 12:00 event, strictly earlier readings only ==")
    print(strict.head(1))
    assert_true(strict.item(0, "temp").is_null())
    assert_true(strict.item(0, "prev_temp").float64() == 24.0)
    assert_true(strict.item(0, "mean_3h").float64() == 23.0)

    # No leakage: changing the 15:00 reading must not change any event
    # before 15:00. Only the 16:00 event, the last row, may differ.
    var changed = event_features(readings(99.0), events())
    assert_true(changed.head(5).equals(features.head(5)))
    assert_true(changed.item(5, "temp").float64() == 99.0)
    assert_true(not changed.equals(features))
    print("a later reading changed only the 16:00 event")
