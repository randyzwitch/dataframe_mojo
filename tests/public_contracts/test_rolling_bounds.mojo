"""Duration windows of rolling_*_by hold exactly the rows a direct scan of
the times finds, for every closed side, repeated times and calendar
periods."""
# contract-group: expr.temporal
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Expr, Series, col


def _days(n: Int) -> List[Int64]:
    """Days with repeats and gaps, out of order."""
    var out = List[Int64]()
    var state = UInt64(99)
    for _ in range(n):
        state = state * 6364136223846793005 + 1442695040888963407
        out.append(Int64((state >> 33) % UInt64(n * 2)))
    return out^


def _shift_months(day: Int64, months: Int) -> Int64:
    """`day` (days since 1970-01-01) moved by whole months, clamped to the
    target month's last day."""
    var z = day + 719468
    var era = (z if z >= 0 else z - 146096) // 146097
    var doe = z - era * 146097
    var yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    var y = yoe + era * 400
    var doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    var mp = (5 * doy + 2) // 153
    var d = doy - (153 * mp + 2) // 5 + 1
    var m = mp + 3 if mp < 10 else mp - 9
    if m <= 2:
        y += 1
    var total = y * 12 + (m - 1) + Int64(months)
    var ny = total // 12
    var nm = total % 12 + 1
    var leap = (ny % 4 == 0 and ny % 100 != 0) or ny % 400 == 0
    var lengths: List[Int64] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    var last = lengths[Int(nm - 1)] + Int64(1 if nm == 2 and leap else 0)
    var nd = min(d, last)
    var yy = ny - 1 if nm <= 2 else ny
    var era2 = (yy if yy >= 0 else yy - 399) // 400
    var yoe2 = yy - era2 * 400
    var mp2 = nm - 3 if nm > 2 else nm + 9
    var doy2 = (153 * mp2 + 2) // 5 + nd - 1
    var doe2 = yoe2 * 365 + yoe2 // 4 - yoe2 // 100 + doy2
    return era2 * 146097 + doe2 - 719468


def test_rolling_counts_by_duration_match_a_scan_of_the_times() raises:
    var n = 300
    var days = _days(n)
    var ones = List[Int64](length=n, fill=1)
    var frame = DataFrame(
        [
            Series("t", Column[Int64](days.copy())).with_dtype(DataType.DATE),
            Series("one", Column[Int64](ones^)),
        ]
    )
    var closeds: List[String] = ["right", "left", "both", "none"]
    for closed in closeds:
        for period in [1, 3, 40]:
            var exprs: List[Expr] = [
                col("one")
                .rolling_sum_by("t", String(period) + "d", closed, 0)
                .alias("days"),
                col("one").rolling_sum_by("t", "1mo", closed, 0).alias("month"),
            ]
            var eager = frame.select_exprs(exprs)
            var lazy = frame.lazy().select_exprs(exprs).collect()
            var left = closed == "left" or closed == "both"
            var right = closed == "right" or closed == "both"
            for result in [eager.copy(), lazy^]:
                for row in range(n):
                    var t = days[row]
                    for name in ["days", "month"]:
                        var start = t - Int64(period) if name == "days" else (
                            _shift_months(t, -1)
                        )
                        var count = 0
                        for k in range(n):
                            var x = days[k]
                            var lo_ok = x >= start if left else x > start
                            var hi_ok = x <= t if right else x < t
                            if lo_ok and hi_ok:
                                count += 1
                        assert_equal(
                            result.item(row, name).int64(),
                            Int64(count),
                            closed + " " + name + " row " + String(row),
                        )


def test_rolling_windows_over_row_ranges_match_a_sweep() raises:
    """Sorted times in partitions of many sizes, with repeats, even steps
    and long gaps, over more rows than one task takes."""
    var n = 60_000
    var times = List[Int64](capacity=n)
    var parts = List[Int64](capacity=n)
    var starts = List[Int]()
    var state = UInt64(5)
    var t = Int64(0)
    var part = Int64(-1)
    var left = 0
    for row in range(n):
        state = state * 6364136223846793005 + 1442695040888963407
        var draw = Int(state >> 33)
        if left == 0:
            part += 1
            starts.append(row)
            t = Int64(draw % 1000)
            left = 1 + draw % (3 if part % 2 == 0 else 30_000)
        left -= 1
        var kind = draw % 10
        t += Int64(0 if kind < 3 else (1 if kind < 8 else draw % 400))
        times.append(t)
        parts.append(part)
    starts.append(n)
    var frame = DataFrame(
        [
            Series("t", Column[Int64](times.copy())).cast(
                DataType.datetime("us")
            ),
            Series("p", Column[Int64](parts^)),
            Series("one", Column[Int64](List[Int64](length=n, fill=1))),
        ]
    )
    var closeds: List[String] = ["right", "left", "both", "none"]
    for closed in closeds:
        var exprs: List[Expr] = [
            col("one")
            .rolling_sum_by("t", "90us", closed, 0)
            .over("p")
            .alias("w")
        ]
        var counts = frame.select_exprs(exprs).column("w").rechunk().int64()
        var after = 1 if closed == "right" or closed == "none" else 0
        var until = 1 if closed == "right" or closed == "both" else 0
        for p in range(len(starts) - 1):
            var lo = starts[p]
            var hi = starts[p]
            for row in range(starts[p], starts[p + 1]):
                while times[lo] < times[row] - 90 + Int64(after):
                    lo += 1
                while hi < starts[p + 1] and times[hi] < times[row] + Int64(
                    until
                ):
                    hi += 1
                assert_equal(counts.value(row).value(), Int64(hi - lo), closed)


def test_rolling_calendar_starts_can_move_backwards() raises:
    from dataframe.vector.types import STANDARD_VECTOR_SIZE

    for zoned in [True, False]:
        # The last two rows are New York 01:59 EDT and 01:00 EST. A day
        # earlier the same wall times are both EDT. For the naive clock
        # March 30 at 22:00 and March 31 at 01:00 both clamp to Feb 29.
        var times: List[Int64] = [
            1730524500000,
            1730526300000,
            1730613540000,
            1730613600000,
        ]
        if not zoned:
            times = [1709200800000, 1709204400000, 1711836000000, 1711846800000]
        var dtype = DataType.datetime("ms", "America/New_York" if zoned else "")
        var period = String("1d" if zoned else "1mo")
        var frame = DataFrame(
            [
                Series("t", Column[Int64](times.copy())).with_dtype(dtype),
                Series("x", Column[Int32]([1, 2, 4, 8])),
            ]
        )
        for closed in ["right", "both", "left", "none"]:
            var expr = (
                col("x").rolling_sum_by("t", period, closed, 0).alias("total")
            )
            var right = closed == "both" or closed == "right"
            for shuffled in [False, True]:
                var data = frame.take(
                    [3, 0, 2, 1]
                ) if shuffled else frame.copy()
                var sums = data.lazy().select(expr).collect(engine="cpu")
                assert_equal(
                    sums.item(2, "total").int64(), Int64(4 if right else 0)
                )
                assert_equal(
                    sums.item(0 if shuffled else 3, "total").int64(),
                    Int64(15 if right else 7),
                )
        var stats = frame.select_exprs(
            [
                col("x").rolling_median_by("t", period).alias("median"),
                col("x").rolling_var_by("t", period, ddof=0).alias("variance"),
            ]
        )
        assert_equal(stats.item(3, "median").float64(), Float64(3))
        assert_true(
            abs(stats.item(3, "variance").float64() - Float64(7.1875)) < 1e-12
        )
        # The lower key of the next vector must also restart its sweep.
        var ticks = List[Int64](length=STANDARD_VECTOR_SIZE + 1, fill=times[2])
        ticks[0] = times[0]
        ticks[1] = times[1]
        ticks[STANDARD_VECTOR_SIZE] = times[3]
        var wide = DataFrame(
            [
                Series("t", Column[Int64](ticks^)).with_dtype(dtype),
                Series(
                    "x",
                    Column[Int32](
                        List[Int32](length=STANDARD_VECTOR_SIZE + 1, fill=1)
                    ),
                ),
            ]
        )
        var totals = wide.select(
            col("x").rolling_sum_by("t", period).alias("total")
        )
        assert_equal(
            totals.item(STANDARD_VECTOR_SIZE, "total").int64(),
            Int64(STANDARD_VECTOR_SIZE + 1),
        )

    # A forward window can have its upper bound move back. January 30
    # at 22:00 and January 31 at 01:00 both advance to February 29.
    from dataframe.time.windows import rolling_bounds

    var forward = Series(
        "t",
        Column[Int64](
            [1706652000000, 1706662800000, 1709200800000, 1709204400000]
        ),
    ).with_dtype(DataType.datetime("ms"))
    var groups: List[List[Int]] = [[0, 1, 2, 3]]
    var bounds = rolling_bounds(forward, groups, "1mo", "0d", "right")
    assert_equal(bounds[1][0], 4)
    assert_equal(bounds[1][1], 2)
