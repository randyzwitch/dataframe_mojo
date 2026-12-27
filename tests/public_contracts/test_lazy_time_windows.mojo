"""Lazy group_by_dynamic and rolling against the eager methods and literals."""
# contract-group: lazy.time_windows
from std.collections import Optional
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    LazyFrame,
    ListColumn,
    Series,
    StringColumn,
    col,
    len as row_len,
    lit,
)
from tests.support.coverage_compare import (
    assert_frame,
    assert_frame_unordered,
)
from tests.support.group_strategy_reference import ScopedEnvironment

comptime HOUR = 3600000


def _times(name: String, values: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](values.copy())).with_dtype(
        DataType.datetime("ms")
    )


def _source() raises -> DataFrame:
    """Sorted by t within each g; x has nulls; `unused` is never read."""
    var x: List[Int64] = [4, 0, 1, 7, 0, -2]
    var valid: List[Bool] = [True, False, True, True, False, True]
    return DataFrame(
        [
            _times("t", [0, 0, HOUR, 2 * HOUR, 3 * HOUR, 5 * HOUR]),
            Series("g", Column[Int64]([0, 1, 0, 1, 0, 1])),
            Series("x", Column[Int64](x^, valid)),
            Series("unused", Column[Int64]([9, 9, 9, 9, 9, 9])),
        ]
    )


def _aggregates() -> List[Expr]:
    return [
        col("x").sum().alias("sum"),
        col("x").count().alias("count"),
        col("x").len().alias("len"),
        col("x").first().alias("first"),
        col("x").last().alias("last"),
    ]


def _assert_collects(plan: LazyFrame, expected: DataFrame) raises:
    """Every executor and optimizer setting gives the eager result."""
    for optimize in [False, True]:
        for streaming in [False, True]:
            for batch_size in [1, 65536]:
                assert_frame(
                    plan.collect(
                        optimize=optimize,
                        streaming=streaming,
                        batch_size=batch_size,
                        engine="cpu",
                    ),
                    expected,
                )
    assert_equal(plan.collect_schema(), expected.schema())


def _assert_ints(frame: DataFrame, name: String, values: List[Int64]) raises:
    assert_equal(frame.height(), len(values))
    for row in range(len(values)):
        assert_equal(frame.item(row, name).to_physical(), values[row])


def test_lazy_group_by_dynamic_matches_eager_closed_and_labels() raises:
    var source = _source()
    for closed in [
        String("left"),
        String("right"),
        String("both"),
        String("none"),
    ]:
        for label in [String("left"), String("right"), String("datapoint")]:
            for offset in [String("0h"), String("30m")]:
                var eager = source.group_by_dynamic(
                    "t",
                    "2h",
                    period="3h",
                    offset=offset,
                    closed=closed,
                    label=label,
                ).agg(_aggregates())
                var plan = (
                    source.lazy()
                    .group_by_dynamic(
                        "t",
                        "2h",
                        period="3h",
                        offset=offset,
                        closed=closed,
                        label=label,
                    )
                    .agg(_aggregates())
                )
                _assert_collects(plan, eager)
    # Independent literals: [0, 2h) holds rows 0-2, [2h, 4h) rows 3-4 and
    # [4h, 6h) row 5; x is 4, null, 1, 7, null, -2.
    var plan = source.lazy().group_by_dynamic("t", "2h").agg(_aggregates())
    var actual = plan.collect(engine="cpu")
    assert_equal(
        actual.columns(), ["t", "sum", "count", "len", "first", "last"]
    )
    _assert_ints(actual, "t", [0, 2 * HOUR, 4 * HOUR])
    _assert_ints(actual, "sum", [5, 7, -2])
    _assert_ints(actual, "count", [2, 1, 1])
    _assert_ints(actual, "len", [3, 2, 1])
    assert_true(
        "GROUP_BY_DYNAMIC t every 2h period 2h offset 0d" in plan.explain()
    )


def test_lazy_group_by_dynamic_by_keys_and_nulls() raises:
    var source = _source()
    var aggregates: List[Expr] = [
        col("x").count().alias("count"),
        col("x").len().alias("len"),
    ]
    var plan = (
        source.lazy().group_by_dynamic("t", "2h", group_by="g").agg(aggregates)
    )
    _assert_collects(
        plan, source.group_by_dynamic("t", "2h", group_by="g").agg(aggregates)
    )
    # g = 0 holds t 0, 1h, 3h (x 4, 1, null); g = 1 holds t 0, 2h, 5h
    # (x null, 7, -2).
    var actual = plan.collect(engine="cpu")
    assert_equal(actual.columns(), ["g", "t", "count", "len"])
    _assert_ints(actual, "g", [0, 0, 1, 1, 1])
    _assert_ints(actual, "t", [0, 2 * HOUR, 0, 2 * HOUR, 4 * HOUR])
    _assert_ints(actual, "count", [2, 0, 0, 1, 1])
    _assert_ints(actual, "len", [2, 1, 1, 1, 1])
    # Null keys form their own group, as in the eager method.
    var keys: List[Int64] = [0, 0, 0, 0, 0, 0]
    var key_valid: List[Bool] = [False, True, False, True, False, True]
    var nullable = source.with_column(
        Series("g", Column[Int64](keys^, key_valid))
    )
    _assert_collects(
        nullable.lazy()
        .group_by_dynamic("t", "2h", group_by=["g"])
        .agg(aggregates),
        nullable.group_by_dynamic("t", "2h", group_by=["g"]).agg(aggregates),
    )


def test_lazy_rolling_matches_eager_and_literals() raises:
    var source = _source()
    for closed in [
        String("left"),
        String("right"),
        String("both"),
        String("none"),
    ]:
        for offset in [String("-2h"), String("-1h")]:
            for grouped in range(2):
                var by: List[String] = ["g"] if grouped else []
                _assert_collects(
                    source.lazy()
                    .rolling(
                        "t", "2h", offset=offset, closed=closed, group_by=by
                    )
                    .agg(_aggregates()),
                    source.rolling(
                        "t", "2h", offset=offset, closed=closed, group_by=by
                    ).agg(_aggregates()),
                )
    # Windows (t - 2h, t]: one per row, empty-of-values windows included.
    var plan = source.lazy().rolling("t", "2h").agg(_aggregates())
    var actual = plan.collect(engine="cpu")
    _assert_ints(actual, "t", [0, 0, HOUR, 2 * HOUR, 3 * HOUR, 5 * HOUR])
    _assert_ints(actual, "len", [2, 2, 3, 2, 2, 1])
    _assert_ints(actual, "count", [1, 1, 2, 2, 1, 1])
    _assert_ints(actual, "sum", [4, 4, 5, 8, 7, -2])
    assert_true("ROLLING t period 2h offset -2h closed right" in plan.explain())


def test_lazy_time_windows_compose_without_crossing_filters_or_slices() raises:
    var source = _source()
    var aggregates: List[Expr] = [
        col("x").sum().alias("sum"),
        col("x").len().alias("len"),
    ]
    # A filter before the windows changes which rows they see.
    var kept = source.filter(col("x").is_not_null())
    _assert_collects(
        source.lazy()
        .filter(col("x").is_not_null())
        .group_by_dynamic("t", "2h")
        .agg(aggregates),
        kept.group_by_dynamic("t", "2h").agg(aggregates),
    )
    # Filters, slices and selections above stay above: a filter on the
    # keys, one on an aggregate and a head over the windows.
    var eager = source.group_by_dynamic("t", "2h", group_by="g").agg(aggregates)
    var key_filter = (
        source.lazy()
        .group_by_dynamic("t", "2h", group_by="g")
        .agg(aggregates)
        .filter(col("g") == 1)
        .select(["t", "len"])
    )
    _assert_collects(
        key_filter, eager.filter(col("g") == 1).select(["t", "len"])
    )
    var text = key_filter.explain()
    var filter_at = text.find("FILTER").or_else(-1)
    var window_at = text.find("GROUP_BY_DYNAMIC").or_else(-1)
    assert_true(filter_at >= 0 and window_at > filter_at)
    # Projection pruning reads only the index, keys and aggregated columns.
    assert_true("unused" not in text)
    assert_true("[project t, g, x]" in text)
    var rolling_head = (
        source.lazy()
        .rolling("t", "2h", group_by="g")
        .agg(aggregates)
        .filter(col("len") == 2)
        .head(2)
    )
    _assert_collects(
        rolling_head,
        source.rolling("t", "2h", group_by="g")
        .agg(aggregates)
        .filter(col("len") == 2)
        .head(2),
    )
    var rolling_text = rolling_head.explain()
    assert_true(
        rolling_text.find("SLICE").or_else(-1)
        < rolling_text.find("ROLLING").or_else(-1)
    )
    assert_true(
        rolling_text.find("FILTER").or_else(-1)
        < rolling_text.find("ROLLING").or_else(-1)
    )
    # A sort below supplies the order; sums and lengths ignore tie order.
    var reversed = source.take([5, 4, 3, 2, 1, 0])
    _assert_collects(
        reversed.lazy()
        .sort("t")
        .rolling("t", "2h")
        .agg(aggregates)
        .select(["sum", "len"]),
        source.rolling("t", "2h").agg(aggregates).select(["sum", "len"]),
    )


def test_lazy_time_windows_empty_input_and_errors() raises:
    var empty = _source().clear()
    _assert_collects(
        empty.lazy().group_by_dynamic("t", "1h").agg(_aggregates()),
        empty.group_by_dynamic("t", "1h").agg(_aggregates()),
    )
    _assert_collects(
        empty.lazy().rolling("t", "1h", group_by="g").agg(_aggregates()),
        empty.rolling("t", "1h", group_by="g").agg(_aggregates()),
    )
    assert_equal(
        empty.lazy()
        .rolling("t", "1h")
        .agg(_aggregates())
        .collect(engine="cpu")
        .height(),
        0,
    )
    # Settings are checked when the plan runs, not when built.
    var bad = _source().lazy().group_by_dynamic("t", "1h", closed="bad")
    with assert_raises():
        _ = bad.agg(_aggregates()).collect(engine="cpu")
    var stamps: List[Int64] = [0, 0, HOUR, 2 * HOUR, 3 * HOUR, 5 * HOUR]
    var present: List[Bool] = [True, True, False, True, True, True]
    var nulls = (
        _source()
        .with_column(
            Series("t", Column[Int64](stamps^, present)).with_dtype(
                DataType.datetime("ms")
            )
        )
        .lazy()
    )
    with assert_raises(contains="nulls"):
        _ = nulls.rolling("t", "1h").agg(_aggregates()).collect(engine="cpu")
    # A null still raises when the index is also out of order.
    var shuffled = nulls.collect(engine="cpu").take([5, 2, 0, 4, 1, 3]).lazy()
    with assert_raises(contains="nulls"):
        _ = shuffled.rolling("t", "1h").agg(_aggregates()).collect(engine="cpu")
    with assert_raises(contains="nulls"):
        _ = (
            shuffled.group_by_dynamic("t", "1h", group_by="g")
            .agg(_aggregates())
            .collect(engine="cpu")
        )


def _indexed(frame: DataFrame) raises -> DataFrame:
    var ids = List[Int64]()
    for row in range(frame.height()):
        ids.append(Int64(row))
    return frame.with_column(Series("i", Column[Int64](ids^)))


def _duplicates() raises -> DataFrame:
    """Unsorted times with ties inside and across groups."""
    var x: List[Int64] = [1, 2, 3, 0, 5, 6, 7]
    var valid: List[Bool] = [True, True, True, False, True, True, True]
    return _indexed(
        DataFrame(
            [
                _times(
                    "t",
                    [2 * HOUR, 0, 2 * HOUR, HOUR, 0, 2 * HOUR, 4 * HOUR],
                ),
                Series("g", Column[Int64]([1, 0, 0, 1, 0, 1, 0])),
                Series("x", Column[Int64](x^, valid)),
            ]
        )
    )


def _unsorted_frames() raises -> List[DataFrame]:
    # Group 1 appears first here, group 0 first once sorted by t.
    return [_indexed(_source()).take([5, 2, 4, 1, 3, 0]), _duplicates()]


def _group_order(frame: DataFrame, by: List[String]) raises -> List[Int64]:
    """Group key values in first-appearance order (one entry if no by)."""
    var seen = List[Int64]()
    for row in range(frame.height()):
        var key = (
            Int64(0) if len(by) == 0 else frame.item(row, "g").to_physical()
        )
        if key not in seen:
            seen.append(key)
    return seen^


def _rows_by_group(
    frame: DataFrame, by: List[String], groups: List[Int64], name: String
) raises -> List[Int]:
    """Rows of `frame` grouped in `groups` order, keeping frame order inside
    each group; `name` is the column that holds the group key."""
    var rows = List[Int]()
    for key in groups:
        for row in range(frame.height()):
            if len(by) == 0 or frame.item(row, name).to_physical() == key:
                rows.append(row)
    return rows^


def _presorted(frame: DataFrame) raises -> DataFrame:
    return frame.sort("t", maintain_order=True)


def _rolling_expected(
    frame: DataFrame, offset: String, closed: String, by: List[String]
) raises -> DataFrame:
    """Rolling on presorted input, rows put in the order rolling gives the
    unsorted input: groups by first appearance, input order inside each."""
    var sorted = _presorted(frame)
    var result = sorted.rolling(
        "t", "2h", offset=offset, closed=closed, group_by=by
    ).agg(_aggregates())
    # Output row r of the presorted run belongs to input row `owner[r]`.
    var owner = List[Int]()
    for row in _rows_by_group(sorted, by, _group_order(sorted, by), "g"):
        owner.append(Int(sorted.item(row, "i").to_physical()))
    var position = List[Int](length=frame.height(), fill=-1)
    for r in range(len(owner)):
        position[owner[r]] = r
    var order = List[Int]()
    for row in _rows_by_group(frame, by, _group_order(frame, by), "g"):
        order.append(position[Int(frame.item(row, "i").to_physical())])
    return result.take(order)


def _dynamic_expected(
    frame: DataFrame, closed: String, label: String, by: List[String]
) raises -> DataFrame:
    """Dynamic windows of presorted input, groups in the unsorted input's
    first-appearance order and windows in time order."""
    var result = (
        _presorted(frame)
        .group_by_dynamic(
            "t", "2h", period="3h", closed=closed, label=label, group_by=by
        )
        .agg(_aggregates())
    )
    return result.take(_rows_by_group(result, by, _group_order(frame, by), "g"))


def test_time_windows_accept_an_unsorted_index() raises:
    for frame in _unsorted_frames():
        for grouped in range(2):
            var by: List[String] = ["g"] if grouped else []
            for closed in [
                String("left"),
                String("right"),
                String("both"),
                String("none"),
            ]:
                for offset in [String("-2h"), String("-1h")]:
                    var expected = _rolling_expected(frame, offset, closed, by)
                    assert_frame(
                        frame.rolling(
                            "t",
                            "2h",
                            offset=offset,
                            closed=closed,
                            group_by=by,
                        ).agg(_aggregates()),
                        expected,
                    )
                    _assert_collects(
                        frame.lazy()
                        .rolling(
                            "t",
                            "2h",
                            offset=offset,
                            closed=closed,
                            group_by=by,
                        )
                        .agg(_aggregates()),
                        expected,
                    )
                for label in [String("left"), String("datapoint")]:
                    var expected = _dynamic_expected(frame, closed, label, by)
                    assert_frame(
                        frame.group_by_dynamic(
                            "t",
                            "2h",
                            period="3h",
                            closed=closed,
                            label=label,
                            group_by=by,
                        ).agg(_aggregates()),
                        expected,
                    )
                    _assert_collects(
                        frame.lazy()
                        .group_by_dynamic(
                            "t",
                            "2h",
                            period="3h",
                            closed=closed,
                            label=label,
                            group_by=by,
                        )
                        .agg(_aggregates()),
                        expected,
                    )


def test_rolling_by_expressions_accept_an_unsorted_index() raises:
    var expressions: List[Expr] = [
        col("x").rolling_sum_by("t", "2h").alias("sum"),
        col("x").rolling_mean_by("t", "2h", closed="both").alias("mean"),
        col("x").rolling_min_by("t", "2h").alias("min"),
        col("x").rolling_max_by("t", "3h", closed="left").alias("max"),
        col("x").rolling_std_by("t", "3h").alias("std"),
        col("x").rolling_var_by("t", "2h", ddof=0).alias("var"),
        col("x").rolling_sum_by("t", "2h").over("g").alias("sum_g"),
        col("x").rolling_max_by("t", "3h").over("g").alias("max_g"),
    ]
    for frame in _unsorted_frames():
        var sorted = _presorted(frame).with_columns(expressions)
        var position = List[Int](length=frame.height(), fill=-1)
        for row in range(sorted.height()):
            position[Int(sorted.item(row, "i").to_physical())] = row
        var order = List[Int]()
        for row in range(frame.height()):
            order.append(position[Int(frame.item(row, "i").to_physical())])
        var expected = sorted.take(order)
        assert_frame(frame.with_columns(expressions), expected)
        for streaming in [False, True]:
            assert_frame(
                frame.lazy()
                .with_columns(expressions)
                .collect(streaming=streaming, engine="cpu"),
                expected,
            )


def test_lazy_time_windows_run_on_the_cpu_under_automatic_placement() raises:
    var source = _source()
    var aggregates: List[Expr] = [col("x").sum().alias("sum")]
    for rolling in [False, True]:
        var plan = (
            source.lazy()
            .rolling("t", "2h", group_by="g")
            .agg(aggregates) if rolling else source.lazy()
            .group_by_dynamic("t", "2h", group_by="g")
            .agg(aggregates)
        ).select(["t", "sum"])
        assert_true(
            plan.collect(engine="auto").equals(plan.collect(engine="cpu"))
        )


def test_time_window_counts_read_from_window_bounds() raises:
    """Counts come from each window's bounds: n rows at one time give n in
    each of n rolling windows (#1380), with or without other aggregations
    gathering rows, grouped or not, for sorted and unsorted input."""
    var n = 300
    var times = List[Int64](length=n, fill=7 * HOUR)
    var x = List[Int64](length=n, fill=1)
    var valid = List[Bool](length=n, fill=True)
    var g = List[Int64](length=n, fill=0)
    for i in range(n):
        valid[i] = i % 3 != 0
        g[i] = Int64(i % 2)
    var frame = DataFrame(
        [
            _times("t", times),
            Series("g", Column[Int64](g^)),
            Series("x", Column[Int64](x^, valid)),
        ]
    )
    var counts: List[Expr] = [
        col("x").count().alias("count"),
        col("x").null_count().alias("nulls"),
        col("x").len().alias("len"),
        row_len().alias("rows"),
    ]
    var mixed = counts.copy()
    mixed.append(col("x").sum().alias("sum"))
    for aggs in [counts.copy(), mixed.copy()]:
        var out = frame.rolling("t", "1h").agg(aggs)
        assert_equal(out.height(), n)
        for row in [0, 1, n // 2, n - 1]:
            assert_equal(out.item(row, "len").int64(), Int64(n))
            assert_equal(out.item(row, "rows").int64(), Int64(n))
            assert_equal(out.item(row, "count").int64(), Int64(n - n // 3))
            assert_equal(out.item(row, "nulls").int64(), Int64(n // 3))
        assert_true(out.column("count").dtype() == DataType.INT64)
        var lazy = frame.lazy().rolling("t", "1h").agg(aggs).collect()
        assert_frame(lazy, out)
        var grouped = frame.rolling("t", "1h", group_by=["g"]).agg(aggs)
        assert_equal(grouped.height(), n)
        assert_equal(grouped.item(0, "len").int64(), Int64(n // 2))
        assert_equal(grouped.item(0, "count").int64(), Int64(n // 2 - 50))
        assert_equal(grouped.item(0, "nulls").int64(), Int64(50))
        assert_equal(grouped.item(n - 1, "count").int64(), Int64(n // 2 - 50))
    # Overlapping dynamic windows and unsorted input: windows [t, t + 3h)
    # every hour over rows at hours 4, 0, 2, 1 with x null at hour 2.
    var unsorted = DataFrame(
        [
            _times("t", [4 * HOUR, 0, 2 * HOUR, HOUR]),
            Series("x", Column[Int64]([1, 1, 1, 1], [True, True, False, True])),
        ]
    )
    for aggs in [counts.copy(), mixed.copy()]:
        var out = unsorted.group_by_dynamic("t", "1h", period="3h").agg(aggs)
        _assert_ints(out, "t", [0, HOUR, 2 * HOUR, 3 * HOUR, 4 * HOUR])
        _assert_ints(out, "len", [3, 2, 2, 1, 1])
        _assert_ints(out, "count", [2, 1, 1, 1, 1])
        _assert_ints(out, "nulls", [1, 1, 1, 0, 0])
        # Windows that do not overlap: counts read each window's rows.
        var single = unsorted.group_by_dynamic("t", "1h").agg(aggs)
        _assert_ints(single, "t", [0, HOUR, 2 * HOUR, 4 * HOUR])
        _assert_ints(single, "len", [1, 1, 1, 1])
        _assert_ints(single, "count", [1, 1, 0, 1])
        _assert_ints(single, "nulls", [0, 0, 1, 0])
        var rolled = unsorted.rolling("t", "2h").agg(aggs)
        # Rows keep input order: windows (t - 2h, t].
        _assert_ints(rolled, "t", [4 * HOUR, 0, 2 * HOUR, HOUR])
        _assert_ints(rolled, "len", [1, 1, 2, 2])
        _assert_ints(rolled, "count", [1, 1, 1, 2])


def _assert_floats(
    frame: DataFrame, name: String, values: List[Float64], valid: List[Bool]
) raises:
    assert_equal(frame.height(), len(values))
    for row in range(len(values)):
        var cell = frame.item(row, name)
        assert_equal(cell.is_null(), not valid[row])
        if not valid[row]:
            continue
        if values[row] != values[row]:
            assert_true(cell.float64() != cell.float64())
        else:
            assert_equal(cell.float64(), values[row])


def test_overlapping_windows_reduce_from_bounds() raises:
    """Sums, means, minimums and maximums of overlapping windows, read
    from window bounds: nulls skipped, NaN propagating through sums and
    ignored by extremes, all-null windows null."""
    var nan = Float64(0) / Float64(0)
    var frame = DataFrame(
        [
            _times("t", [0, HOUR, 2 * HOUR, 3 * HOUR]),
            Series(
                "x",
                Column[Float64]([1.5, 0, nan, -2.0], [True, False, True, True]),
            ),
            Series(
                "y", Column[Int64]([5, 0, -3, 7], [True, False, True, True])
            ),
            Series(
                "z", Column[Int64]([0, 0, 1, 2], [False, False, True, True])
            ),
        ]
    )
    var aggs: List[Expr] = [
        col("x").sum().alias("xs"),
        col("x").mean().alias("xm"),
        col("x").min().alias("xmin"),
        col("x").max().alias("xmax"),
        col("y").sum().alias("ys"),
        col("y").mean().alias("ym"),
        col("y").min().alias("ymin"),
        col("y").max().alias("ymax"),
        col("z").min().alias("zmin"),
        col("y").count().alias("yc"),
        col("y").var().alias("yv"),
        col("y").var(0).alias("yv0"),
        col("y").std().alias("ysd"),
    ]
    # Windows [t - 2h, t]: {0}, {0, 1}, {0, 1, 2}, {1, 2, 3}.
    var out = frame.rolling("t", "2h", closed="both").agg(aggs)
    var all: List[Bool] = [True, True, True, True]
    _assert_floats(out, "xs", [1.5, 1.5, nan, nan], all)
    _assert_floats(out, "xm", [1.5, 1.5, nan, nan], all)
    _assert_floats(out, "xmin", [1.5, 1.5, 1.5, -2.0], all)
    _assert_floats(out, "xmax", [1.5, 1.5, 1.5, -2.0], all)
    _assert_ints(out, "ys", [5, 5, 2, 4])
    _assert_floats(out, "ym", [5.0, 5.0, 1.0, 2.0], all)
    _assert_ints(out, "ymin", [5, 5, -3, -3])
    _assert_ints(out, "ymax", [5, 5, 5, 7])
    _assert_ints(out, "yc", [1, 1, 2, 2])
    assert_true(out.item(0, "zmin").is_null())
    assert_true(out.item(1, "zmin").is_null())
    assert_equal(out.item(2, "zmin").int64(), 1)
    assert_equal(out.item(3, "zmin").int64(), 1)
    _assert_floats(out, "yv", [0, 0, 32.0, 50.0], [False, False, True, True])
    _assert_floats(out, "yv0", [0.0, 0.0, 16.0, 25.0], all)
    assert_true(out.item(2, "ysd").float64() > 5.6568542)
    assert_true(out.item(2, "ysd").float64() < 5.6568543)
    assert_true(out.column("ys").dtype() == DataType.INT64)
    assert_true(out.column("xm").dtype() == DataType.FLOAT64)
    assert_frame(
        frame.lazy()
        .rolling("t", "2h", closed="both")
        .agg(aggs)
        .collect(engine="cpu"),
        out,
    )


def test_window_reductions_of_row_expressions_and_decimals() raises:
    """A reduction of an expression of the row (`(a / b).null_count()`) is
    the reduction of that expression computed once per row, and a
    decimal's minimum and maximum are those of its values, on windows
    that overlap heavily (read from the window bounds) and on windows
    that do not, eager and lazy, on one worker and on eight."""
    var times = List[Int64]()
    var a = List[Int64]()
    var b = List[Int64]()
    var b_valid = List[Bool]()
    var d = List[Int64]()
    var g = List[Int64]()
    var w = List[Int128]()
    for row in range(60):
        g.append(Int64(row % 2))
        w.append(Int128((row * 53) % 97) * 1000003 - 40000000)
        times.append(Int64(row // 3) * 600000)
        a.append(Int64((row * 7) % 11) - 5)
        b.append(Int64(row % 4))
        b_valid.append(row % 5 != 2)
        d.append(Int64((row * 37) % 101) * 13 - 600)
    var frame = DataFrame(
        [
            _times("t", times),
            Series("g", Column[Int64](g^)),
            Series("a", Column[Int64](a^)),
            Series("b", Column[Int64](b^, b_valid)),
            Series("d", Column[Int64](d^)).with_dtype(
                DataType.decimal(10, 2, 64)
            ),
            Series("w", Column[Int128](w^)).with_dtype(
                DataType.decimal(30, 2, 128)
            ),
        ]
    )
    var aggs: List[Expr] = [
        (col("a") / col("b")).null_count().alias("q"),
        (col("a") * 2).sum().alias("s"),
        (col("a") + col("b")).min().alias("lo"),
        (col("a") - col("b")).max().alias("hi"),
        (col("a") * col("b")).count().alias("c"),
        (col("a").cast(DataType.FLOAT64) * 0.5).std().alias("sd"),
        col("d").min().alias("dmin"),
        col("d").max().alias("dmax"),
        col("w").min().alias("wmin"),
        col("w").max().alias("wmax"),
    ]
    var computed = frame.with_columns(
        [
            (col("a") / col("b")).alias("q_in"),
            (col("a") * 2).alias("s_in"),
            (col("a") + col("b")).alias("lo_in"),
            (col("a") - col("b")).alias("hi_in"),
            (col("a") * col("b")).alias("c_in"),
            (col("a").cast(DataType.FLOAT64) * 0.5).alias("sd_in"),
            col("d").cast(DataType.FLOAT64).alias("d_in"),
            col("w").cast(DataType.FLOAT64).alias("w_in"),
        ]
    )
    var plain: List[Expr] = [
        col("q_in").null_count().alias("q"),
        col("s_in").sum().alias("s"),
        col("lo_in").min().alias("lo"),
        col("hi_in").max().alias("hi"),
        col("c_in").count().alias("c"),
        col("sd_in").std().alias("sd"),
        col("d_in").min().alias("dmin"),
        col("d_in").max().alias("dmax"),
        col("w_in").min().alias("wmin"),
        col("w_in").max().alias("wmax"),
    ]
    for threads in ["1", "8"]:
        var workers = ScopedEnvironment("DATAFRAME_THREADS", threads)
        # Six hours over rows ten minutes apart overlap heavily; ten
        # minutes hold one time's rows.
        for period in ["6h", "10m"]:
            var expected = computed.rolling("t", period, group_by=["g"]).agg(
                plain
            )
            var eager = frame.rolling("t", period, group_by=["g"]).agg(aggs)
            var lazy = (
                frame.lazy()
                .rolling("t", period, group_by=["g"])
                .agg(aggs)
                .collect()
            )
            var results = List[DataFrame]()
            results.append(eager^)
            results.append(lazy^)
            for result in results:
                assert_true(result.column("dmin").dtype().is_decimal())
                var floats = result.with_columns(
                    [
                        col("dmin").cast(DataType.FLOAT64),
                        col("dmax").cast(DataType.FLOAT64),
                        col("wmin").cast(DataType.FLOAT64),
                        col("wmax").cast(DataType.FLOAT64),
                    ]
                )
                assert_frame(floats, expected)
        _ = workers^


def test_gathered_window_aggregations_run_in_batches() raises:
    """Aggregations without a bounds form (median, n_unique, first) over
    windows holding many times the input's rows in all run in batches of
    windows and give each window's own answer."""
    var n = 200
    var times = List[Int64](length=n, fill=0)
    var x = List[Int64](length=n, fill=0)
    for i in range(n):
        times[i] = Int64(i // 50) * HOUR
        x[i] = Int64(i)
    var frame = DataFrame([_times("t", times), Series("x", Column[Int64](x^))])
    var aggs: List[Expr] = [
        col("x").median().alias("med"),
        col("x").n_unique().alias("nu"),
        col("x").first().alias("first"),
    ]
    # Windows (t - 2h, t]: rows of the same and the previous hour.
    var out = frame.rolling("t", "2h").agg(aggs)
    assert_equal(out.height(), n)
    for row in [0, 49, 50, 120, 199]:
        var hour = row // 50
        var lo = 0 if hour == 0 else (hour - 1) * 50
        var hi = (hour + 1) * 50
        assert_equal(out.item(row, "nu").int64(), Int64(hi - lo))
        assert_equal(out.item(row, "first").int64(), Int64(lo))
        assert_equal(out.item(row, "med").float64(), Float64(lo + hi - 1) / 2.0)
    assert_frame(
        frame.lazy().rolling("t", "2h").agg(aggs).collect(engine="cpu"), out
    )


def _check_dynamic(
    frame: DataFrame,
    every: String,
    period: Optional[String],
    offset: Optional[String],
    closed: String,
    labels: List[Int64],
    sums: List[Int64],
) raises:
    var aggs: List[Expr] = [col("x").sum().alias("s")]
    var eager = frame.group_by_dynamic(
        "t", every, period=period, offset=offset, closed=closed
    ).agg(aggs)
    _assert_ints(eager, "t", labels)
    _assert_ints(eager, "s", sums)
    var lazy = (
        frame.lazy()
        .group_by_dynamic(
            "t", every, period=period, offset=offset, closed=closed
        )
        .agg(aggs)
        .collect(engine="cpu")
    )
    assert_frame(lazy, eager)


def test_dynamic_windows_step_over_empty_intervals() raises:
    """Two rows a day apart with one-microsecond windows: the windows that
    hold a row come out without visiting the ~8.6e10 empty ones between
    them (#1383), with boundaries, overlaps and offsets as before."""
    var day = Int64(86400) * 1000000
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([0, day])).with_dtype(
                DataType.datetime("us")
            ),
            Series("x", Column[Int64]([1, 2])),
        ]
    )
    var aggs: List[Expr] = [col("x").sum().alias("s")]

    _check_dynamic(frame, "1us", None, None, "left", [0, day], [1, 2])
    _check_dynamic(
        frame,
        "1us",
        String("3us"),
        None,
        "left",
        [0, day - 2, day - 1, day],
        [1, 2, 2, 2],
    )
    _check_dynamic(
        frame,
        "1us",
        String("1us"),
        None,
        "both",
        [0, day - 1, day],
        [1, 2, 2],
    )
    _check_dynamic(frame, "1us", None, None, "right", [-1, day - 1], [1, 2])
    _check_dynamic(
        frame,
        "2us",
        String("5us"),
        None,
        "none",
        [-2, day - 4, day - 2],
        [1, 2, 2],
    )
    _check_dynamic(
        frame,
        "1us",
        String("3us"),
        String("-7us"),
        "left",
        [-2, -1, 0, day - 2, day - 1, day],
        [1, 1, 1, 2, 2, 2],
    )
    _check_dynamic(frame, "3us", String("2us"), String("1us"), "left", [], [])
    # Grouped: each group steps over its own gap.
    var grouped = frame.vstack(frame).hstack(
        DataFrame([Series("g", Column[Int64]([0, 0, 1, 1]))])
    )
    var out = grouped.group_by_dynamic("t", "1us", group_by=["g"]).agg(aggs)
    _assert_ints(out, "t", [0, day, 0, day])
    _assert_ints(out, "s", [1, 2, 1, 2])


def test_calendar_window_starts_count_from_the_origin() raises:
    """Monthly windows start whole months after the first window, not a
    month after the previous one, so a month-end clamp is not carried on:
    Jan 30, Feb 29, Mar 30, Apr 30 (not Mar 29, Apr 29)."""
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([18291, 18351, 18382])).with_dtype(
                DataType.DATE
            ),
            Series("x", Column[Int64]([1, 2, 3])),
        ]
    )
    var aggs: List[Expr] = [col("x").sum().alias("s")]
    var eager = frame.group_by_dynamic(
        "t", "1mo", period="1d", offset="29d"
    ).agg(aggs)
    _assert_ints(eager, "t", [18291, 18351, 18382])
    _assert_ints(eager, "s", [1, 2, 3])
    var lazy = (
        frame.lazy()
        .group_by_dynamic("t", "1mo", period="1d", offset="29d")
        .agg(aggs)
        .collect(engine="cpu")
    )
    assert_frame(lazy, eager)


def _crossed_source() raises -> DataFrame:
    """Tied times; f holds NaN and a null; g a categorical with ""; d
    Dates with nulls."""
    var nan = Float64(0) / Float64(0)
    var d: List[Int64] = [0, 0, 0, 3, 0, 5]
    return DataFrame(
        [
            _times("t", [0, 0, 30000, 30000, 50000, 50000]),
            Series(
                "f",
                Column[Float64](
                    [1.0, nan, nan, 0, 2.0, 1.0],
                    [True, True, True, False, True, True],
                ),
            ),
            Series("g", StringColumn(["", "a", "", "", "a", ""])).cast(
                DataType.CATEGORICAL
            ),
            Series(
                "d", Column[Int64](d^, [True, False, False, True, False, True])
            ).with_dtype(DataType.DATE),
        ]
    )


def test_dynamic_counts_after_a_filtered_cross_join_with_tied_times() raises:
    """Issue #1530's plan: a cross join filtered by `!=` on a float column,
    a stable sort on a tied time, then overlapping windows by a
    categorical. NaN equals NaN and a null comparison drops the row, so
    16 of the 36 pairs remain. Polars 2.0 gives the counts below."""
    var source = _crossed_source()
    var aggs: List[Expr] = [
        col("d").null_count().alias("nulls"),
        col("d").count().alias("values"),
        row_len().alias("rows"),
    ]
    var expected = DataFrame(
        [
            Series("g", StringColumn(["", "", "", "a", "a", "a"])),
            _times("t_right", [0, 30000, 50000, 0, 30000, 50000]),
            Series("nulls", Column[Int64]([3, 2, 2, 7, 4, 3])),
            Series("values", Column[Int64]([6, 4, 2, 0, 0, 0])),
            Series("rows", Column[Int64]([9, 6, 4, 7, 4, 3])),
        ]
    )
    for threads in ["1", "8"]:
        var workers = ScopedEnvironment("DATAFRAME_THREADS", threads)
        var crossed = source.join(source, how="cross").filter(
            col("f") != col("f_right")
        )
        assert_equal(crossed.height(), 16)
        var eager = (
            crossed.sort(["t_right"], maintain_order=True)
            .group_by_dynamic(
                "t_right",
                "30s",
                period="6h",
                closed="right",
                label="datapoint",
                group_by=["g"],
            )
            .agg(aggs)
        )
        var plan = (
            source.lazy()
            .join(source.lazy(), how="cross")
            .filter(col("f") != col("f_right"))
            .sort(["t_right"], maintain_order=True)
            .group_by_dynamic(
                "t_right",
                "30s",
                period="6h",
                closed="right",
                label="datapoint",
                group_by=["g"],
            )
            .agg(aggs)
        )
        var results: List[DataFrame] = [eager.copy()]
        for optimize in [False, True]:
            results.append(plan.collect(optimize=optimize, engine="cpu"))
        for result in results:
            assert_frame_unordered(
                result.with_column(result.column("g").cast(DataType.STRING)),
                expected,
            )
        _ = workers^


def _texts(name: String, values: List[String]) raises -> Series:
    """Strings with "~" standing for null."""
    var valid = List[Bool](capacity=len(values))
    for value in values:
        valid.append(value != "~")
    return Series(name, StringColumn(values.copy(), valid))


def _check_rolling_ends(
    frame: DataFrame,
    period: String,
    offset: String,
    closed: String,
    first: List[String],
    last: List[String],
    first_valid: List[String],
    last_valid: List[String],
    rows: List[Int64],
    nulls: List[Int64],
    shifted: List[Int64],
) raises:
    """Rolling windows of `frame` by g against Polars' answers, eager and
    under every lazy setting."""
    var aggs: List[Expr] = [
        col("x").first().alias("f"),
        col("x").last().alias("l"),
        col("x").first(ignore_nulls=True).alias("fv"),
        col("x").last(ignore_nulls=True).alias("lv"),
        row_len().alias("n"),
        col("x").null_count().alias("nc"),
        col("y").shift(1).sum().alias("ss"),
    ]
    var expected = DataFrame(
        [
            frame.column("g"),
            frame.column("t"),
            _texts("f", first),
            _texts("l", last),
            _texts("fv", first_valid),
            _texts("lv", last_valid),
            Series("n", Column[Int64](rows.copy())),
            Series("nc", Column[Int64](nulls.copy())),
            Series("ss", Column[Int64](shifted.copy())),
        ]
    )
    var eager = frame.rolling(
        "t", period, offset=offset, closed=closed, group_by=["g"]
    ).agg(aggs)
    assert_frame(eager, expected)
    _assert_collects(
        frame.lazy()
        .rolling("t", period, offset=offset, closed=closed, group_by=["g"])
        .agg(aggs),
        expected,
    )


def test_rolling_offsets_and_empty_windows_match_polars() raises:
    """Rolling windows with negative offsets, offsets past the period and
    empty windows, over duplicate times out of order within each group:
    first and last values (with and without nulls skipped), counts and a
    sum of a shift taken within each window, as Polars gives them. Windows
    that overlap heavily read first and last values from their bounds;
    windows that do not gather their rows; both agree with Polars."""
    var frame = DataFrame(
        [
            _times(
                "t",
                [3 * HOUR, HOUR, 0, HOUR, 7 * HOUR, 3 * HOUR, 0],
            ),
            Series("g", Column[Int64]([0, 0, 0, 0, 0, 1, 1])),
            _texts("x", ["d", "~", "a", "c", "e", "p", "~"]),
            Series("y", Column[Int64]([4, 2, 1, 3, 5, 10, 20])),
        ]
    )
    # [t - 1h, t + 1h], open: duplicates at 1h see each other.
    _check_rolling_ends(
        frame,
        "2h",
        "-1h",
        "none",
        ["d", "~", "a", "~", "e", "p", "~"],
        ["d", "c", "a", "c", "e", "p", "~"],
        ["d", "c", "a", "c", "e", "p", "~"],
        ["d", "c", "a", "c", "e", "p", "~"],
        [1, 2, 1, 2, 1, 1, 1],
        [0, 1, 0, 1, 0, 0, 1],
        [0, 2, 0, 2, 0, 0, 0],
    )
    _check_rolling_ends(
        frame,
        "2h",
        "-1h",
        "both",
        ["d", "a", "a", "a", "e", "p", "~"],
        ["d", "c", "c", "c", "e", "p", "~"],
        ["d", "a", "a", "a", "e", "p", "~"],
        ["d", "c", "c", "c", "e", "p", "~"],
        [1, 3, 3, 3, 1, 1, 1],
        [0, 1, 1, 1, 0, 0, 1],
        [0, 3, 3, 3, 0, 0, 0],
    )
    # An offset past the period: windows wholly before each row's time,
    # most of them empty.
    _check_rolling_ends(
        frame,
        "1h",
        "-3h",
        "right",
        ["~", "~", "~", "~", "~", "~", "~"],
        ["c", "~", "~", "~", "~", "~", "~"],
        ["c", "~", "~", "~", "~", "~", "~"],
        ["c", "~", "~", "~", "~", "~", "~"],
        [2, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [2, 0, 0, 0, 0, 0, 0],
    )
    _check_rolling_ends(
        frame,
        "2h",
        "-5h",
        "both",
        ["a", "~", "~", "~", "d", "~", "~"],
        ["a", "~", "~", "~", "d", "~", "~"],
        ["a", "~", "~", "~", "d", "~", "~"],
        ["a", "~", "~", "~", "d", "~", "~"],
        [1, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
    )
    # A positive offset: windows wholly after each row's time.
    _check_rolling_ends(
        frame,
        "1h",
        "1h",
        "left",
        ["~", "~", "~", "~", "~", "~", "~"],
        ["~", "~", "c", "~", "~", "~", "~"],
        ["~", "~", "c", "~", "~", "~", "~"],
        ["~", "~", "c", "~", "~", "~", "~"],
        [0, 0, 2, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0],
        [0, 0, 2, 0, 0, 0, 0],
    )
    # [t - 1h, t): only rows one hour earlier.
    _check_rolling_ends(
        frame,
        "1h",
        "-1h",
        "left",
        ["~", "a", "~", "a", "~", "~", "~"],
        ["~", "a", "~", "a", "~", "~", "~"],
        ["~", "a", "~", "a", "~", "~", "~"],
        ["~", "a", "~", "a", "~", "~", "~"],
        [0, 1, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
    )
    # Every window holds its whole group (#1637's shape).
    _check_rolling_ends(
        frame,
        "3d",
        "-1d",
        "none",
        ["a", "a", "a", "a", "a", "~", "~"],
        ["e", "e", "e", "e", "e", "p", "p"],
        ["a", "a", "a", "a", "a", "p", "p"],
        ["e", "e", "e", "e", "e", "p", "p"],
        [5, 5, 5, 5, 5, 2, 2],
        [1, 1, 1, 1, 1, 1, 1],
        [10, 10, 10, 10, 10, 20, 20],
    )


def test_rolling_ends_of_whole_group_windows_read_bounds() raises:
    """#1637: windows that each hold every row of their group (a 3d period
    over rows at most 17 hours apart, offset -1d, closed none) give each
    group's first and last value in time order, with and without nulls
    skipped, for any column type, eager and lazy. These are read from
    each window's bounds, so n windows of n rows cost O(n), not O(n^2)
    rows gathered."""
    var n = 4000
    var times = List[Int64](capacity=n)
    var g = List[Int64](capacity=n)
    var s = List[String](capacity=n)
    var valid = List[Bool](capacity=n)
    var v = List[Int64](capacity=n)
    for i in range(n):
        # Out of order within each group, with repeated times: group k
        # has its earliest time at row k and its latest at row n - 2 + k.
        var step = (i * 7919) % (n // 2)
        if i < 2:
            step = 0
        elif i >= n - 2:
            step = n // 2
        times.append(Int64(step) * 3000)
        g.append(Int64(i % 2))
        s.append(String(i))
        valid.append(i >= 2 and i < n - 2)
        v.append(Int64(i))
    var frame = DataFrame(
        [
            _times("t", times),
            Series("g", Column[Int64](g^)),
            Series("s", StringColumn(s, valid)),
            Series("v", Column[Int64](v^)),
        ]
    )
    var aggs: List[Expr] = [
        col("s").first().alias("f"),
        col("s").last().alias("l"),
        col("s").first(ignore_nulls=True).alias("fv"),
        col("s").last(ignore_nulls=True).alias("lv"),
        col("v").first().alias("vf"),
        (col("v") * 2).last().alias("vl"),
        col("s").null_count().alias("nc"),
    ]
    var eager = frame.rolling(
        "t", "3d", offset=String("-1d"), closed="none", group_by=["g"]
    ).agg(aggs)
    assert_equal(eager.height(), n)
    # The nulls are the first and last rows in time order; nulls skipped,
    # the next earliest and latest rows that hold a value.
    # Output rows come group by group, each in input row order.
    for row in [0, 1, 2, n // 2 - 1, n // 2, n // 2 + 1, n - 1]:
        var k = 0 if row < n // 2 else 1
        assert_true(eager.item(row, "f").is_null())
        assert_true(eager.item(row, "l").is_null())
        assert_equal(eager.item(row, "vf").int64(), Int64(k))
        assert_equal(eager.item(row, "vl").int64(), Int64(2 * (n - 2 + k)))
        assert_equal(eager.item(row, "nc").int64(), Int64(2))
    var lazy = (
        frame.lazy()
        .rolling("t", "3d", offset=String("-1d"), closed="none", group_by="g")
        .agg(aggs)
        .collect(engine="cpu")
    )
    assert_frame(lazy, eager)
    # The skipped-null answers are the same row in every window of a
    # group, and match the gathered reduction of the group's rows.
    var whole = (
        frame.sort(["t"], maintain_order=True)
        .group_by(["g"], maintain_order=True)
        .agg(
            [
                col("s").first(ignore_nulls=True).alias("fv"),
                col("s").last(ignore_nulls=True).alias("lv"),
            ]
        )
    )
    for row in [0, 1, n // 2, n - 1]:
        var k = 0 if row < n // 2 else 1
        assert_equal(
            eager.item(row, "fv").string(), whole.item(k, "fv").string()
        )
        assert_equal(
            eager.item(row, "lv").string(), whole.item(k, "lv").string()
        )


def _bit_aggregates(name: String) -> List[Expr]:
    return [
        col(name).bitwise_and().alias("and"),
        col(name).bitwise_or().alias("or"),
        col(name).bitwise_xor().alias("xor"),
    ]


def test_overlapping_windows_fold_bits_from_bounds() raises:
    """#1891: bitwise and, or and exclusive or of overlapping windows, read
    from window bounds: nulls skipped, a window with no value null, the
    column's type kept (a signed value's sign bits, an unsigned value's
    top bit, a Boolean), for a column and for an expression of the row,
    eager and lazy."""
    var top = UInt64(1) << 63
    var frame = DataFrame(
        [
            _times("t", [0, HOUR, 2 * HOUR, 3 * HOUR]),
            Series(
                "y", Column[Int64]([5, 0, -3, 7], [True, False, True, True])
            ),
            Series("z", Column[Int8]([0, 0, 1, 2], [False, False, True, True])),
            Series("u", Column[UInt64]([top, 1, top + 2, 4])),
        ]
    ).with_columns([(col("y") > 2).alias("b")])
    var aggs: List[Expr] = [
        col("y").bitwise_and().alias("yand"),
        col("y").bitwise_or().alias("yor"),
        col("y").bitwise_xor().alias("yxor"),
        col("z").bitwise_and().alias("zand"),
        col("z").bitwise_or().alias("zor"),
        col("z").bitwise_xor().alias("zxor"),
        col("u").bitwise_and().alias("uand"),
        col("u").bitwise_or().alias("uor"),
        col("u").bitwise_xor().alias("uxor"),
        col("b").bitwise_and().alias("band"),
        col("b").bitwise_or().alias("bor"),
        col("b").bitwise_xor().alias("bxor"),
        (col("y") + 1).bitwise_or().alias("lifted"),
        (col("y") > 2).bitwise_and().alias("lifted_bool"),
    ]
    # Windows [t - 2h, t]: {0}, {0, 1}, {0, 1, 2}, {1, 2, 3}.
    var out = frame.rolling("t", "2h", closed="both").agg(aggs)
    _assert_ints(out, "yand", [5, 5, 5, 5])
    _assert_ints(out, "yor", [5, 5, -3, -1])
    _assert_ints(out, "yxor", [5, 5, -8, -6])
    _assert_ints(out, "lifted", [6, 6, -2, -2])
    for row in range(2):
        for name in [String("zand"), String("zor"), String("zxor")]:
            assert_true(out.item(row, name).is_null())
    assert_equal(out.item(2, "zand").int8(), 1)
    assert_equal(out.item(3, "zand").int8(), 0)
    assert_equal(out.item(3, "zor").int8(), 3)
    assert_equal(out.item(3, "zxor").int8(), 3)
    var uand: List[UInt64] = [top, 0, 0, 0]
    var uor: List[UInt64] = [top, top + 1, top + 3, top + 7]
    var uxor: List[UInt64] = [top, top + 1, 3, top + 7]
    var band: List[Bool] = [True, True, False, False]
    var bxor: List[Bool] = [True, True, True, True]
    for row in range(4):
        assert_equal(out.item(row, "uand").uint64(), uand[row])
        assert_equal(out.item(row, "uor").uint64(), uor[row])
        assert_equal(out.item(row, "uxor").uint64(), uxor[row])
        assert_equal(out.item(row, "band").bool(), band[row])
        assert_equal(out.item(row, "bor").bool(), True)
        assert_equal(out.item(row, "bxor").bool(), bxor[row])
        assert_equal(out.item(row, "lifted_bool").bool(), band[row])
    assert_true(out.column("yor").dtype() == DataType.INT64)
    assert_true(out.column("zor").dtype() == DataType.INT8)
    assert_true(out.column("uxor").dtype() == DataType.UINT64)
    assert_true(out.column("band").dtype() == DataType.BOOL)
    assert_frame(
        frame.lazy()
        .rolling("t", "2h", closed="both")
        .agg(aggs)
        .collect(engine="cpu"),
        out,
    )
    # Calendar windows of three hours every hour: {0}, {0, 1}, {0, 1, 2},
    # {1, 2, 3}, {2, 3}, {3} by their starts from -2h to 3h.
    var dynamic = frame.group_by_dynamic(
        "t", "1h", period=String("3h"), offset=String("-2h")
    ).agg(_bit_aggregates("y"))
    _assert_ints(dynamic, "and", [5, 5, 5, 5, 5, 7])
    _assert_ints(dynamic, "or", [5, 5, -3, -1, -1, 7])
    _assert_ints(dynamic, "xor", [5, 5, -8, -6, -6, 7])
    assert_frame(
        frame.lazy()
        .group_by_dynamic("t", "1h", period=String("3h"), offset=String("-2h"))
        .agg(_bit_aggregates("y"))
        .collect(engine="cpu"),
        dynamic,
    )


def test_rolling_bit_folds_match_a_model_of_every_window() raises:
    """#1891: rolling bitwise reductions against each window's rows folded
    one by one, over groups whose times repeat and are out of order, with
    nulls, for windows from a few rows (gathered) to every row of the
    group (read from bounds), each side closed or open, behind, around
    and ahead of the row."""
    var n = 240
    var times = List[Int64](capacity=n)
    var g = List[Int64](capacity=n)
    var x = List[Int8](capacity=n)
    var valid = List[Bool](capacity=n)
    var state = UInt64(2463534242)
    for i in range(n):
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        times.append(Int64(Int((state >> 8) % 60)) * HOUR)
        g.append(Int64(i % 3))
        x.append((state >> 24).cast[DType.int8]())
        # A run of nulls leaves some windows with no value.
        valid.append(state % 5 != 0 and (i < 30 or i >= 90))
    var frame = DataFrame(
        [
            _times("t", times),
            Series("g", Column[Int64](g.copy())),
            Series("x", Column[Int8](x.copy(), valid.copy())),
        ]
    )
    # Output rows come group by group, each in input row order.
    var rows = List[Int](capacity=n)
    for k in range(3):
        for i in range(k, n, 3):
            rows.append(i)
    var empty = 0
    for period in [1, 7, 400]:
        for offset in [-period, 2]:
            for closed in [
                String("left"),
                String("right"),
                String("both"),
                String("none"),
            ]:
                var eager = frame.rolling(
                    "t",
                    String(period) + "h",
                    offset=String(offset) + "h",
                    closed=closed,
                    group_by=["g"],
                ).agg(_bit_aggregates("x"))
                assert_frame(
                    frame.lazy()
                    .rolling(
                        "t",
                        String(period) + "h",
                        offset=String(offset) + "h",
                        closed=closed,
                        group_by="g",
                    )
                    .agg(_bit_aggregates("x"))
                    .collect(engine="cpu"),
                    eager,
                )
                assert_equal(eager.height(), n)
                var left = closed == "left" or closed == "both"
                var right = closed == "right" or closed == "both"
                for r in range(n):
                    var i = rows[r]
                    var low = times[i] + Int64(offset) * HOUR
                    var high = low + Int64(period) * HOUR
                    var all = Int8(-1)
                    var some = Int8(0)
                    var odd = Int8(0)
                    var seen = False
                    for j in range(i % 3, n, 3):
                        if not valid[j]:
                            continue
                        if times[j] < low or (times[j] == low and not left):
                            continue
                        if times[j] > high or (times[j] == high and not right):
                            continue
                        all &= x[j]
                        some |= x[j]
                        odd ^= x[j]
                        seen = True
                    assert_equal(eager.item(r, "and").is_null(), not seen)
                    assert_equal(eager.item(r, "or").is_null(), not seen)
                    assert_equal(eager.item(r, "xor").is_null(), not seen)
                    if not seen:
                        empty += 1
                        continue
                    assert_equal(eager.item(r, "and").int8(), all)
                    assert_equal(eager.item(r, "or").int8(), some)
                    assert_equal(eager.item(r, "xor").int8(), odd)
    assert_true(empty > 0)


def test_calendar_window_bit_folds_match_their_bits_reduced_apart() raises:
    """#1891: over month-long windows of many rows each (a day behind each
    row for `rolling`, a day apart for `group_by_dynamic`), the folded
    bits equal each bit reduced on its own: a bit is set in the `or` when
    its maximum is 1, in the `and` when its minimum is 1, and in the
    exclusive or when its sum is odd."""
    var day = Int64(24 * HOUR)
    var n = 1500
    var times = List[Int64](capacity=n)
    var x = List[Int64](capacity=n)
    var valid = List[Bool](capacity=n)
    var state = UInt64(88172645463325252)
    for i in range(n):
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        times.append(Int64(i // 10) * day)
        # Mostly-set and mostly-clear bits, so that `and` and `or` both
        # take each value over windows of hundreds of rows.
        var value = Int64(Int((state >> 16) % 256))
        if (state >> 40) % 256 != 0:
            value = (value | 0xF0) & 0xF3
        x.append(value)
        valid.append(state % 6 != 0 and (i < 300 or i >= 700))
    var frame = DataFrame(
        [_times("t", times), Series("x", Column[Int64](x^, valid^))]
    )
    var aggs = _bit_aggregates("x")
    aggs.append(col("x").count().alias("count"))
    for b in range(8):
        var bit = (col("x") // (1 << b)) % 2
        aggs.append(bit.max().alias("max" + String(b)))
        aggs.append(bit.min().alias("min" + String(b)))
        aggs.append(bit.sum().alias("sum" + String(b)))
    for dynamic in range(2):
        for closed in [String("left"), String("both"), String("none")]:
            for offset in [String("-1d"), String("-1mo"), String("3d")]:
                var eager: DataFrame
                var lazy: DataFrame
                if dynamic:
                    eager = frame.group_by_dynamic(
                        "t",
                        "1d",
                        period=String("1mo"),
                        offset=offset,
                        closed=closed,
                    ).agg(aggs)
                    lazy = (
                        frame.lazy()
                        .group_by_dynamic(
                            "t",
                            "1d",
                            period=String("1mo"),
                            offset=offset,
                            closed=closed,
                        )
                        .agg(aggs)
                        .collect(engine="cpu")
                    )
                else:
                    eager = frame.rolling(
                        "t", "1mo", offset=offset, closed=closed
                    ).agg(aggs)
                    lazy = (
                        frame.lazy()
                        .rolling("t", "1mo", offset=offset, closed=closed)
                        .agg(aggs)
                        .collect(engine="cpu")
                    )
                assert_frame(lazy, eager)
                var nulls = 0
                var distinct_and = 0
                for row in range(eager.height()):
                    if eager.item(row, "count").int64() == 0:
                        nulls += 1
                        assert_true(eager.item(row, "and").is_null())
                        assert_true(eager.item(row, "or").is_null())
                        assert_true(eager.item(row, "xor").is_null())
                        continue
                    var all = Int64(0)
                    var some = Int64(0)
                    var odd = Int64(0)
                    for b in range(8):
                        var one = Int64(1) << Int64(b)
                        all += one * eager.item(row, "min" + String(b)).int64()
                        some += one * eager.item(row, "max" + String(b)).int64()
                        odd += one * (
                            eager.item(row, "sum" + String(b)).int64() % 2
                        )
                    assert_equal(eager.item(row, "and").int64(), all)
                    assert_equal(eager.item(row, "or").int64(), some)
                    assert_equal(eager.item(row, "xor").int64(), odd)
                    if all != 0:
                        distinct_and += 1
                assert_true(distinct_and > 0)
                if not dynamic and offset == "3d":
                    # Windows ahead of the last rows hold none.
                    assert_true(nulls > 0)


def _int_lists(
    name: String,
    offsets: List[Int64],
    items: List[Int64],
    nulls: List[Int] = List[Int](),
) raises -> Series:
    """A list column of Int64: `items` cut at `offsets`, null at the
    item positions in `nulls`."""
    var valid = List[Bool](length=len(items), fill=True)
    for at in nulls:
        valid[at] = False
    return Series(
        name,
        ListColumn(
            offsets.copy(), Series("item", Column[Int64](items.copy(), valid))
        ),
    )


def _float_lists(
    name: String,
    offsets: List[Int64],
    items: List[Float64],
    nulls: List[Int] = List[Int](),
) raises -> Series:
    """A list column of Float64: `items` cut at `offsets`, null at the
    item positions in `nulls`."""
    var valid = List[Bool](length=len(items), fill=True)
    for at in nulls:
        valid[at] = False
    return Series(
        name,
        ListColumn(
            offsets.copy(),
            Series("item", Column[Float64](items.copy(), valid)),
        ),
    )


def _window_lists_source() raises -> DataFrame:
    """Four days in order, a null value on the last."""
    return DataFrame(
        [
            Series("t", Column[Int64]([0, 1, 2, 3])).with_dtype(DataType.DATE),
            Series("x", Column[Int64]([1, 2, 3, 0], [True, True, True, False])),
            Series("g", StringColumn(["a", "a", "b", "a"])),
        ]
    )


def _days(values: List[Int64]) raises -> Series:
    return Series("t", Column[Int64](values.copy())).with_dtype(DataType.DATE)


def test_unreduced_expressions_give_a_list_per_window() raises:
    """An expression that keeps a value per row gives each window's values
    as a list, in time order, beside reductions that give one value
    (#1774). The expected values are Polars 2.0's."""
    var frame = _window_lists_source()
    var exprs: List[Expr] = [
        col("x").alias("xs"),
        col("x").cum_sum().alias("c"),
        col("x").filter(col("x") > 1).alias("f"),
        col("g").alias("gs"),
        (col("x").sum() + 1).alias("s"),
        col("x").shift(1).alias("sh"),
        col("x").head(1).alias("h"),
        (col("x") - col("x").mean()).alias("dm"),
    ]
    # Windows (t - 2d, t].
    var rolled = DataFrame(
        [
            _days([0, 1, 2, 3]),
            _int_lists("xs", [0, 1, 3, 5, 7], [1, 1, 2, 2, 3, 3, 0], [6]),
            _int_lists("c", [0, 1, 3, 5, 7], [1, 1, 3, 2, 5, 3, 0], [6]),
            _int_lists("f", [0, 0, 1, 3, 4], [2, 2, 3, 3]),
            Series(
                "gs",
                ListColumn(
                    [Int64(0), 1, 3, 5, 7],
                    Series(
                        "item",
                        StringColumn(["a", "a", "a", "a", "b", "b", "a"]),
                    ),
                ),
            ),
            Series("s", Column[Int64]([2, 4, 6, 4])),
            _int_lists(
                "sh", [0, 1, 3, 5, 7], [0, 0, 1, 0, 2, 0, 3], [0, 1, 3, 5]
            ),
            _int_lists("h", [0, 1, 2, 3, 4], [1, 1, 2, 3]),
            _float_lists(
                "dm",
                [0, 1, 3, 5, 7],
                [0.0, -0.5, 0.5, -0.5, 0.5, 0.0, 0.0],
                [6],
            ),
        ]
    )
    assert_frame(frame.rolling("t", "2d").agg(exprs), rolled)
    _assert_collects(frame.lazy().rolling("t", "2d").agg(exprs), rolled)
    # Windows [0d, 2d) and [2d, 4d).
    var dynamic = DataFrame(
        [
            _days([0, 2]),
            _int_lists("xs", [0, 2, 4], [1, 2, 3, 0], [3]),
            _int_lists("c", [0, 2, 4], [1, 3, 3, 0], [3]),
            _int_lists("f", [0, 1, 2], [2, 3]),
            Series(
                "gs",
                ListColumn(
                    [Int64(0), 2, 4],
                    Series("item", StringColumn(["a", "a", "b", "a"])),
                ),
            ),
            Series("s", Column[Int64]([4, 4])),
            _int_lists("sh", [0, 2, 4], [0, 1, 0, 3], [0, 2]),
            _int_lists("h", [0, 1, 2], [1, 3]),
            _float_lists("dm", [0, 2, 4], [-0.5, 0.5, 0.0, 0.0], [3]),
        ]
    )
    assert_frame(frame.group_by_dynamic("t", "2d").agg(exprs), dynamic)
    _assert_collects(
        frame.lazy().group_by_dynamic("t", "2d").agg(exprs), dynamic
    )


def test_window_lists_by_group_empty_windows_and_unsorted_rows() raises:
    var frame = _window_lists_source()
    var xs: List[Expr] = [col("x").alias("xs"), col("x").cum_sum().alias("c")]
    # Windows stay inside each group.
    var grouped = DataFrame(
        [
            Series("g", StringColumn(["a", "a", "a", "b"])),
            _days([0, 1, 3, 2]),
            _int_lists("xs", [0, 1, 3, 4, 5], [1, 1, 2, 0, 3], [3]),
            _int_lists("c", [0, 1, 3, 4, 5], [1, 1, 3, 0, 3], [3]),
        ]
    )
    assert_frame(frame.rolling("t", "2d", group_by="g").agg(xs), grouped)
    _assert_collects(
        frame.lazy().rolling("t", "2d", group_by="g").agg(xs), grouped
    )
    # Windows (t - 3d, t - 2d]: the first two hold no row, and give an
    # empty list.
    var late = DataFrame(
        [
            _days([0, 1, 2, 3]),
            _int_lists("xs", [0, 0, 0, 1, 2], [1, 2]),
            _int_lists("c", [0, 0, 0, 1, 2], [1, 2]),
        ]
    )
    assert_frame(frame.rolling("t", "1d", offset="-3d").agg(xs), late)
    _assert_collects(
        frame.lazy().rolling("t", "1d", offset="-3d").agg(xs), late
    )
    # Rows out of time order: each list is in time order, and the output
    # rows in input order.
    var shuffled = frame.take([3, 1, 0, 2])
    var listed = DataFrame(
        [
            _days([3, 1, 0, 2]),
            _int_lists("xs", [0, 2, 4, 5, 7], [3, 0, 1, 2, 1, 2, 3], [1]),
            _int_lists("c", [0, 2, 4, 5, 7], [3, 0, 1, 3, 1, 2, 5], [1]),
        ]
    )
    assert_frame(shuffled.rolling("t", "2d").agg(xs), listed)
    _assert_collects(shuffled.lazy().rolling("t", "2d").agg(xs), listed)
    # No rows: no windows, the same list types.
    var none = frame.clear()
    assert_frame(none.rolling("t", "2d").agg(xs), listed.head(0))
    _assert_collects(none.lazy().rolling("t", "2d").agg(xs), listed.head(0))
    assert_frame(none.group_by_dynamic("t", "2d").agg(xs), listed.head(0))


def test_a_literal_is_every_windows_value() raises:
    var frame = _window_lists_source()
    var exprs: List[Expr] = [
        lit(Int64(7)).alias("k"),
        col("x").sum().alias("s"),
        (lit(Int64(2)) * lit(Int64(3))).alias("six"),
    ]
    var rolled = DataFrame(
        [
            _days([0, 1, 2, 3]),
            Series("k", Column[Int64]([7, 7, 7, 7])),
            Series("s", Column[Int64]([1, 3, 5, 3])),
            Series("six", Column[Int64]([6, 6, 6, 6])),
        ]
    )
    assert_frame(frame.rolling("t", "2d").agg(exprs), rolled)
    _assert_collects(frame.lazy().rolling("t", "2d").agg(exprs), rolled)
    var dynamic = DataFrame(
        [
            _days([0, 2]),
            Series("k", Column[Int64]([7, 7])),
            Series("s", Column[Int64]([3, 3])),
            Series("six", Column[Int64]([6, 6])),
        ]
    )
    assert_frame(frame.group_by_dynamic("t", "2d").agg(exprs), dynamic)
    _assert_collects(
        frame.lazy().group_by_dynamic("t", "2d").agg(exprs), dynamic
    )
    var none = frame.clear()
    assert_frame(none.rolling("t", "2d").agg(exprs), rolled.head(0))
