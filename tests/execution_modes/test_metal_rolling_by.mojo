"""Direct Metal rolling reductions over sorted date keys."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.rolling_by_plan import plan_rolling_by
from dataframe_metal.rolling_by import execute_rolling_by


# requires: metal
def test_metal_rolling_by_int32_duplicates_closed_edges_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([-2, -1, -1, 0, 0, 3])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int32](
                    [1, 2, 3, 4, 5, 6], [True, False, True, True, True, True]
                ),
            ),
        ]
    )
    for closed in ["right", "left", "both", "none"]:
        for minimum in [0, 2]:
            var sum_query = frame.lazy().select(
                col("x").rolling_sum_by("t", "1d", closed, minimum).alias("sum")
            )
            var mean_query = frame.lazy().select(
                col("x")
                .rolling_mean_by("t", "1d", closed, minimum)
                .alias("mean")
            )
            assert_true(Bool(plan_rolling_by(sum_query)))
            assert_true(Bool(plan_rolling_by(mean_query)))
            var sums = execute_rolling_by(sum_query)[0].copy()
            var means = execute_rolling_by(mean_query)[0].copy()
            assert_true(sums.equals(sum_query.collect(engine="cpu")))
            assert_true(means.equals(mean_query.collect(engine="cpu")))
            assert_true(sum_query.collect(accelerator=runtime).equals(sums))
            assert_true(mean_query.collect(accelerator=runtime).equals(means))


# requires: metal
def test_metal_rolling_by_declines_unsorted_and_accepts_mixed_calendar_windows() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 2, 1])).with_dtype(DataType.DATE),
            Series("x", Column[Int32]([1, 2, 3])),
        ]
    )
    var unsorted = frame.lazy().select(
        col("x").rolling_sum_by("t", "1d").alias("sum")
    )
    assert_false(Bool(plan_rolling_by(unsorted)))
    assert_true(
        unsorted.collect(accelerator=runtime).equals(
            unsorted.collect(engine="cpu")
        )
    )
    var sorted = DataFrame(
        [
            Series("t", Column[Int64]([0, 1, 2])).with_dtype(DataType.DATE),
            Series("x", Column[Int32]([1, 2, 3])),
        ]
    )
    var calendar = sorted.lazy().select(
        col("x").rolling_sum_by("t", "2mo1d").alias("sum")
    )
    assert_true(Bool(plan_rolling_by(calendar)))
    assert_true(
        calendar.collect(accelerator=runtime).equals(
            calendar.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_rolling_by_naive_datetime_and_key_limits() raises:
    from tests.support.metal_outcomes import require_metal
    from std.testing import assert_raises

    _ = require_metal()
    var time = Series("t", Column[Int64]([-1, 0, 999, 1000])).with_dtype(
        DataType.datetime("ms")
    )
    var values = Series("x", Column[Int32]([1, 2, 4, 8]))
    var frame = DataFrame([time.copy(), values.copy()])
    var expr = col("x").rolling_sum_by(col("t"), "1s").alias("sum")
    var query = frame.lazy().select(expr)
    var answer = execute_rolling_by(query, False)
    assert_true(
        answer[0]
        .column("sum")
        .equals(Series("sum", Column[Int64]([1, 3, 6, 12])))
    )
    query._plan._device_memory_limit = 8
    with assert_raises(contains="budget"):
        _ = execute_rolling_by(query, False)
    var zoned = DataFrame(
        [time.with_dtype(DataType.datetime("ms", "UTC")), values.copy()]
    )
    var utc = zoned.lazy().select(expr)
    assert_true(Bool(plan_rolling_by(utc)))
    assert_true(execute_rolling_by(utc)[0].equals(answer[0]))
    var missing = DataFrame(
        [
            Series(
                "t", Column[Int64]([0, 1, 2, 3], [True, True, False, True])
            ).with_dtype(DataType.datetime("ms")),
            values.copy(),
        ]
    )
    assert_false(Bool(plan_rolling_by(missing.lazy().select(expr))))


# requires: metal
def test_metal_rolling_by_int32_min_max_duplicate_edges_and_empty_windows() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([-2, -1, -1, 0, 0, 3])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int32](
                    [5, 8, 3, 7, 2, 9], [True, False, True, True, True, True]
                ),
            ),
        ]
    )
    for closed in ["right", "left", "both", "none"]:
        for minimum in [0, 1, 2]:
            var min_query = frame.lazy().select(
                col("x").rolling_min_by("t", "1d", closed, minimum).alias("min")
            )
            var max_query = frame.lazy().select(
                col("x").rolling_max_by("t", "1d", closed, minimum).alias("max")
            )
            assert_true(Bool(plan_rolling_by(min_query)))
            assert_true(Bool(plan_rolling_by(max_query)))
            var minimums = execute_rolling_by(min_query)[0].copy()
            var maximums = execute_rolling_by(max_query)[0].copy()
            assert_true(minimums.column("min").dtype() == DataType.INT32)
            assert_true(maximums.column("max").dtype() == DataType.INT32)
            assert_true(minimums.equals(min_query.collect(engine="cpu")))
            assert_true(maximums.equals(max_query.collect(engine="cpu")))
            assert_true(min_query.collect(accelerator=runtime).equals(minimums))
            assert_true(max_query.collect(accelerator=runtime).equals(maximums))
    var null_frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 1])).with_dtype(DataType.DATE),
            Series("x", Column[Int32]([0, 0], [False, False])),
        ]
    )
    for expression in [
        col("x").rolling_min_by("t", "1d", "left", 0).alias("min"),
        col("x").rolling_max_by("t", "1d", "left", 0).alias("max"),
    ]:
        var query = null_frame.lazy().select(expression)
        assert_true(Bool(plan_rolling_by(query)))
        var actual = execute_rolling_by(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual._columns[0].null_count() == 2)


# requires: metal
def test_metal_rolling_by_int32_std_var_exact_small_windows() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 0, 2, 2, 4, 4])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int32](
                    [Int32.min, Int32.max, -123, 123, 11, 15],
                    [True, False, True, True, True, True],
                ),
            ),
        ]
    )
    for closed in ["right", "left", "both", "none"]:
        for ddof in [0, 1, 2]:
            for minimum in [0, 1, 2]:
                var var_query = frame.lazy().select(
                    col("x")
                    .rolling_var_by("t", "1d", closed, minimum, ddof)
                    .alias("var")
                )
                var std_query = frame.lazy().select(
                    col("x")
                    .rolling_std_by("t", "1d", closed, minimum, ddof)
                    .alias("std")
                )
                assert_true(Bool(plan_rolling_by(var_query)))
                assert_true(Bool(plan_rolling_by(std_query)))
                var variance = execute_rolling_by(var_query)[0].copy()
                var deviation = execute_rolling_by(std_query)[0].copy()
                assert_true(variance.equals(var_query.collect(engine="cpu")))
                assert_true(deviation.equals(std_query.collect(engine="cpu")))
                assert_true(
                    var_query.collect(accelerator=runtime).equals(variance)
                )
                assert_true(
                    std_query.collect(accelerator=runtime).equals(deviation)
                )


# requires: metal
def test_metal_rolling_by_int32_moments_wide_windows_high_limb() raises:
    from tests.support.metal_outcomes import require_metal
    from std.testing import assert_raises

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 0, 0, 0, 0, 0, 0, 0])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int32](
                    [
                        Int32.min,
                        Int32.max,
                        Int32.min,
                        Int32.max,
                        Int32.min,
                        Int32.max,
                        Int32.min,
                        Int32.max,
                    ]
                ),
            ),
        ]
    )
    for expr in [
        col("x").rolling_var_by("t", "1d"),
        col("x").rolling_std_by(col("t"), "1d", ddof=0),
    ]:
        var query = frame.lazy().select(expr)
        var answer = execute_rolling_by(query, False)[0].copy()
        var expected = query.collect(engine="cpu")
        for i in range(8):
            var x = expected.item(i, "x").float64()
            assert_true(
                abs(answer.item(i, "x").float64() - x) <= 1e-14 * abs(x)
            )
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(answer))
        assert_true(
            routed[1].item(routed[1].height() - 1, "result_device").string()
            == "metal"
        )
        query._plan._device_memory_limit = 447
        with assert_raises(contains="budget"):
            _ = execute_rolling_by(query, False)


# requires: metal
def test_metal_rolling_by_int32_moments_cancellation_and_window_limit() raises:
    var clocks = List[Int64]()
    var values = List[Int32]()
    var valid = List[Bool]()
    for i in range(4097):
        clocks.append(0)
        values.append(Int32.max - Int32(i % 13))
        valid.append(i % 17 != 0)
    var data = DataFrame(
        [
            Series("t", Column[Int64](clocks^)).with_dtype(DataType.DATE),
            Series("x", Column[Int32](values^, valid)),
        ]
    )
    var frame = data.slice(0, 4096)
    var expr = col("x").rolling_var_by("t", "1d", ddof=2)
    var query = frame.lazy().select(expr)
    assert_true(Bool(plan_rolling_by(query)))
    assert_false(Bool(plan_rolling_by(data.lazy().select(expr))))
    var expected = query.collect(engine="cpu")
    var actual = execute_rolling_by(query)[0].copy()
    for i in range(4096):
        var want = expected.item(i, "x").float64()
        assert_true(abs(actual.item(i, "x").float64() - want) < 1e-12)


# requires: metal
def test_metal_rolling_by_int32_quantiles_interpolation_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 0, 0, 1, 1, 2, 2, 2])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int32](
                    [9, 1, 50, 3, 7, -2, 5, 4],
                    [True, True, False, True, True, True, True, True],
                ),
            ),
        ]
    )
    for closed in ["right", "left", "both", "none"]:
        for method in [
            "nearest",
            "lower",
            "higher",
            "midpoint",
            "linear",
            "equiprobable",
        ]:
            var qs: Array[Float64, 5] = [0.0, 0.25, 0.5, 0.73, 1.0]
            for j in range(5):
                var quantile = qs[j]
                var query = frame.lazy().select(
                    col("x")
                    .rolling_quantile_by("t", "1d", quantile, method, closed, 2)
                    .alias("q")
                )
                assert_true(Bool(plan_rolling_by(query)))
                var actual = execute_rolling_by(query)[0].copy()
                assert_true(actual.equals(query.collect(engine="cpu")))
                assert_true(query.collect(accelerator=runtime).equals(actual))
        var median = frame.lazy().select(
            col("x").rolling_median_by("t", "1d", closed, 2).alias("median")
        )
        assert_true(Bool(plan_rolling_by(median)))
        var actual_median = execute_rolling_by(median)[0].copy()
        assert_true(actual_median.equals(median.collect(engine="cpu")))
        assert_true(median.collect(accelerator=runtime).equals(actual_median))
    var wide = DataFrame(
        [
            Series(
                "t", Column[Int64](List[Int64](length=33, fill=0))
            ).with_dtype(DataType.DATE),
            Series("x", Column[Int32](List[Int32](length=33, fill=1))),
        ]
    )
    var indexed = wide.lazy().select(
        col("x").rolling_median_by("t", "1d").alias("median")
    )
    assert_true(plan_rolling_by(indexed).value().order_width == 33)
    assert_true(
        execute_rolling_by(indexed)[0].equals(indexed.collect(engine="cpu"))
    )
    assert_true(
        indexed.collect(accelerator=runtime).equals(
            indexed.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_rolling_rank_by_int32_deterministic_methods() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([0, 0, 1, 1, 2, 2, 3, 3])).with_dtype(
                DataType.DATE
            ),
            Series(
                "x",
                Column[Int32](
                    [4, 2, 4, 1, 4, 2, 3, 7],
                    [True, True, True, False, True, True, True, True],
                ),
            ),
        ]
    )
    for closed in ["right", "both"]:
        for method in ["average", "min", "max", "dense"]:
            for minimum in [1, 3, 7]:
                var query = frame.lazy().select(
                    col("x")
                    .rolling_rank_by(
                        "t",
                        "2d",
                        method,
                        min_samples=minimum,
                        closed=closed,
                    )
                    .alias("rank")
                )
                assert_true(Bool(plan_rolling_by(query)))
                var actual = execute_rolling_by(query)[0].copy()
                assert_true(actual.equals(query.collect(engine="cpu")))
                assert_true(query.collect(accelerator=runtime).equals(actual))

    var random_rank = frame.lazy().select(
        col("x").rolling_rank_by("t", "2d", "random", seed=7).alias("rank")
    )
    assert_true(Bool(plan_rolling_by(random_rank)))
    assert_true(
        random_rank.collect(accelerator=runtime).equals(
            random_rank.collect(engine="cpu")
        )
    )

    var excludes_current = frame.lazy().select(
        col("x").rolling_rank_by("t", "2d", "min", closed="left").alias("rank")
    )
    assert_false(Bool(plan_rolling_by(excludes_current)))
    with assert_raises(contains="closed must be right or both"):
        _ = excludes_current.collect(engine="cpu")
    with assert_raises(contains="closed must be right or both"):
        _ = excludes_current.collect(accelerator=runtime)

    var indexed = (
        DataFrame(
            [
                Series(
                    "t", Column[Int64](List[Int64](length=33, fill=0))
                ).with_dtype(DataType.DATE),
                Series("x", Column[Int32](List[Int32](length=33, fill=1))),
            ]
        )
        .lazy()
        .select(col("x").rolling_rank_by("t", "1d", "dense").alias("rank"))
    )
    assert_true(plan_rolling_by(indexed).value().order_width == 33)
    assert_true(
        execute_rolling_by(indexed)[0].equals(indexed.collect(engine="cpu"))
    )
    assert_true(
        indexed.collect(accelerator=runtime).equals(
            indexed.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_rolling_sum_by_calendar_month() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "t",
                Column[Int64]([-32, -1, 0, 11016, 11016, 11046, 11047, 11047]),
            ).with_dtype(DataType.DATE),
            Series(
                "x",
                Column[Int32](
                    [1, 2, 3, 4, 5, 6, 7, 8],
                    [True, True, False, True, True, False, True, True],
                ),
            ),
        ]
    )
    # March 30 and 31 both clamp to leap day, including both tied keys
    # only when the lower edge is closed.
    for closed in ["both", "left", "none", "right"]:
        for minimum in [0, 2]:
            var query = frame.lazy().select(
                col("x")
                .rolling_sum_by("t", "1mo", closed, minimum)
                .alias("sum")
            )
            assert_true(Bool(plan_rolling_by(query)))
            var cpu = query.collect(engine="cpu")
            assert_true(execute_rolling_by(query, False)[0].equals(cpu))
    var expr = col("x").rolling_sum_by("t", "1mo").alias("sum")
    var public_query = frame.lazy().select(expr)
    var routed = public_query.profile(accelerator=runtime)
    assert_true(routed[0].equals(public_query.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    for key in [
        Series("t", Column[Int64]([Int64.min])).with_dtype(DataType.DATE),
        Series("t", Column[Int64]([0], [False])).with_dtype(DataType.DATE),
    ]:
        var rejected = DataFrame([key.copy(), Series("x", Column[Int32]([1]))])
        assert_false(Bool(plan_rolling_by(rejected.lazy().select(expr))))


# requires: metal
def test_metal_calendar_window_clamping_and_statistics() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe import Expr

    var runtime = require_metal()
    # Include February 28 and 29, two month-end ties and a null.
    var frame = DataFrame(
        [
            Series(
                "t",
                Column[Int64](
                    [
                        -719529,
                        -32,
                        -1,
                        0,
                        11015,
                        11016,
                        11016,
                        11046,
                        11047,
                        11047,
                    ]
                ),
            ).with_dtype(DataType.DATE),
            Series(
                "x",
                Column[Int32](
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    [
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                        True,
                        True,
                    ],
                ),
            ),
        ]
    )
    var x = col("x")
    for closed in ["both", "left", "none", "right"]:
        var expressions: List[Expr] = [
            x.rolling_mean_by("t", "1mo", closed, 1),
            x.rolling_min_by("t", "1mo", closed, 2),
            x.rolling_max_by("t", "1mo", closed, 1),
            x.rolling_var_by("t", "1mo", closed, 1, 0),
            x.rolling_std_by("t", "1mo", closed, 1, 1),
            x.rolling_median_by("t", "1mo", closed, 1),
            x.rolling_quantile_by("t", "1q", 0.75, "nearest", closed, 2),
            x.rolling_sum_by("t", "2mo", closed, 1),
            x.rolling_sum_by("t", "1y", closed, 0),
        ]
        if closed == "both" or closed == "right":
            expressions.append(
                x.rolling_rank_by("t", "1mo", "dense", closed=closed)
            )
        for expr in expressions:
            var q = frame.lazy().select(expr.alias("result"))
            assert_true(Bool(plan_rolling_by(q)))
            assert_true(
                execute_rolling_by(q, False)[0].equals(q.collect(engine="cpu"))
            )
        var grouped = (
            frame.lazy()
            .rolling("t", "1mo", closed=closed)
            .agg(
                [
                    x.mean().alias("mean"),
                    x.min().alias("low"),
                    x.max().alias("high"),
                ]
            )
        )
        var routed = grouped.profile(accelerator=runtime)
        assert_true(routed[0].equals(grouped.collect(engine="cpu")))
        var last = routed[1].height() - 1
        assert_true(routed[1].item(last, "result_device").string() == "metal")
        assert_true(routed[1].item(last, "gpu_completed_launches").int64() >= 3)


# requires: metal
def test_metal_calendar_window_index_and_extremes() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var ticks = List[Int64]()
    var values = List[Float64]()
    for i in range(200):
        ticks.append(Int64(10994 + i // 2))
        values.append(Float64(i % 17))
    var raw = Series("x", Column[Float64](values^))
    var frame = DataFrame(
        [
            Series("t", Column[Int64](ticks^))
            .with_dtype(DataType.DATE)
            .slice(1, 198),
            raw.slice(1, 77).append(raw.slice(78, 121)),
        ]
    )
    var x = col("x")
    for expr in [
        x.rolling_min_by("t", "1mo", "both"),
        x.rolling_max_by("t", "2mo", "none"),
        x.rolling_quantile_by("t", "1mo", 0.5, "linear", "both"),
        x.rolling_rank_by("t", "1mo", "min"),
    ]:
        var q = frame.lazy().select(expr.alias("value"))
        var offered = plan_rolling_by(q)
        var plan = offered.take()
        assert_true(plan.order_width > 32 or plan.tree_width > 32)
        var routed = q.profile(accelerator=runtime)
        assert_true(routed[0].equals(q.collect(engine="cpu")))
        var last = routed[1].height() - 1
        assert_true(routed[1].item(last, "result_device").string() == "metal")
        assert_true(routed[1].item(last, "gpu_completed_launches").int64() > 0)
    var edges = DataFrame(
        [
            Series(
                "t",
                Column[Int64](
                    [
                        Int64.min + 400,
                        Int64.min + 420,
                        Int64.max - 33,
                        Int64.max - 1,
                    ]
                ),
            ).with_dtype(DataType.DATE),
            Series("x", Column[Int32]([1, 2, 3, 4])),
        ]
    )
    var sums = edges.lazy().select(x.rolling_sum_by("t", "1y", "both"))
    assert_true(execute_rolling_by(sums)[0].equals(sums.collect(engine="cpu")))
    assert_false(
        Bool(plan_rolling_by(edges.lazy().select(x.rolling_sum_by("t", "2y"))))
    )
    var final_day = DataFrame(
        [
            Series("t", Column[Int64]([Int64.max - 5, Int64.max])).with_dtype(
                DataType.DATE
            ),
            Series("x", Column[Int32]([3, 4])),
        ]
    )
    var left = final_day.lazy().select(x.rolling_sum_by("t", "1mo", "left"))
    assert_true(execute_rolling_by(left)[0].equals(left.collect(engine="cpu")))
    var both = final_day.lazy().select(x.rolling_sum_by("t", "1mo", "both"))
    assert_false(Bool(plan_rolling_by(both)))


# requires: metal
def test_metal_clock_index_duplicate_edges_and_tied_ranks() raises:
    var ticks = List[Int64]()
    var values = List[Int32]()
    var valid = List[Bool]()
    for i in range(1090):
        ticks.append(Int64(i // 39 + (i // 270) * 10 - 15))
        values.append(
            Int32.min if i % 39
            == 0 else Int32.max if i % 45
            == 0 else Int32(i * i % 41 - 20)
        )
        valid.append(i % 7 != 0 and (i < 300 or i > 455))
    var frame = DataFrame(
        [
            Series("x", Column[Int32](values^, valid)),
            Series("t", Column[Int64](ticks^)).with_dtype(
                DataType.datetime("ms")
            ),
        ]
    ).slice(5, 1061)
    for closed in ["right", "left", "both", "none"]:
        for method in [
            "nearest",
            "lower",
            "higher",
            "midpoint",
            "linear",
            "equiprobable",
        ]:
            var q = frame.lazy().select(
                col("x")
                .rolling_quantile_by("t", "4ms", 0.375, method, closed, 2)
                .alias("q")
            )
            assert_true(plan_rolling_by(q).value().order_width > 32)
            assert_true(
                execute_rolling_by(q, closed != "both")[0].equals(
                    q.collect(engine="cpu")
                )
            )
        if closed in ["both", "right"]:
            for method in ["average", "min", "max", "dense"]:
                var rank = frame.lazy().select(
                    col("x")
                    .rolling_rank_by(
                        "t", "4ms", method, min_samples=2, closed=closed
                    )
                    .alias("r")
                )
                assert_true(plan_rolling_by(rank).value().order_width > 32)
                assert_true(
                    execute_rolling_by(rank, closed != "both")[0].equals(
                        rank.collect(engine="cpu")
                    )
                )


# requires: metal
def test_metal_clock_index_large_span_budget_and_retry() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var n = 65539
    var frame = DataFrame(
        [
            Series(
                "t", Column[Int64](List[Int64](length=n, fill=7))
            ).with_dtype(DataType.DATE),
            Series("x", Column[Int32](List[Int32](length=n, fill=-1))),
        ]
    )
    var q = frame.lazy().select(
        col("x").rolling_median_by("t", "1d", min_samples=n).alias("m")
    )
    var expected = DataFrame(
        [Series("m", Column[Float64](List[Float64](length=n, fill=-1)))]
    )
    assert_true(plan_rolling_by(q).value().order_width == n)
    assert_true(execute_rolling_by(q, False)[0].equals(expected))
    q._plan._device_memory_limit = 16 * n
    with assert_raises(contains="budget"):
        _ = execute_rolling_by(q, False)
    assert_true(q.collect(accelerator=runtime).equals(expected))
    q._plan._device_memory_limit = -1
    assert_true(execute_rolling_by(q, False)[0].equals(expected))
    var missing = frame.lazy().select(
        col("x")
        .rolling_rank_by("t", "1d", "dense", min_samples=n + 1)
        .alias("rank")
    )
    assert_true(execute_rolling_by(missing)[0].column("rank").null_count() == n)
    var empty = frame.lazy().select(
        col("x").rolling_median_by("t", "1d", "left").alias("m")
    )
    assert_true(execute_rolling_by(empty)[0].column("m").null_count() == n)


# requires: metal
def test_metal_window_order_sorted_clock_mixed_values() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var clock = Series(
        "t", Column[Int64]([0, 0, 0, 1, 2, 2, 4, 5, 5])
    ).with_dtype(DataType.DATE)
    var a = Series(
        "x", Column[Float64]([2, 1, 2, 5], [True, True, True, False])
    )
    var b = Series("x", Column[Float64]([2, -1, -1, 2, 2]))
    var x = col("x")
    for field in [
        a.append(b),
        Series(
            "x",
            Column[Float32](
                [1.25, 1.25, 0.125, 2.375, 3.125, 4.75, 2.375, 4.75, 1.25]
            ),
        ),
        Series("x", Column[UInt64]([2, 3, 4, UInt64.max, 3, 0, 1, 2, 1])),
    ]:
        var frame = DataFrame([clock.copy(), field.copy()])
        for closed in ["right", "left", "both", "none"]:
            var q = frame.lazy().select(
                x.rolling_quantile_by("t", "2d", 0.375, "linear", closed, 1)
            )
            assert_true(Bool(plan_rolling_by(q)))
            var actual = execute_rolling_by(q)
            assert_true(actual[0].equals(q.collect(engine="cpu")))
        for method in ["average", "min", "max", "dense", "random"]:
            var q = frame.lazy().select(
                x.rolling_rank_by("t", "2d", method, seed=7, closed="both")
            )
            var report = q.profile(accelerator=runtime)
            assert_true(
                report[0].equals(q.collect(engine="cpu")),
                String("rank ", method),
            )
            assert_true(
                report[1].item(report[1].height() - 1, "result_device").string()
                == "metal"
            )
        var empty = frame.clear().lazy().select(x.rolling_median_by("t", "2d"))
        assert_true(
            execute_rolling_by(empty)[0].equals(empty.collect(engine="cpu"))
        )


# requires: metal
def test_metal_tree_clock_extrema_edges_ties_and_tiles() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime
    from std.memory import bitcast
    from .test_metal_double_projection import _check_binary64

    var runtime = require_metal()
    var ticks = List[Int64]()
    var vals = List[Float64]()
    var valid = List[Bool]()
    for i in range(545):
        ticks.append(Int64(i // 7 + (i // 100) * 9 - 25))
        var v = Float64((13 * i) % 91)
        if i % 85 == 3:
            v = bitcast[DType.float64](UInt64(0x7FF8000000000002))
        vals.append(v)
        valid.append(i % 17 != 5 and (i < 101 or i >= 130))
    var raw = Series("x", Column[Float64](vals^, valid))
    var data = DataFrame(
        [
            Series("t", Column[Int64](ticks^))
            .with_dtype(DataType.DATE)
            .slice(3, 533),
            raw.slice(3, 205).append(raw.slice(208, 328)),
        ]
    )
    var x = col("x")
    for closed in ["right", "left", "both", "none"]:
        for expr in [
            x.rolling_min_by("t", "3d", closed, 1),
            x.rolling_max_by("t", "3d", closed, 2),
        ]:
            var q = data.lazy().select(expr.alias("answer"))
            var expected = q.collect(engine="cpu")
            _check_binary64(execute_rolling_by(q)[0], expected)
            var report = q.profile(
                accelerator=MetalRuntime(memory_limit_bytes=4096)
            )
            _check_binary64(report[0], expected)
            var last = report[1].height() - 1
            assert_true(
                report[1].item(last, "result_device").string() == "metal"
            )
            assert_true(
                report[1].item(last, "gpu_completed_launches").int64() > 30
            )
            assert_true(
                report[1].item(last, "peak_reserved_bytes").int64() <= 4096
            )
            assert_true(
                report[1].item(last, "download_bytes").int64()
                == Int64(4 * data.height())
            )
    var x32 = List[Int32]()
    for i in range(4211):
        x32.append(Int32(i - 2019))
    var crowded = DataFrame(
        [
            Series(
                "t", Column[Int64](List[Int64](length=4211, fill=0))
            ).with_dtype(DataType.DATE),
            Series("x", Column[Int32](x32^)),
        ]
    )
    var wide = crowded.lazy().select(x.rolling_max_by("t", "1d").alias("v"))
    assert_true(plan_rolling_by(wide).value().tree_width == 4211)
    var actual = wide.profile(accelerator=runtime)
    assert_true(actual[0].equals(wide.collect(engine="cpu")))
    assert_true(
        actual[1].item(actual[1].height() - 1, "result_device").string()
        == "metal"
    )


# requires: metal
def test_metal_short_clock_order_tiles_and_duplicates() raises:
    from std.testing import assert_equal
    from dataframe_metal.handoff import region_key
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var ticks = List[Int64]()
    var values = List[Float32]()
    var valid = List[Bool]()
    for i in range(399):
        ticks.append(Int64(i // 4))
        values.append(Float32((i * 3) % 7) / 16)
        valid.append(i % 19 != 5)
    var data = DataFrame(
        [
            Series("t", Column[Int64](ticks^)).with_dtype(DataType.DATE),
            Series("x", Column[Float32](values^, valid)),
        ]
    )
    var x = col("x")
    from dataframe import Expr

    var orders: List[Expr] = [
        x.rolling_rank_by("t", "7d", "random", seed=13, closed="both"),
        x.rolling_rank_by("t", "7d", "dense", closed="both"),
    ]
    for closed in ["left", "right", "both", "none"]:
        orders.append(
            x.rolling_quantile_by("t", "7d", 0.671, "linear", closed, 3)
        )
    for expr in orders:
        var query = data.lazy().select(expr.alias("answer"))
        assert_true(region_key(query).startswith("rolling_by_local:"))
        var expected = query.collect(engine="cpu")
        var direct = query.profile(accelerator=runtime)
        assert_true(direct[0].equals(expected))
        var end = direct[1].height() - 1
        assert_equal(
            direct[1].item(end, "gpu_completed_launches").int64(), Int64(3)
        )
        var tiled = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=4096)
        )
        assert_true(tiled[0].equals(expected))
        end = tiled[1].height() - 1
        assert_equal(tiled[1].item(end, "result_device").string(), "metal")
        assert_true(tiled[1].item(end, "gpu_completed_launches").int64() > 15)
        assert_true(tiled[1].item(end, "peak_reserved_bytes").int64() <= 4096)
        assert_equal(
            tiled[1].item(end, "download_bytes").int64(),
            Int64(12 * data.height()),
        )


# requires: metal
def test_metal_zoned_calendar_and_elapsed_windows() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.handoff import region_key
    from std.testing import assert_equal

    var runtime = require_metal()
    for spring in [True, False]:
        # 16:00 UTC on the day before each New York clock change.
        # The last observation is local noon on the transition day.
        var start = Int64(1710000000) if spring else Int64(1730563200)
        var end = Int64(1710086400) if spring else Int64(1730653200)
        for unit in ["ms", "us", "ns"]:
            var dtype = DataType.datetime(unit, "America/New_York")
            var mult = dtype.per_second()
            var stamps = List[Int64]()
            for tick in [
                start - 3600,
                start,
                start + 1800,
                start + 3600,
                start + 7200,
                end,
                end + 3600,
            ]:
                stamps.append(tick * mult + 1)
            var frame = DataFrame(
                [
                    Series("t", Column[Int64](stamps^))
                    .with_dtype(dtype)
                    .slice(1, 5),
                    Series("x", Column[Int32]([1, 2, 4, 8, 16])),
                ]
            )
            var x = col("x")
            var day = frame.lazy().select(
                x.rolling_sum_by("t", "1d").alias("s")
            )
            var hours = frame.lazy().select(
                x.rolling_sum_by("t", "24h").alias("s")
            )
            assert_true(region_key(day) != region_key(hours))
            for q in [day.copy(), hours.copy()]:
                var public = q.profile(accelerator=runtime)
                assert_true(public[0].equals(q.collect(engine="cpu")))
                var last = public[1].height() - 1
                assert_equal(
                    public[1].item(last, "result_device").string(), "metal"
                )
                assert_true(
                    public[1].item(last, "gpu_completed_launches").int64() > 0
                )
            var local_sum = (
                execute_rolling_by(day, False)[0].item(4, "s").int64()
            )
            var fixed_sum = (
                execute_rolling_by(hours, False)[0].item(4, "s").int64()
            )
            assert_equal(local_sum, Int64(24 if spring else 30))
            assert_equal(fixed_sum, Int64(30 if spring else 24))
            if unit == "ms":
                for closed in ["left", "right", "both", "none"]:
                    for expr in [
                        x.rolling_sum_by("t", "1d", closed, 0),
                        x.rolling_mean_by("t", "1d", closed, 1),
                        x.rolling_min_by("t", "1d", closed, 1),
                        x.rolling_max_by("t", "1d", closed, 1),
                        x.rolling_median_by("t", "1d", closed, 1),
                        x.rolling_quantile_by(
                            "t", "1mo2d", 0.25, "linear", closed, 1
                        ),
                    ]:
                        var q = frame.lazy().select(expr.alias("r"))
                        assert_true(
                            execute_rolling_by(q, False)[0].equals(
                                q.collect(engine="cpu")
                            )
                        )
                var ranked = frame.lazy().select(
                    x.rolling_rank_by("t", "1d", "dense")
                )
                assert_true(
                    execute_rolling_by(ranked)[0].equals(
                        ranked.collect(engine="cpu")
                    )
                )
                var groups = (
                    frame.lazy()
                    .rolling("t", "1d")
                    .agg([x.sum().alias("sum"), x.max().alias("max")])
                )
                var report = groups.profile(accelerator=runtime)
                assert_true(report[0].equals(groups.collect(engine="cpu")))
                assert_equal(
                    report[1]
                    .item(report[1].height() - 1, "result_device")
                    .string(),
                    "metal",
                )


# requires: metal
def test_metal_calendar_clock_tiles_index_and_budget() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    var ticks = List[Int64]()
    var prices = List[Float64]()
    for i in range(144):
        # The spring change occurs between observations.
        ticks.append((Int64(1709856000) + Int64(i // 2) * 7200) * 1000)
        prices.append(Float64(i % 17))
    var raw = Series("x", Column[Float64](prices^))
    var frame = DataFrame(
        [
            Series("t", Column[Int64](ticks^)).with_dtype(
                DataType.datetime("ms", "America/New_York")
            ),
            raw.slice(0, 41).append(raw.slice(41, 103)),
        ]
    )
    var x = col("x")
    for expr in [
        x.rolling_min_by("t", "1d", "both"),
        x.rolling_median_by("t", "1d"),
    ]:
        var query = frame.lazy().select(expr.alias("v"))
        var answer = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=4096)
        )
        assert_true(answer[0].equals(query.collect(engine="cpu")))
        var last = answer[1].height() - 1
        assert_true(answer[1].item(last, "result_device").string() == "metal")
        assert_true(answer[1].item(last, "gpu_completed_launches").int64() > 2)
        assert_true(answer[1].item(last, "peak_reserved_bytes").int64() <= 4096)
        query._plan._device_memory_limit = 64
        with assert_raises(contains="budget"):
            _ = execute_rolling_by(query, False)
    for expr in [
        x.rolling_rank_by("t", "1w", "min"),
        x.rolling_median_by("t", "1mo"),
    ]:
        var q = frame.lazy().select(expr.alias("v"))
        assert_true(plan_rolling_by(q).value().order_width > 32)
        assert_true(
            execute_rolling_by(q, False)[0].equals(q.collect(engine="cpu"))
        )


# requires: metal
def test_metal_rolling_repeated_hour_and_clamped_timestamps() raises:
    from tests.support.metal_outcomes import require_metal
    from std.testing import assert_equal

    var runtime = require_metal()
    # New York 01:59 EDT followed by 01:00 EST. The earlier two points
    # are yesterday at 01:15 and 01:45, both inside just the second window.
    for zoned in [True, False]:
        var dtype = DataType.datetime("ms", "America/New_York" if zoned else "")
        # March 30 at 22:00 and March 31 at 01:00 both shift to February
        # 29. The two earlier observations lie between those clock times.
        var ticks: List[Int64] = [
            1730524500000,
            1730526300000,
            1730613540000,
            1730613600000,
        ]
        if not zoned:
            ticks = [1709200800000, 1709204400000, 1711836000000, 1711846800000]
        var frame = DataFrame(
            [
                Series("t", Column[Int64](ticks^)).with_dtype(dtype),
                Series("x", Column[Int32]([1, 2, 4, 8])),
            ]
        )
        var period = String("1d" if zoned else "1mo")
        var q = frame.lazy().select(
            col("x").rolling_sum_by("t", period).alias("total")
        )
        var result = q.profile(accelerator=runtime)
        assert_equal(
            result[1].item(result[1].height() - 1, "result_device").string(),
            "metal",
        )
        assert_equal(result[0].item(2, "total").int64(), Int64(4))
        assert_equal(result[0].item(3, "total").int64(), Int64(15))
