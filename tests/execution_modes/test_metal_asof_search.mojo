"""Direct Metal as-of search preserves sorted-key CPU semantics."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_raises
from dataframe import (
    BoolColumn,
    Column,
    DataFrame,
    DataType,
    Series,
    StringColumn,
)
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.asof_search_plan import plan_asof_search
from dataframe_metal.asof_search_reduce import execute_asof_search


# requires: metal
def test_metal_asof_search_backward_forward_exact_and_duplicates() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var left = DataFrame(
        [
            Series(
                "lk",
                Column[Int32]([0, 2, 3, 5, 0], [True, True, True, True, False]),
            ),
            Series("lid", Column[Int32]([10, 20, 30, 50, 99])),
        ]
    )
    var right = DataFrame(
        [
            Series("rk", Column[Int32]([1, 2, 2, 4])),
            Series("rid", Column[Int32]([11, 20, 21, 40])),
        ]
    )
    for strategy in ["backward", "forward", "nearest"]:
        for exact in [True, False]:
            var query = left.lazy().join_asof(
                right.lazy(),
                left_on="lk",
                right_on="rk",
                strategy=strategy,
                allow_exact_matches=exact,
            )
            assert_true(Bool(plan_asof_search(query)))
            var observation = ArcPointer(DeviceObservation())
            query._plan._device_observation = observation
            var actual = execute_asof_search(query)[0].copy()
            var expected = query.collect(
                engine="cpu", optimize=False, streaming=False
            )
            assert_true(actual.equals(expected))
            assert_true(observation[].completed_launches.load() > 0)


# requires: metal
def test_metal_asof_search_temporal_and_zero_rows() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var left_dates = DataFrame(
        [Series("when", Column[Int64]([2, 4])).with_dtype(DataType.DATE)]
    )
    var right_dates = DataFrame(
        [
            Series("when", Column[Int64]([1, 3])).with_dtype(DataType.DATE),
            Series("value", Column[Int32]([10, 30])),
        ]
    )
    var temporal = left_dates.lazy().join_asof(right_dates.lazy(), on="when")
    assert_true(Bool(plan_asof_search(temporal)))
    assert_true(
        execute_asof_search(temporal)[0].equals(
            temporal.collect(engine="cpu", optimize=False, streaming=False)
        )
    )

    var no_left = (
        DataFrame([Series("k", Column[Int64](List[Int64]()))])
        .lazy()
        .join_asof(DataFrame([Series("k", Column[Int64]([1]))]).lazy(), on="k")
    )
    assert_true(Bool(plan_asof_search(no_left)))
    assert_true(
        execute_asof_search(no_left)[0].equals(
            no_left.collect(engine="cpu", optimize=False, streaming=False)
        )
    )
    var no_right = (
        DataFrame([Series("k", Column[Int64]([0, 2]))])
        .lazy()
        .join_asof(
            DataFrame([Series("k", Column[Int64](List[Int64]()))]).lazy(),
            on="k",
        )
    )
    assert_true(Bool(plan_asof_search(no_right)))
    assert_true(
        execute_asof_search(no_right)[0].equals(
            no_right.collect(engine="cpu", optimize=False, streaming=False)
        )
    )


# requires: metal
def test_metal_asof_search_accepts_indexed_inputs() raises:
    var left = DataFrame([Series("k", Column[Int32]([1, 2]))])
    var sorted = DataFrame([Series("k", Column[Int32]([1, 2]))])
    var unsorted = DataFrame([Series("k", Column[Int32]([2, 1]))])
    assert_true(
        Bool(plan_asof_search(left.lazy().join_asof(unsorted.lazy(), on="k")))
    )
    var null_right = DataFrame(
        [Series("k", Column[Int32]([1, 0], [True, False]))]
    )
    assert_true(
        Bool(plan_asof_search(left.lazy().join_asof(null_right.lazy(), on="k")))
    )
    var tolerated = left.lazy().join_asof(sorted.lazy(), on="k", tolerance=1)
    assert_true(Bool(plan_asof_search(tolerated)))
    var by_left = DataFrame(
        [Series("k", Column[Int32]([1, 2])), Series("g", Column[Int32]([1, 1]))]
    )
    var by_right = DataFrame(
        [Series("k", Column[Int32]([1, 2])), Series("g", Column[Int32]([1, 1]))]
    )
    assert_true(
        Bool(
            plan_asof_search(
                by_left.lazy().join_asof(by_right.lazy(), on="k", by=["g"])
            )
        )
    )


# requires: metal
def test_metal_asof_search_integer_tolerance_extreme_distance() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var left = DataFrame(
        [Series("k", Column[Int64]([Int64.min, 0, Int64.max]))]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int64]([Int64.min])),
            Series("value", Column[Int32]([7])),
        ]
    )
    var query = left.lazy().join_asof(
        right.lazy(),
        on="k",
        strategy="backward",
        tolerance=Float64(UInt64.max),
    )
    assert_true(Bool(plan_asof_search(query)))
    var actual = execute_asof_search(query)[0].copy()
    var expected = DataFrame(
        [
            Series("k", Column[Int64]([Int64.min, 0, Int64.max])),
            Series("value", Column[Int32]([7, 7, 7])),
        ]
    )
    assert_true(actual.equals(expected))
    assert_true(
        actual.equals(
            query.collect(engine="cpu", optimize=False, streaming=False)
        )
    )

    var limited = left.lazy().join_asof(
        right.lazy(), on="k", tolerance=Int(Int64.max)
    )
    var limited_values = execute_asof_search(limited, False)[0].column("value")
    assert_true(
        limited_values.equals(
            Series("value", Column[Int32]([7, 0, 0], [True, False, False]))
        )
    )


# requires: metal
def test_metal_asof_search_temporal_tolerance() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var left = DataFrame(
        [Series("when", Column[Int64]([4, 5])).with_dtype(DataType.DATE)]
    )
    var right = DataFrame(
        [
            Series("when", Column[Int64]([1, 3])).with_dtype(DataType.DATE),
            Series("value", Column[Int32]([10, 30])),
        ]
    )
    var query = left.lazy().join_asof(
        right.lazy(), on="when", strategy="backward", tolerance=1
    )
    assert_true(Bool(plan_asof_search(query)))
    var actual = execute_asof_search(query)[0].copy()
    var expected = DataFrame(
        [
            Series("when", Column[Int64]([4, 5])).with_dtype(DataType.DATE),
            Series("value", Column[Int32]([30, 0], [True, False])),
        ]
    )
    assert_true(actual.equals(expected))
    assert_true(
        actual.equals(
            query.collect(engine="cpu", optimize=False, streaming=False)
        )
    )


# requires: metal
def test_metal_asof_nearest_strict_ties_and_extreme_distance() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var left = DataFrame(
        [Series("k", Column[Int64]([Int64.min, -1, 0, 1, 2, 3, Int64.max]))]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int64]([Int64.min, 0, 0, 2, 2, Int64.max])),
            Series("id", Column[Int32]([1, 2, 3, 4, 5, 6])),
        ]
    )
    for exact in [True, False]:
        for tolerance in [0, 1, Int.max]:
            var q = left.lazy().join_asof(
                right.lazy(),
                on="k",
                strategy="nearest",
                allow_exact_matches=exact,
                tolerance=tolerance,
            )
            var expected = q.collect(engine="cpu")
            assert_true(Bool(plan_asof_search(q)))
            assert_true(execute_asof_search(q, exact)[0].equals(expected))
            assert_true(q.collect(accelerator=runtime).equals(expected))
    var only = right.slice(1, 2)
    var strict = left.lazy().join_asof(
        only.lazy(), on="k", strategy="nearest", allow_exact_matches=False
    )
    assert_true(
        execute_asof_search(strict)[0].equals(strict.collect(engine="cpu"))
    )


# requires: metal
def test_metal_grouped_asof_strategies_duplicates_tolerance_and_profile() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var left = DataFrame(
        [
            Series(
                "g",
                Column[Int32](
                    [1, 2, 1, 2, 3, 0, 1],
                    [True, True, True, True, True, False, True],
                ),
            ),
            Series(
                "k",
                Column[Int32](
                    [2, 2, 3, 4, 1, 2, 0],
                    [True, True, True, True, True, True, False],
                ),
            ),
            Series("id", Column[Int32]([10, 20, 30, 40, 50, 60, 70])),
        ]
    )
    var right = DataFrame(
        [
            Series("g", Column[Int32]([2, 1, 2, 1, 1])),
            Series("k", Column[Int32]([1, 1, 3, 3, 3])),
            Series("v", Column[Int32]([21, 11, 23, 13, 14])),
        ]
    )
    var backward = left.lazy().join_asof(
        right.lazy(), on="k", by=["g"], strategy="backward"
    )
    assert_true(Bool(plan_asof_search(backward)))
    var explicit = DataFrame(
        [
            Series(
                "g",
                Column[Int32](
                    [1, 2, 1, 2, 3, 0, 1],
                    [True, True, True, True, True, False, True],
                ),
            ),
            Series(
                "k",
                Column[Int32](
                    [2, 2, 3, 4, 1, 2, 0],
                    [True, True, True, True, True, True, False],
                ),
            ),
            Series("id", Column[Int32]([10, 20, 30, 40, 50, 60, 70])),
            Series(
                "v",
                Column[Int32](
                    [11, 21, 14, 23, 0, 0, 0],
                    [True, True, True, True, False, False, False],
                ),
            ),
        ]
    )
    var actual = execute_asof_search(backward)[0].copy()
    assert_true(actual.equals(explicit))
    assert_true(
        actual.equals(
            backward.collect(engine="cpu", optimize=False, streaming=False)
        )
    )
    var profiled = backward.profile(accelerator=runtime)
    assert_true(profiled[0].equals(explicit))
    ref report = profiled[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)

    for strategy in ["backward", "forward", "nearest"]:
        for exact in [True, False]:
            var query = left.lazy().join_asof(
                right.lazy(),
                on="k",
                by=["g"],
                strategy=strategy,
                allow_exact_matches=exact,
            )
            assert_true(Bool(plan_asof_search(query)))
            assert_true(
                execute_asof_search(query)[0].equals(
                    query.collect(engine="cpu", optimize=False, streaming=False)
                )
            )
    var zero_tolerance = left.lazy().join_asof(
        right.lazy(),
        on="k",
        by=["g"],
        strategy="backward",
        allow_exact_matches=False,
        tolerance=0,
    )
    assert_true(Bool(plan_asof_search(zero_tolerance)))
    assert_true(
        execute_asof_search(zero_tolerance)[0].equals(
            zero_tolerance.collect(
                engine="cpu", optimize=False, streaming=False
            )
        )
    )


# requires: metal
def test_metal_grouped_asof_checks_group_dtypes() raises:
    var left = DataFrame(
        [
            Series("k", Column[Int32]([1, 2])),
            Series("g", Column[Int32]([1, 2])),
            Series("h", Column[Int32]([1, 1])),
        ]
    )
    var wide_second = DataFrame(
        [
            Series("k", Column[Int32]([1, 2])),
            Series("g", Column[Int32]([1, 2])),
            Series("h", Column[Int64]([1, 1])),
        ]
    )
    assert_false(
        Bool(
            plan_asof_search(
                left.lazy().join_asof(wide_second.lazy(), on="k", by=["g", "h"])
            )
        )
    )
    var wide_groups = DataFrame(
        [
            Series("k", Column[Int32]([1, 2])),
            Series("g", Column[Int64]([1, 2])),
        ]
    )
    assert_true(
        Bool(
            plan_asof_search(
                wide_groups.lazy().join_asof(
                    wide_groups.lazy(), on="k", by=["g"]
                )
            )
        )
    )
    var unsorted = DataFrame(
        [
            Series("k", Column[Int32]([2, 1])),
            Series("g", Column[Int32]([1, 1])),
        ]
    )
    var one_group = DataFrame(
        [
            Series("k", Column[Int32]([1, 2])),
            Series("g", Column[Int32]([1, 1])),
        ]
    )
    assert_true(
        Bool(
            plan_asof_search(
                one_group.lazy().join_asof(unsorted.lazy(), on="k", by=["g"])
            )
        )
    )


# requires: metal
def test_metal_asof_two_group_keys() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var left = DataFrame(
        [
            Series("k", Column[Int64]([2, 2, 2, 3, 4, 5])),
            Series("g", Column[Int32]([-1, -1, 1, 1, -1, 2])),
            Series(
                "h",
                Column[Int32](
                    [Int32.min, Int32.max, Int32.min, 0, Int32.min, 0],
                    [True, True, True, False, True, True],
                ),
            ),
            Series("v", Column[Int32]([1, 2, 3, 4, 5, 6])),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int64]([2, 1, 2, 2, 5])),
            Series("g", Column[Int32]([-1, -1, 1, -1, -1])),
            Series(
                "h",
                Column[Int32](
                    [Int32.min, Int32.max, Int32.min, Int32.min, Int32.min]
                ),
            ),
            Series("v", Column[Int32]([10, 20, 30, 40, 50])),
        ]
    )
    for strategy in ["backward", "forward", "nearest"]:
        var query = left.lazy().join_asof(
            right.lazy(), on="k", by=["g", "h"], strategy=strategy
        )
        assert_true(Bool(plan_asof_search(query)))
        var cpu = query.collect(engine="cpu", optimize=False, streaming=False)
        var actual = execute_asof_search(query)[0].copy()
        assert_true(actual.equals(cpu))
        assert_true(actual.columns() == ["k", "g", "h", "v", "v_right"])
    var public_query = left.lazy().join_asof(
        right.lazy(), on="k", by=["g", "h"], strategy="backward"
    )
    var routed = public_query.profile(accelerator=runtime)
    assert_true(routed[0].equals(public_query.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var empty = left.lazy().join_asof(
        right.slice(0, 0).lazy(), on="k", by=["g", "h"]
    )
    assert_true(
        execute_asof_search(empty)[0].equals(
            empty.collect(engine="cpu", optimize=False, streaming=False)
        )
    )
    var null_group = DataFrame(
        [
            Series("k", Column[Int64]([1])),
            Series("g", Column[Int32]([1])),
            Series("h", Column[Int32]([1], [False])),
            Series("value", Column[Int32]([99])),
        ]
    )
    var skipped = left.lazy().join_asof(
        null_group.lazy(), on="k", by=["g", "h"]
    )
    var absent = execute_asof_search(skipped)[0].copy()
    assert_true(absent.equals(skipped.collect(engine="cpu")))
    assert_true(absent.column("value").null_count() == left.height())


# requires: metal
def test_metal_asof_mixed_group_index_and_stable_duplicates() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.handoff import region_key
    from dataframe_metal.asof_search_plan import index_asof_groups

    var runtime = require_metal()
    var large = (Int64(1) << 42) + 7
    var symbol = Series(
        "symbol", StringColumn(["α", "β", "α", "α", "α", "x", "y", "z"])
    )
    var market = Series(
        "symbol", StringColumn(["β", "α", "α", "α", "α", "α", "α"])
    )
    var keys: List[String] = ["symbol", "venue", "live"]
    for coded in [False, True]:
        var left = DataFrame(
            [
                Series("k", Column[Int64]([4, 4, 4, 4, 4, 4, 4, 4])),
                symbol.cast(DataType.CATEGORICAL) if coded else symbol.copy(),
                Series(
                    "venue",
                    Column[Int64](
                        [large, large, 7, large, large, large, large, large]
                    ),
                ),
                Series(
                    "live",
                    BoolColumn(
                        [True, True, True, False, True, True, True, True],
                        [True, True, True, True, False, True, True, True],
                    ),
                ),
            ]
        )
        var right = DataFrame(
            [
                Series("k", Column[Int64]([3, 4, 1, 4, 3, 4, 4])),
                market.cast(DataType.CATEGORICAL) if coded else market.copy(),
                Series(
                    "venue",
                    Column[Int64](
                        [large, large, large, large, 7, large, large]
                    ),
                ),
                Series(
                    "live",
                    BoolColumn(
                        [True, True, True, True, True, False, True],
                        [True, True, True, True, True, True, False],
                    ),
                ),
                Series("price", Column[Int32]([11, 21, 22, 23, 31, 41, 99])),
            ]
        )
        var base = left.lazy().join_asof(right.lazy(), on="k", by=keys)
        var offered = plan_asof_search(base)
        assert_true(Bool(offered))
        var plan = offered.take()
        index_asof_groups(plan, left, right)
        assert_true(len(plan.group_starts) == 5)
        assert_true(
            plan.left_group_ids[4] == -1 and plan.left_group_ids[7] == -1
        )
        assert_true(region_key(base).startswith("asof_search:v2:by="))
        var expected = Series(
            "price",
            Column[Int32](
                [23, 11, 31, 41, 0, 0, 0, 0],
                [True, True, True, True, False, False, False, False],
            ),
        )
        var routed = base.profile(accelerator=runtime)
        assert_true(routed[0].equals(left.with_column(expected^)))
        var last = routed[1].height() - 1
        assert_true(routed[1].item(last, "result_device").string() == "metal")
        assert_true(routed[1].item(last, "gpu_completed_launches").int64() > 0)
        for strategy in ["backward", "forward", "nearest"]:
            for exact in [True, False]:
                var q = left.lazy().join_asof(
                    right.lazy(),
                    on="k",
                    by=keys,
                    strategy=strategy,
                    allow_exact_matches=exact,
                    tolerance=3,
                )
                var cpu = q.collect(
                    engine="cpu", optimize=False, streaming=False
                )
                assert_true(execute_asof_search(q, exact)[0].equals(cpu))


# requires: metal
def test_metal_asof_nullable_clock_and_group_boundaries() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var left = DataFrame(
        [
            Series("symbol", StringColumn(["β", "α", "α", "x"])),
            Series("k", Column[Int32]([4, 3, 1, 3])),
        ]
    )
    var right = DataFrame(
        [
            Series("symbol", StringColumn(["α", "β", "α", "α"])).cast(
                DataType.CATEGORICAL
            ),
            Series(
                "k", Column[Int32]([4, 0, 0, 2], [True, False, False, True])
            ),
            Series("v", Column[Int32]([5, 6, 7, 8])),
        ]
    )
    for strategy in ["backward", "forward", "nearest"]:
        var q = left.lazy().join_asof(
            right.lazy(), on="k", by=["symbol"], strategy=strategy
        )
        var cpu = q.collect(engine="cpu")
        assert_true(Bool(plan_asof_search(q)))
        var report = q.profile(accelerator=runtime)
        assert_true(report[0].equals(cpu))
        var last = report[1].height() - 1
        assert_true(report[1].item(last, "result_device").string() == "metal")
        var limited = q.copy()
        var obs = ArcPointer(DeviceObservation())
        limited._plan._device_observation = obs
        limited._plan._device_memory_limit = 16
        with assert_raises(contains="budget"):
            _ = execute_asof_search(limited)
        assert_true(obs[].launches.load() == 0)
        with assert_raises(contains="budget"):
            _ = q.profile(accelerator=MetalRuntime(memory_limit_bytes=16))
    var missing = left.lazy().join_asof(
        right.slice(1, 2).lazy(), on="k", by=["symbol"]
    )
    assert_false(Bool(plan_asof_search(missing)))
    var replay = missing.profile(accelerator=runtime)
    assert_true(replay[0].equals(missing.collect(engine="cpu")))
    var end = replay[1].height() - 1
    assert_true(replay[1].item(end, "result_device").string() == "cpu")
    assert_true(replay[1].item(end, "gpu_completed_launches").int64() == 0)


# requires: metal
def test_metal_asof_nearest_nulls_interrupt_duplicates() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var left = DataFrame([Series("k", Column[Int32]([1, 2, 3, 4, 5, 6, 7]))])
    var right = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [1, 2, 0, 4, 0, 4, 6, 0],
                    [True, True, False, True, False, True, True, False],
                ),
            ),
            Series("v", Column[Int32]([10, 20, 30, 40, 50, 60, 70, 80])),
        ]
    )
    # A missing key immediately after a run disallows an exact match.
    # A missing key inside a higher run limits which duplicate wins.
    var q = left.lazy().join_asof(right.lazy(), on="k", strategy="nearest")
    var expected = left.with_column(
        Series("v", Column[Int32]([10, 10, 40, 60, 70, 60, 70]))
    )
    assert_true(q.collect(engine="cpu").equals(expected))
    var report = q.profile(accelerator=runtime)
    assert_true(report[0].equals(expected))
    var last = report[1].height() - 1
    assert_true(report[1].item(last, "result_device").string() == "metal")
    assert_true(report[1].item(last, "gpu_completed_launches").int64() > 0)
    for reordered in [True, False]:
        var build = right.take(
            [5, 6, 4, 2, 1, 0, 3, 7]
        ) if reordered else right.copy()
        for strategy in ["backward", "forward", "nearest"]:
            for exact in [True, False]:
                var query = left.lazy().join_asof(
                    build.lazy(),
                    on="k",
                    strategy=strategy,
                    allow_exact_matches=exact,
                    tolerance=1,
                )
                assert_true(
                    execute_asof_search(query, exact)[0].equals(
                        query.collect(engine="cpu")
                    )
                )


def _native_comparisons(
    left: DataFrame, right: DataFrame, by: List[String], bounds: List[Float64]
) raises:
    from dataframe import AnyValue
    from std.testing import assert_equal

    for strategy in ["backward", "forward", "nearest"]:
        for exact in [False, True]:
            for i in range(-1, len(bounds)):
                var tolerance = Optional[AnyValue]()
                if i >= 0:
                    tolerance = AnyValue(bounds[i])
                var q = left.lazy().join_asof(
                    right.lazy(),
                    on="k",
                    by=by.copy(),
                    strategy=strategy,
                    allow_exact_matches=exact,
                    tolerance=tolerance^,
                )
                var expected = q.collect(
                    engine="cpu", optimize=False, streaming=False
                )
                var plan = plan_asof_search(q)
                assert_true(Bool(plan))
                for mapped in [True, False]:
                    var observation = ArcPointer(DeviceObservation())
                    q._plan._device_observation = observation
                    var actual = execute_asof_search(q, mapped)[0].copy()
                    assert_true(
                        actual.equals(expected),
                        strategy
                        + " "
                        + left.column("k").dtype().name()
                        + " tolerance "
                        + String(i)
                        + " exact "
                        + String(exact),
                    )
                    assert_true(observation[].completed_launches.load() > 0)
                    assert_equal(
                        observation[].download_bytes.load(),
                        Int64(4 * left.height()),
                    )


# requires: metal
def test_metal_asof_native_integers_preserve_distances() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    comptime widths: Array[DType, 8] = [
        DType.int8,
        DType.int16,
        DType.int32,
        DType.int64,
        DType.uint8,
        DType.uint16,
        DType.uint32,
        DType.uint64,
    ]
    comptime for pos in range(len(widths)):
        comptime D = widths[pos]
        var lo = Scalar[D].min
        var hi = Scalar[D].max
        var mid = Scalar[D](0)
        comptime if D.is_unsigned():
            mid = hi // 2
        var keys = Series(
            "k",
            Column[Scalar[D]](
                [lo, lo, lo + 1, mid, mid + 1, hi - 1, hi, lo],
                [True, True, True, True, True, True, True, False],
            ),
        ).slice(1, 7)
        var a = Series(
            "k", Column[Scalar[D]]([mid, lo, mid - 1, mid + 1, mid + 1, hi])
        ).slice(1, 5)
        var left = DataFrame(
            [keys.copy(), Series("g", Column[Int32]([1, 2, 1, 2, 1, 2, 1]))]
        )
        var right = DataFrame(
            [
                Series._from_chunks([a.slice(0, 2), a.slice(2, 3)]),
                Series("g", Column[Int32]([2, 1, 1, 1, 2])),
                Series("id", Column[Int32]([0, 1, 2, 3, 4])),
            ]
        )
        _native_comparisons(left, right, [], [0, 1])
        _native_comparisons(
            left, right.take([3, 2, 0, 4, 1]), ["g"], [1, Float64(UInt64.max)]
        )


# requires: metal
def test_metal_asof_floating_clocks_and_tolerance() raises:
    from tests.support.metal_outcomes import require_metal
    from std.memory import bitcast
    from std.testing import assert_equal

    var runtime = require_metal()
    var nan = Float64("nan")
    var inf = Float64("inf")
    var left_values = Series(
        "k",
        Column[Float64](
            [0, -inf, -1, -0.0, 0, 0.25, 0.5, 1, 2, inf, nan, 0],
            [
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                False,
            ],
        ),
    ).slice(1, 11)
    var right_values = Series(
        "k", Column[Float64]([1, -inf, -0.0, 0.0, 0.5, 0.5, 1.5, inf, nan])
    ).slice(1, 8)
    for dtype in [DataType.FLOAT16, DataType.FLOAT32, DataType.FLOAT64]:
        var left = DataFrame(
            [
                left_values.cast(dtype),
                Series("g", Column[Int32]([1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1])),
            ]
        )
        var right = DataFrame(
            [
                right_values.cast(dtype),
                Series("g", Column[Int32]([1, 2, 2, 1, 1, 2, 1, 2])),
                Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7])),
            ]
        )
        _native_comparisons(left, right, [], [-0.0, 0.249, 0.25, inf])
        var shuffled = right.take([7, 3, 0, 4, 5, 6, 1, 2])
        var unordered = left.lazy().join_asof(shuffled.lazy(), on="k")
        assert_true(plan_asof_search(unordered).value().indexed)
        _native_comparisons(left, shuffled, ["g"], [0.25, inf])
        var public_query = left.lazy().join_asof(
            shuffled.lazy(), on="k", strategy="nearest", tolerance=Float64(0.25)
        )
        var result, report = public_query.profile(accelerator=runtime)
        assert_true(result.equals(public_query.collect(engine="cpu")))
        assert_equal(
            report.item(report.height() - 1, "result_device").string(), "metal"
        )
    var mixed = Series(
        "k",
        Column[Float64](
            [1, 1, 7, 1, 2, nan, 3], [True, True, False, True, True, True, True]
        ),
    )
    var nullable = DataFrame(
        [mixed.copy(), Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6]))]
    )
    _native_comparisons(
        DataFrame([left_values.copy()]), nullable, [], [0.5, inf]
    )
    # Discriminating subnormals cannot depend on the GPU's floating mode.
    var small = bitcast[DType.float64](UInt64(1))
    var half = bitcast[DType.float16](UInt16(1))
    var single = bitcast[DType.float32](UInt32(1))
    for key in [
        Series("k", Column[Float16]([-half, 0, half])),
        Series("k", Column[Float32]([-single, 0, single])),
        Series("k", Column[Float64]([-small, 0, small])),
        Series("k", Column[Float64]([-1e308, 0, 1e308])),
    ]:
        var l = DataFrame([key.copy()])
        var r = DataFrame([key.copy(), Series("id", Column[Int32]([0, 1, 2]))])
        _native_comparisons(l, r, [], [0, small, inf])
        var q = l.lazy().join_asof(r.lazy(), on="k", strategy="nearest")
        var observed = ArcPointer(DeviceObservation())
        q._plan._device_observation = observed
        q._plan._device_memory_limit = 1
        with assert_raises(contains="budget"):
            _ = execute_asof_search(q)
        assert_equal(observed[].launches.load(), Int64(0))


# requires: metal
def test_metal_asof_tiles_reuse_the_right_index() raises:
    from dataframe import ListColumn
    from std.testing import assert_equal
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var n = 193
    var times = List[Int32]()
    var groups = List[Int32]()
    var valid = List[Bool]()
    for i in range(n + 3):
        times.append(Int32(i % 15 - 2))
        groups.append(Int32(i % 3))
        valid.append(i % 7 != 0)
    var payload = Series(
        "label", StringColumn(["a", "b", "unused", "d", "b", "a"])
    ).cast(DataType.CATEGORICAL)
    var lists = Series(
        "items",
        ListColumn(
            [0, 2, 2, 3, 3, 4, 5],
            Series(
                "value",
                Column[Int32](
                    [10, 11, 12, 13, 14], [True, False, True, True, True]
                ),
            ),
            [UInt8(55)],
        ),
    )
    var right = DataFrame(
        [
            Series("t", Column[Int32]([0, 2, 2, 4, 6, 9])),
            Series("g", Column[Int32]([0, 1, 1, 0, 1, 1])),
            Series._from_chunks([payload.slice(0, 2), payload.slice(2, 4)]),
            lists.copy(),
        ]
    )
    for nullable in [False, True]:
        var values = Series(
            "t", Column[Int32](times.copy(), valid.copy())
        ) if nullable else Series("t", Column[Int32](times.copy()))
        var left = DataFrame(
            [
                Series._from_chunks(
                    [values.slice(3, 59), values.slice(62, n - 59)]
                ),
                Series("g", Column[Int32](groups.copy())).slice(3, n),
            ]
        )
        for grouped in [False, True]:
            var by = List[String]()
            if grouped:
                by.append("g")
            for strategy in ["backward", "nearest", "forward"]:
                var q = left.lazy().join_asof(
                    right.lazy(),
                    on="t",
                    strategy=strategy,
                    by=by.copy(),
                    tolerance=2,
                )
                var expected = q.collect(
                    engine="cpu", optimize=False, streaming=False
                )
                var obs = ArcPointer(DeviceObservation())
                q._plan._device_observation = obs
                q._plan._device_memory_limit = 1425
                var actual = execute_asof_search(q)[0].copy()
                assert_true(actual.equals(expected), strategy)
                assert_true(actual.column("label").dtype() == payload.dtype())
                assert_true(actual.column("items").dtype() == lists.dtype())
                assert_true(actual.column("items").n_chunks() > 1)
                assert_true(obs[].completed_launches.load() > 1)
                assert_true(obs[].peak_reserved_bytes.load() <= 1425)
                assert_equal(obs[].download_bytes.load(), Int64(4 * n))
                if not nullable:
                    var uploaded = 4 * (n + right.height())
                    if grouped:
                        # Two groups plus the missing-group bucket. Both
                        # group bounds and the right key cross only once.
                        uploaded += 4 * (n + 6)
                    assert_equal(obs[].upload_bytes.load(), Int64(uploaded))
                if not grouped and not nullable and strategy == "backward":
                    # Right keys, one left key, ticket, staging and the
                    # one-byte placeholder for absent validity.
                    var one = (
                        left.slice(0, 1).lazy().join_asof(right.lazy(), on="t")
                    )
                    var observed = ArcPointer(DeviceObservation())
                    one._plan._device_observation = observed
                    one._plan._device_memory_limit = 44
                    with assert_raises(contains="budget"):
                        _ = execute_asof_search(one)
                    assert_equal(observed[].launches.load(), Int64(0))
                    one._plan._device_memory_limit = 45
                    assert_true(
                        execute_asof_search(one)[0].equals(
                            one.collect(engine="cpu")
                        )
                    )
