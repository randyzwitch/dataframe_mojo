"""Direct Metal as-of search preserves sorted-key CPU semantics."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false
from dataframe import Column, DataFrame, DataType, Series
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
def test_metal_asof_search_declines_unverified_shapes() raises:
    var left = DataFrame([Series("k", Column[Int32]([1, 2]))])
    var sorted = DataFrame([Series("k", Column[Int32]([1, 2]))])
    var unsorted = DataFrame([Series("k", Column[Int32]([2, 1]))])
    assert_false(
        Bool(plan_asof_search(left.lazy().join_asof(unsorted.lazy(), on="k")))
    )
    var null_right = DataFrame(
        [Series("k", Column[Int32]([1, 0], [True, False]))]
    )
    assert_false(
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
def test_metal_grouped_asof_declines_unverified_group_shapes() raises:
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
    assert_false(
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
    assert_false(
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
        ]
    )
    assert_false(
        Bool(
            plan_asof_search(
                left.lazy().join_asof(null_group.lazy(), on="k", by=["g", "h"])
            )
        )
    )
