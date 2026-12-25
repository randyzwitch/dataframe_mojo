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
    for strategy in ["backward", "forward"]:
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
    assert_false(
        Bool(
            plan_asof_search(
                left.lazy().join_asof(sorted.lazy(), on="k", strategy="nearest")
            )
        )
    )
    assert_false(
        Bool(
            plan_asof_search(
                left.lazy().join_asof(sorted.lazy(), on="k", tolerance=1)
            )
        )
    )
    var by_left = DataFrame(
        [Series("k", Column[Int32]([1, 2])), Series("g", Column[Int32]([1, 1]))]
    )
    var by_right = DataFrame(
        [Series("k", Column[Int32]([1, 2])), Series("g", Column[Int32]([1, 1]))]
    )
    assert_false(
        Bool(
            plan_asof_search(
                by_left.lazy().join_asof(by_right.lazy(), on="k", by=["g"])
            )
        )
    )
