"""Ordered inequality keys, CPU pair order and bounded ticket expansion."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_equal, assert_raises
from dataframe import Column, DataFrame, LazyFrame, Series, StringColumn, col
from dataframe.execution_observation import DeviceObservation
from dataframe.planning.node_builders import _range_join_node
from dataframe_metal.range_search import plan_range_search, execute_range_search
from tests.support.metal_outcomes import require_metal


def _region(a: DataFrame, b: DataFrame, op: String) raises -> LazyFrame:
    # Direct provider input, including sizes where the optimizer normally
    # leaves a tiny cross join and filter to the CPU.
    var q = a.lazy().join(b.lazy(), how="cross")
    q._plan._nodes[2] = _range_join_node(
        ["x"], ["y"], op, "_other", left=0, right=1
    )
    return q^


# requires: metal
def test_metal_range_search_comparisons_nulls_and_duplicate_order() raises:
    _ = require_metal()
    var probes = Series(
        "x",
        Column[Int32](
            [88, 1, 2, 3, 0, Int32.min, Int32.max, 10],
            [True, True, False, True, True, True, True, True],
        ),
    ).slice(1, 7)
    var points = Series(
        "y",
        Column[Int32](
            [99, -2, 1, 1, 99, 3, 3, Int32.max],
            [True, True, True, True, False, True, True, True],
        ),
    )
    var a = DataFrame(
        [
            Series._from_chunks([probes.slice(0, 3), probes.slice(3, 4)]),
            Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6])),
        ]
    )
    var b = DataFrame(
        [
            Series._from_chunks([points.slice(1, 2), points.slice(3, 5)]),
            Series("id", Column[Int32]([10, 11, 12, 13, 14, 15, 16])),
            Series("label", StringColumn(["a", "b", "c", "d", "e", "f", "g"])),
        ]
    )
    for op in ["<", "<=", ">", ">="]:
        var query = _region(a, b, op)
        var offered = plan_range_search(query)
        assert_true(Bool(offered))
        var expected = query.collect(engine="cpu")
        for mapped in [True, False]:
            var seen = ArcPointer(DeviceObservation())
            query._plan._device_observation = seen
            var result = execute_range_search(query, offered.value(), mapped)
            assert_true(result[0].equals(expected))
            assert_equal(seen[].completed_launches.load(), Int64(1))
            assert_equal(seen[].download_bytes.load(), Int64(4 * a.height()))
    var missing = DataFrame(
        [Series("y", Column[Int32]([0, 0], [False, False]))]
    )
    var nulls = _region(a, missing, "<=")
    var accepted = plan_range_search(nulls)
    assert_true(Bool(accepted))
    assert_true(
        execute_range_search(nulls, accepted.value())[0].equals(
            nulls.collect(engine="cpu")
        )
    )
    var unsorted = DataFrame([Series("y", Column[Int32]([1, 3, 2]))])
    assert_true(not plan_range_search(_region(a, unsorted, ">")))
    assert_true(not plan_range_search(_region(a, b, ">,<")))
    var empty = _region(a.clear(), b, "<=")
    var no_probes = plan_range_search(empty)
    assert_true(Bool(no_probes))
    assert_true(
        execute_range_search(empty, no_probes.value())[0].equals(
            empty.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_range_search_user_route_and_point_side() raises:
    var device = require_metal()
    for flip in [False, True]:
        var x = List[Int64]()
        var y = List[Int64]()
        var ids = List[Int32]()
        for i in range(96):
            x.append(Int64(i // 3) + (Int64(1) << 54))
            y.append(Int64((i * 7) % 53) + (Int64(1) << 54))
            ids.append(Int32(i))
        var points = DataFrame(
            [
                Series("x", Column[Int64](x^)).slice(3, 64),
                Series("id", Column[Int32](ids^)).slice(3, 64),
            ]
        )
        var probes = DataFrame([Series("y", Column[Int64](y^))])
        var query = (
            points.lazy()
            .join_where(
                probes.lazy(), [col("x") <= col("y")]
            ) if flip else probes.lazy()
            .join_where(points.lazy(), [col("x") <= col("y")])
        )
        var expected = query.collect(engine="cpu")
        var profile = query.profile(accelerator=device)
        assert_true(profile[0].equals(expected))
        var used = False
        ref report = profile[1]
        for i in range(report.height()):
            if (
                report.item(i, "result_used").bool()
                and report.item(i, "result_device").string() == "metal"
            ):
                assert_true(
                    report.item(i, "gpu_completed_launches").int64() > 0
                )
                used = True
        assert_true(used)


# requires: metal
def test_metal_range_search_budget_checks_actual_pairs_after_search() raises:
    _ = require_metal()
    var a = DataFrame(
        [Series("x", Column[Int32](List[Int32](length=128, fill=1)))]
    )
    var b = DataFrame(
        [Series("y", Column[Int32](List[Int32](length=128, fill=2)))]
    )
    var dense = _region(a, b, "<")
    var plan = plan_range_search(dense)
    assert_true(Bool(plan))
    var seen = ArcPointer(DeviceObservation())
    dense._plan._device_observation = seen
    dense._plan._device_memory_limit = 65536
    with assert_raises(contains="memory budget"):
        _ = execute_range_search(dense, plan.value(), False)
    assert_equal(seen[].completed_launches.load(), Int64(1))
    var sparse = _region(a, b, ">")
    sparse._plan._device_memory_limit = 65536
    var selected = plan_range_search(sparse)
    assert_true(Bool(selected))
    assert_equal(
        execute_range_search(sparse, selected.value(), False)[0].height(), 0
    )
