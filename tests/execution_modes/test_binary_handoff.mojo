"""Provider-neutral schema, materialization, and replay contracts for a binary handoff."""
# contract-group: execution.lifecycle
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.execution_report import ExecutionReport
from dataframe.execution_settings import (
    DEVICE_MEMORY_BUDGET_ERROR,
    DEVICE_MEMORY_BUDGET_REASON,
)
from dataframe.planning.context import QueryContext
from dataframe.planning.model import (
    FILTER,
    HANDOFF_AUTO,
    HANDOFF_FORCED,
    HANDOFF_OFF,
    JOIN,
    SCAN_FRAME,
    SORT,
)
from dataframe.query_execution.pipeline import _stream_head
from dataframe.query_execution.placement import plan_handoff_region
from tests.support.group_strategy_reference import ScopedEnvironment


def _shape(region: QueryContext) -> Bool:
    if len(region._frames) != 2 or len(region._nodes) != 3:
        return False
    ref join = region._nodes[2]
    return (
        join.kind == JOIN
        and join.left == 0
        and join.right == 1
        and region._nodes[0].source_slot() == 0
        and region._nodes[1].source_slot() == 1
        and region._frames[0].columns() == ["k", "ticket"]
        and region._frames[1].columns() == ["k", "build_ticket"]
    )


def _schema(region: QueryContext) -> Bool:
    return (
        _shape(region)
        and region._frames[0].height() == 0
        and region._frames[1].height() == 0
    )


def _reject_schema(region: QueryContext) -> Bool:
    return False


def _both(region: QueryContext) -> Bool:
    return _schema(region) or (
        _shape(region)
        and region._frames[0].height() == 5
        and region._frames[1].height() == 3
    )


def _price(region: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return (String("test:two_input_join"), Float64(1))


def _fail_before_submission(region: QueryContext) raises -> DataFrame:
    assert_true(_both(region) and not _schema(region))
    assert_equal(region._frames[0].item(4, "ticket").int64(), Int64(40))
    assert_equal(region._frames[1].item(2, "build_ticket").int64(), Int64(90))
    raise Error(DEVICE_MEMORY_BUDGET_ERROR)


def _unexpected_submission(region: QueryContext) raises -> DataFrame:
    raise Error("Schema or layout decline must not submit")


def test_handoff_join_schema_and_layout_and_budget_reuse_both_inputs() raises:
    var left_keys: List[Int64] = [3, 2, 1, 3, 4]
    var right_keys: List[Int64] = [3, 3, 4]
    var tickets: List[Int64] = [0, 10, 20, 30, 40]
    var build_tickets: List[Int64] = [70, 80, 90]
    var left = DataFrame(
        [
            Series("k", Column[Int64](left_keys^)),
            Series("ticket", Column[Int64](tickets^)),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int64](right_keys^)),
            Series("build_ticket", Column[Int64](build_tickets^)),
        ]
    )
    # Only this mock executor uses a fixed price to reach the budget branch.
    var path = String("build/test-two-input-placement.json")
    with open(path, "w") as f:
        f.write(
            '{"operators":{"test:two_input_join":{"cpu":{"fixed_ns":100,"row_ns":3}}}}'
        )
    var configured = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    for mode in range(3):
        var plan = (
            left.lazy()
            .join(right.lazy(), on="k", how="semi")
            ._with_handoff(HANDOFF_AUTO if mode == 2 else HANDOFF_FORCED)
        )
        var counts = List[ArcPointer[Int]]()
        for index in range(len(plan._plan._nodes)):
            if plan._plan._nodes[index].kind == SCAN_FRAME:
                var count = ArcPointer(Int(0))
                plan._plan._nodes[index]._executions = count.copy()
                counts.append(count^)
        assert_equal(len(counts), 2)
        plan._plan._supports = _reject_schema
        if mode == 1:
            plan._plan._supports = _schema
        elif mode == 2:
            plan._plan._supports = _both
        plan._plan._estimate = _price
        plan._plan._handoff_execute = (
            _fail_before_submission if mode == 2 else _unexpected_submission
        )
        var terminal = len(plan._plan._nodes) - 1
        var report = ArcPointer(ExecutionReport())
        plan._plan._report = report.copy()
        var actual = plan_handoff_region(plan._plan, terminal, False, 128)
        var decision = report[].find(terminal).value().device.value().copy()
        assert_equal(
            decision[].reason,
            String(
                DEVICE_MEMORY_BUDGET_REASON if mode
                == 2 else "unsupported_operator_or_dtype"
            ),
        )
        if mode == 0:
            assert_true(not actual)
            assert_equal(counts[0][], 0)
            assert_equal(counts[1][], 0)
        else:
            assert_true(Bool(actual))
            var wanted: List[Int] = [0, 3, 4]
            assert_true(actual.value().equals(left.take(wanted)))
            assert_equal(counts[0][], 1)
            assert_equal(counts[1][], 1)
    _ = configured^


def _bounded_integer_sort_schema(region: QueryContext) -> Bool:
    if len(region._nodes) != 2 or len(region._frames) != 1:
        return False
    ref sort = region._nodes[1]
    ref frame = region._frames[0]
    if (
        frame.height() != 0
        or sort.kind != SORT
        or sort.sort_limit() != 10
        or len(sort.sort_keys()) != 1
    ):
        return False
    for column in frame._columns:
        if column.name() == sort.sort_keys()[0]:
            return column.dtype() == DataType.INT64
    return False


def test_stream_topn_defers_only_a_forced_supported_sort_to_handoff() raises:
    var frame = DataFrame(
        [
            Series("k", Column[Int64]([4, -1, 7, 0, 9])),
            Series("f", Column[Float64]([9, 6, 2, 5, 1])),
        ]
    )
    for shape in range(4):
        var source = frame.lazy()
        var keys: List[String] = ["k"]
        if shape == 1:
            keys.append("f")
        elif shape == 2:
            keys = ["f"]
        elif shape == 3:
            source = source.filter(col("k") > 0)
        var query = source.sort(keys).slice(4, 6)._optimized()
        for mode in [HANDOFF_OFF, HANDOFF_AUTO, HANDOFF_FORCED]:
            var plan = query._with_handoff(mode)
            var scans = ArcPointer(Int(0))
            plan._plan._nodes[0]._executions = scans.copy()
            plan._plan._supports = _bounded_integer_sort_schema
            plan._plan._handoff_execute = _unexpected_submission
            var terminal = len(plan._plan._nodes) - 1
            var head = _stream_head(plan._plan, terminal, 128, 0)
            assert_equal(len(head.plan), 0)
            if mode == HANDOFF_FORCED and shape in [0, 3]:
                assert_equal(len(head.head), 0)
            else:
                assert_equal(len(head.head), 1)
                assert_equal(head.head[0].top, 10)
                assert_equal(
                    head.head[0].top_node, plan._plan._nodes[terminal].left
                )
            assert_equal(scans[], 0)


def _filter_or_sort(region: QueryContext) -> Bool:
    return len(region._nodes) == 2 and region._nodes[1].kind in [FILTER, SORT]


def _filter_and_sort(region: QueryContext) -> Bool:
    return _filter_or_sort(region) or (
        len(region._nodes) == 3
        and region._nodes[1].kind == FILTER
        and region._nodes[2].kind == SORT
    )


def _submit_filtered_sort(region: QueryContext) raises -> DataFrame:
    ref input = region._frames[0]
    ref node = region._nodes[len(region._nodes) - 1]
    var obs = region._device_observation.value()
    _ = obs[].launches.fetch_add(1)
    _ = obs[].completed_launches.fetch_add(1)
    var original: List[Int64] = [3, -1, 2, 4, 1]
    if node.kind == FILTER:
        assert_equal(input.column("k").int64().to_list(), original)
        obs[].provider = "test filter"
        return input.take([0, 2, 3, 4])
    var order: List[Int]
    if len(region._nodes) == 3:
        # Preferred combined submission sees the original input once.
        assert_equal(input.column("k").int64().to_list(), original)
        obs[].provider = "test fused sort"
        order = [4, 2, 0, 3]
    else:
        # A standalone submission sees only the filter result.
        var filtered: List[Int64] = [3, 2, 4, 1]
        assert_equal(input.column("k").int64().to_list(), filtered)
        obs[].provider = "test standalone sort"
        order = [3, 1, 0, 2]
    var result = input.take(order)
    if node.sort_limit() >= 0:
        return result.slice(0, node.sort_limit())
    return result^


def test_filtered_sort_prefers_combined_offer_and_runs_its_child_once() raises:
    var frame = DataFrame([Series("k", Column[Int64]([3, -1, 2, 4, 1]))])
    for streaming in [False, True]:
        for bounded in [False, True]:
            for fused in [False, True]:
                var q = (
                    frame.lazy()
                    .filter(col("k") > 0)
                    .sort("k", maintain_order=True)
                )
                if bounded:
                    q = q.slice(1, 2)
                var plan = q._optimized()._with_handoff(HANDOFF_FORCED)
                var report = ArcPointer(ExecutionReport())
                var scans = ArcPointer(Int(0))
                plan._plan._report = report.copy()
                plan._plan._nodes[0]._executions = scans.copy()
                plan._plan._supports = (
                    _filter_and_sort if fused else _filter_or_sort
                )
                plan._plan._handoff_execute = _submit_filtered_sort
                var actual = plan._plan._execute(
                    len(plan._plan._nodes) - 1, False, streaming, 128
                )
                var expected: List[Int64] = [1, 2, 3, 4]
                if bounded:
                    expected = [2, 3]
                assert_equal(actual.column("k").int64().to_list(), expected)
                assert_equal(scans[], 1)
                var sorted = report[].find(2).value().copy()
                assert_equal(sorted.executions, 1)
                assert_equal(
                    sorted.device.value()[].completed_launches.load(), Int64(1)
                )
                assert_equal(sorted.input_rows, 5 if fused else 4)
                assert_equal(
                    sorted.device.value()[].provider,
                    "test fused sort" if fused else "test standalone sort",
                )
                if not fused:
                    var filtered = report[].find(1).value().copy()
                    assert_equal(filtered.executions, 1)
                    assert_equal(
                        filtered.device.value()[].completed_launches.load(),
                        Int64(1),
                    )
