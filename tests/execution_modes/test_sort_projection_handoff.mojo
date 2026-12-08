"""Sort handoff before the plain-projection CPU shortcut."""

# contract-group: execution.lifecycle
from std.collections import Dict
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, LazyFrame, Series, col
from dataframe.execution_report import ExecutionReport
from dataframe.execution_settings import (
    DEVICE_MEMORY_BUDGET_ERROR,
    DEVICE_MEMORY_BUDGET_REASON,
)
from dataframe.planning.context import QueryContext
from dataframe.planning.model import (
    HANDOFF_AUTO,
    HANDOFF_FORCED,
    HANDOFF_OFF,
    SORT,
)
from tests.support.group_strategy_reference import ScopedEnvironment


def _accept_sort(region: QueryContext) -> Bool:
    if len(region._nodes) != 2 or len(region._frames) != 1:
        return False
    ref node = region._nodes[1]
    return (
        node.kind == SORT
        and node.left == 0
        and node.sort_limit() == 4
        and node.sort_keys() == ["k"]
        and region._frames[0].columns() == ["k", "ticket"]
    )


def _accept_schema_only(region: QueryContext) -> Bool:
    return _accept_sort(region) and region._frames[0].height() == 0


def _decline(region: QueryContext) -> Bool:
    return False


def _fast(region: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return (String("test:projected_sort"), Float64(1))


def _slow(region: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return (String("test:projected_sort"), Float64(1_000_000))


def _unmeasured(region: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return (String("test:projected_sort"), Float64(-1))


def _submitted_sort(region: QueryContext) raises -> DataFrame:
    assert_true(_accept_sort(region))
    assert_equal(region._frames[0].height(), 5)
    var obs = region._device_observation.value()
    obs[].provider = "test sort"
    _ = obs[].launches.fetch_add(1)
    _ = obs[].completed_launches.fetch_add(1)
    return region._frames[0].take([1, 3, 4, 0])


def _budget(region: QueryContext) raises -> DataFrame:
    assert_true(_accept_sort(region))
    assert_equal(region._frames[0].height(), 5)
    raise Error(DEVICE_MEMORY_BUDGET_ERROR)


def _unexpected(region: QueryContext) raises -> DataFrame:
    raise Error("Declined sort should not submit")


def _projection(frame: DataFrame) -> LazyFrame:
    var query = frame.lazy().sort("k", maintain_order=True)
    query._plan._nodes[1].set_sort_limit(4)
    return query.select(col("ticket").alias("ranked_ticket"))


def test_sort_projection_handoff_preserves_tickets_reports_and_cpu_declines() raises:
    var frame = DataFrame(
        [
            Series("k", Column[Int32]([3, 1, 4, 1, 2])),
            Series("ticket", Column[Int64]([30, 10, 40, 11, 20])),
        ]
    )
    var expected = DataFrame(
        [Series("ranked_ticket", Column[Int64]([10, 11, 20, 30]))]
    )
    var path = String("build/test-projected-sort-placement.json")
    with open(path, "w") as f:
        f.write(
            '{"operators":{"test:projected_sort":{"cpu":{"fixed_ns":100,"row_ns":3}}}}'
        )
    var configured = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    for streaming in [False, True]:
        for mode in range(8):
            var request = HANDOFF_OFF if mode == 0 else (
                HANDOFF_FORCED if mode < 4 else HANDOFF_AUTO
            )
            var query = _projection(frame)._with_handoff(request)
            var scan = ArcPointer(Int(0))
            var report = ArcPointer(ExecutionReport())
            query._plan._nodes[0]._executions = scan.copy()
            query._plan._report = report.copy()
            query._plan._supports = _decline if mode == 2 else (
                _accept_schema_only if mode == 3 else _accept_sort
            )
            query._plan._estimate = _slow if mode == 5 else (
                _unmeasured if mode == 6 else _fast
            )
            query._plan._handoff_execute = _submitted_sort if mode in [
                1,
                4,
            ] else (_budget if mode == 7 else _unexpected)
            var index = len(query._plan._nodes) - 1
            # An empty schema probe sees the original type and renamed output
            # without executing the scan or the provider.
            var schema = query._plan._execute(index, True, streaming, 128)
            assert_equal(schema.columns(), ["ranked_ticket"])
            assert_equal(schema.column("ranked_ticket").dtype(), DataType.INT64)
            assert_equal(scan[], 0)
            var actual = query._plan._execute(index, False, streaming, 128)
            assert_true(actual.equals(expected))
            assert_equal(scan[], 1)
            if mode != 0:
                var record = report[].find(1).value().copy()
                var observed = record.device.value().copy()
                if mode in [1, 4]:
                    assert_equal(record.executor, "accel")
                    assert_equal(record.executions, 1)
                    assert_equal(observed[].result_device, "test sort")
                    assert_equal(observed[].completed_launches.load(), Int64(1))
                else:
                    # A late decline sorts the already-computed frame once;
                    # an early decline keeps projection and CPU sort fused.
                    assert_equal(record.executions, 1 if mode in [3, 7] else 0)
                    assert_equal(observed[].completed_launches.load(), Int64(0))
                    if mode == 7:
                        assert_equal(
                            observed[].reason, DEVICE_MEMORY_BUDGET_REASON
                        )
                    elif mode == 5:
                        assert_equal(
                            observed[].reason, "cost_model_prefers_cpu"
                        )
                    elif mode == 6:
                        assert_equal(observed[].reason, "missing_calibration")
                    else:
                        assert_equal(
                            observed[].reason, "unsupported_operator_or_dtype"
                        )
    _ = configured^


def test_sort_projection_consumes_prefetch_and_keeps_outer_slice_offset() raises:
    var frame = DataFrame(
        [
            Series("k", Column[Int32]([3, 1, 4, 1, 2])),
            Series("ticket", Column[Int64]([30, 10, 40, 11, 20])),
        ]
    )
    var query = _projection(frame)._with_handoff(HANDOFF_FORCED)
    query._plan._supports = _accept_sort
    query._plan._handoff_execute = _unexpected
    var scan = ArcPointer(Int(0))
    query._plan._nodes[0]._executions = scan.copy()
    var prefetched = ArcPointer(Dict[Int, DataFrame]())
    prefetched[][1] = frame.take([1, 3, 4, 0])
    query._plan._prefetched = prefetched
    var projected = query._plan._execute(2, False, False, 128)
    assert_equal(projected.height(), 4)
    assert_equal(projected.item(2, "ranked_ticket").int64(), Int64(20))
    assert_equal(scan[], 0)
    assert_equal(len(query._plan._prefetched.value()[]), 0)

    for streaming in [False, True]:
        var context = String(
            "streaming=true" if streaming else "streaming=false"
        )
        var sliced = (
            _projection(frame).slice(2, 2)._with_handoff(HANDOFF_FORCED)
        )
        var scans = ArcPointer(Int(0))
        var report = ArcPointer(ExecutionReport())
        sliced._plan._nodes[0]._executions = scans.copy()
        sliced._plan._report = report.copy()
        sliced._plan._supports = _accept_sort
        sliced._plan._handoff_execute = _submitted_sort
        var result = sliced._plan._execute(
            len(sliced._plan._nodes) - 1, False, streaming, 128
        )
        assert_true(
            result.equals(
                DataFrame([Series("ranked_ticket", Column[Int64]([20, 30]))])
            )
        )
        assert_equal(scans[], 1, context)
        var record = report[].find(1).value().copy()
        assert_equal(record.executions, 1, context)
        assert_equal(record.executor, "accel", context)
        assert_equal(record.input_rows, 5, context)
        assert_equal(record.output_rows, 4, context)
        var observed = record.device.value().copy()
        assert_equal(observed[].launches.load(), Int64(1), context)
        assert_equal(observed[].completed_launches.load(), Int64(1), context)
