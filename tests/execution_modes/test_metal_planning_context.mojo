"""Normalization keeps the caller's callbacks instead of registering a backend."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, LazyFrame, Series, col, lit
from dataframe.execution_observation import DeviceObservation
from dataframe.io.csv import CsvSchema
from dataframe.planning.context import QueryContext
from dataframe.planning.model import HANDOFF_OFF
from dataframe.planning.node_builders import _frame_scan_node
from dataframe_metal.region_plan import normalize_region


def _execute(
    context: QueryContext, index: Int, schema: Bool, streaming: Bool, batch: Int
) raises -> DataFrame:
    assert_equal(index, 0)
    if schema:
        return context._frames[0].clear()
    return context._frames[0].slice(0, 2)


def _collect(
    context: QueryContext, optimize: Bool, streaming: Bool, batch: Int
) raises -> DataFrame:
    return context._frames[0].slice(1, 1)


def _supports(context: QueryContext) -> Bool:
    return context._report_node_base == 73


def _estimate(context: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return (String("custom"), Float64(rows + 7))


def _handoff(context: QueryContext) raises -> DataFrame:
    return context._frames[0].slice(2, 1)


# requires: metal
def test_metal_normalization_preserves_input_callbacks_and_budget() raises:
    var input = DataFrame([Series("v", Column[Int64]([11, 22, 33]))])
    var context = QueryContext(
        [_frame_scan_node(slot=0)],
        [input.copy()],
        [Optional[CsvSchema]()],
        _execute,
        _collect,
        _supports,
        _estimate,
        _handoff,
    )
    context._device_memory_limit = 4096
    context._device_observation = ArcPointer(DeviceObservation())
    var query = (
        LazyFrame(_context=context^)
        .with_columns((col("v") + lit(Int64(1))).alias("w"))
        .select(col("w").sum().alias("out"))
    )
    var normalized = normalize_region(query)
    assert_true(Bool(normalized))
    var result = normalized.take()
    ref plan = result._plan
    assert_false(Bool(result._layout))
    assert_equal(len(plan._nodes), 2)
    assert_equal(len(plan._frames), 1)
    assert_equal(plan._frames[0].item(0, "v").int64(), Int64(11))
    assert_equal(plan._handoff, HANDOFF_OFF)
    assert_false(plan._optimized)
    assert_equal(plan._report_node_base, 0)
    assert_equal(plan.device_memory_limit(), 4096)
    assert_true(Bool(plan._device_observation))
    assert_equal(plan._executor(plan, 0, False, True, 123).height(), 2)
    assert_equal(
        plan._collector(plan, False, True, 456).item(0, "v").int64(), Int64(22)
    )
    plan._report_node_base = 73
    assert_true(plan._supports(plan))
    assert_equal(plan._estimate(plan, 5), (String("custom"), Float64(12)))
    assert_equal(plan._handoff_execute(plan).item(0, "v").int64(), Int64(33))
