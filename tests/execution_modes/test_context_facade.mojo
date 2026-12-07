"""A facade preserves an existing context's callbacks, state and input owners."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_false
from dataframe import Column, DataFrame, Series
from dataframe.io.csv import CsvSchema
from dataframe.lazy_api import _from_context
from dataframe.planning.context import QueryContext
from dataframe.planning.model import HANDOFF_FORCED
from dataframe.planning.node_builders import _frame_scan_node


def _execute(
    context: QueryContext, index: Int, schema: Bool, streaming: Bool, batch: Int
) raises -> DataFrame:
    assert_equal(index, 0)
    assert_equal(batch, 123)
    return context._frames[0].copy()


def _collect(
    context: QueryContext, optimize: Bool, streaming: Bool, batch: Int
) raises -> DataFrame:
    assert_equal(batch, 456)
    return context._frames[0].slice(1, 1)


def _supports(context: QueryContext) -> Bool:
    return context._optimized and context._report_node_base == 17


def _estimate(context: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return (String(context._origin_rows.get(0, -1)), Float64(rows + 3))


def _handoff(context: QueryContext) raises -> DataFrame:
    return context._frames[0].slice(2, 1)


def test_context_facade_preserves_callbacks_state_and_input_owners() raises:
    var expected = DataFrame([Series("v", Column[Int64]([11, 22, 33]))])
    var context = QueryContext(
        [_frame_scan_node(slot=0)],
        [expected.copy()],
        [Optional[CsvSchema]()],
        _execute,
        _collect,
        _supports,
        _estimate,
        _handoff,
    )
    context._optimized = True
    context._handoff = HANDOFF_FORCED
    context._report_node_base = 17
    context._origin_rows[0] = 29
    context._device_memory_limit = 4096
    var frame = _from_context(context^)
    ref plan = frame._plan
    assert_false(Bool(frame._layout))
    assert_equal(plan._handoff, HANDOFF_FORCED)
    assert_equal(plan.device_memory_limit(), 4096)
    assert_equal(plan._frames[0].item(0, "v").int64(), Int64(11))
    assert_equal(plan._executor(plan, 0, False, True, 123).height(), 3)
    assert_equal(
        plan._collector(plan, False, True, 456).item(0, "v").int64(), Int64(22)
    )
    assert_equal(plan._supports(plan), True)
    assert_equal(plan._estimate(plan, 5), (String("29"), Float64(8)))
    assert_equal(plan._handoff_execute(plan).item(0, "v").int64(), Int64(33))
