"""Measured whole-plan CPU producers with a retained-input Metal reducer."""
from dataframe._native import METAL_OBJECTS, linked
from std.memory import ArcPointer
from dataframe import DataFrame, DataType, Expr, LazyFrame
from dataframe.expr import COL
from dataframe.aggregation.expressions import _row_local
from dataframe.execution_observation import DeviceObservation
from dataframe.parallel import Crew
from dataframe.planning.context import (
    RetainedReduction,
    QueryContext,
    plan_shared_id,
)
from dataframe.planning.graph import plan_estimated_rows
from dataframe.planning.model import (
    DROP,
    FILTER,
    JOIN,
    SCAN_FRAME,
    SELECT,
    AGG,
    WITH_COLUMNS,
)
from dataframe.planning.properties import (
    _expr_signature,
    _field,
    _stream_rows,
)
from dataframe.planning.statistics import PlanStatistics, plan_distinct
from dataframe.query_execution.placement import (
    _handoff_selections,
    plan_handoff_plan,
)
from dataframe.vector.selection_batches import SelectionBatches
from dataframe.execution_settings import (
    DEVICE_MEMORY_BUDGET_REASON,
    is_device_memory_budget_error,
)
from .accelerator.faults import is_data_fault
from .calibration import retained_output_prefix, shape_keys
from dataframe.storage.string import StringColumn
from .selection_reduce import selection_execute, selection_supports


def retained_supports(plan: LazyFrame) raises -> Bool:
    ref ctx = plan._plan
    var top = len(ctx._nodes) - 1
    if (
        top < 2
        or ctx._nodes[0].kind != SCAN_FRAME
        or ctx._nodes[top].kind not in [SELECT, AGG]
    ):
        return False
    var producers = 0
    var joins = 0
    var pending: List[Int] = [ctx._nodes[top].left]
    while pending:
        var index = pending.pop()
        if index < 0:
            return False
        ref node = ctx._nodes[index]
        if node.kind == SCAN_FRAME:
            if plan_shared_id(ctx, node.source_slot()) >= 0:
                return False
            continue
        if node.kind == JOIN:
            joins += 1
            if joins > 1:
                return False
            pending.append(node.right)
            producers += 1
        elif node.kind == FILTER:
            if not _row_local(node.exprs):
                return False
            producers += 1
        elif node.kind != DROP and (
            node.kind not in [SELECT, WITH_COLUMNS] or not _stream_rows(node)
        ):
            return False
        pending.append(node.left)
    if producers == 0:
        return False
    var schema = ctx._execute(ctx._nodes[top].left, True)
    return selection_supports(plan_handoff_plan(ctx, top, List[Int](), schema))


def _bound_signature(
    expr: Expr, inputs: DataFrame, overwrite: Bool
) raises -> String:
    # Bind column reads by position. A terminal alias only names its result.
    # A WITH_COLUMNS definition can replace an existing slot or append one.
    var bound = expr.alias("")
    if overwrite and expr._name in inputs.columns():
        bound._name = String(inputs._index(expr._name))
    for i in range(len(bound._nodes)):
        if bound._nodes[i].op == COL:
            bound._nodes[i].text = String(inputs._index(bound._nodes[i].text))
    return _expr_signature(bound)


def _bound_names(names: List[String], schema: DataFrame) raises -> String:
    var key = String()
    for name in names:
        key += _field(String(schema._index(name)))
    return _field(key)


def retained_key(plan: LazyFrame) raises -> String:
    """Capture and placement use the same producer, selection and layout facts."""
    ref ctx = plan._plan
    var top = len(ctx._nodes) - 1
    var key = retained_output_prefix(len(ctx._nodes[top].exprs))
    if ctx._nodes[top].kind == AGG:
        ref root = ctx._nodes[top]
        key += (
            ":group_keys="
            + _bound_names(root.group_keys(), ctx._execute(root.left, True))
            + ":order="
            + String(Int(root.maintain_order))
        )
    var stats = PlanStatistics()
    var pending: List[Int] = [top]
    while pending:
        var index = pending.pop()
        ref node = ctx._nodes[index]
        key += ":" + String(node.kind)
        if node.kind == SCAN_FRAME:
            ref source = ctx._frames[node.source_slot()]
            var names = source.columns()
            if not names:
                return String()
            var projection = LazyFrame(_context=ctx.with_input(source)).select(
                names
            )
            var layout = shape_keys(projection, "retained_source")
            key += _field(layout[0]) + _field(layout[1])
            for column in source._columns:
                for chunk in column.chunks():
                    if (
                        chunk.dtype() == DataType.STRING
                        and chunk._data.isa[StringColumn]()
                    ):
                        key += String(
                            Int(Bool(chunk._data[StringColumn]._codes))
                        )
                    if chunk._residence():
                        return String()
        else:
            var inputs = ctx._execute(node.left, True)
            for expr in node.exprs:
                key += _field(
                    _bound_signature(expr, inputs, node.kind == WITH_COLUMNS)
                )
            if node.kind == FILTER:
                var rows = plan_estimated_rows(ctx, node.left)
                var kept = plan_estimated_rows(ctx, index)
                if rows <= 0 or kept < 0:
                    return String()
                key += ":density=" + String((kept * 8 + rows // 2) // rows)
            elif node.kind == JOIN:
                var rows = plan_estimated_rows(ctx, node.right)
                if rows <= 0:
                    return String()
                key += (
                    _field(String(node.how))
                    + _bound_names(node.join_left_keys(), inputs)
                    + _bound_names(
                        node.join_right_keys(), ctx._execute(node.right, True)
                    )
                )
                key += (
                    _field(node.join_suffix())
                    + String(Int(node.coalesce))
                    + ":validation="
                    + String(node.join_validate)
                    + ":build="
                    + String(rows)
                )
                for name in node.join_right_keys():
                    var distinct = plan_distinct(ctx, stats, node.right, name)
                    key += (
                        ":"
                        + String(distinct.source)
                        + "/"
                        + String(distinct.count)
                    )
                pending.append(node.right)
            elif node.kind == DROP:
                key += _bound_names(node.names, inputs)
            pending.append(node.left)
    return key^


def _try_retained[
    allow_budget_fallback: Bool
](region: QueryContext, batches: SelectionBatches) raises -> Optional[
    DataFrame
]:
    try:
        return selection_execute(region, batches)
    except error:
        var budget = allow_budget_fallback and is_device_memory_budget_error(
            error
        )
        if not budget and not is_data_fault(error):
            raise error^
        if region._device_observation:
            region._device_observation.value()[].cpu(
                DEVICE_MEMORY_BUDGET_REASON if budget else "data_fault_adjudication"
            )
        return None


def execute_retained(
    plan: LazyFrame,
    require_native: Bool = False,
    *,
    allow_budget_fallback: Bool = False,
) raises -> DataFrame:
    comptime if METAL_OBJECTS:
        return linked[
            _ExecuteRetainedEntry, "dataframe_native_execute_retained"
        ]()(plan, require_native, allow_budget_fallback)
    else:
        return _impl_execute_retained(
            plan, require_native, allow_budget_fallback=allow_budget_fallback
        )


def _impl_execute_retained(
    plan: LazyFrame,
    require_native: Bool = False,
    *,
    allow_budget_fallback: Bool = False,
) raises -> DataFrame:
    var ctx = plan._plan.copy()
    if not ctx._retained_reduction:
        ctx._retained_reduction = ArcPointer(RetainedReduction(String(), -1))
    ctx._selection_supports = selection_supports
    if allow_budget_fallback:
        ctx._selection_execute = _try_retained[True]
    else:
        ctx._selection_execute = _try_retained[False]
    if require_native and not ctx._device_observation:
        ctx._device_observation = ArcPointer(DeviceObservation())
    var crew = Crew.start()
    try:
        var result = _handoff_selections(ctx, len(ctx._nodes) - 1, 65536)
        if not result:
            raise Error("Metal retained-input reduction was declined")
        if (
            require_native
            and ctx._device_observation.value()[].status != "completed"
        ):
            raise Error("No completed native retained-input reduction")
        crew.release()
        return result.take()
    except error:
        crew.release()
        raise error^


comptime _ExecuteRetainedEntry = def(
    LazyFrame, Bool, Bool
) raises thin -> DataFrame


def _native_execute_retained(
    plan: LazyFrame, require_native: Bool, allow_budget_fallback: Bool
) raises -> DataFrame:
    return _impl_execute_retained(
        plan, require_native, allow_budget_fallback=allow_budget_fallback
    )
