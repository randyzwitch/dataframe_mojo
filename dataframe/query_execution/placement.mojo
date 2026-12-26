"""CPU/accelerator region placement through provider-neutral runtime ports."""
from dataframe.execution_settings import (
    DEVICE_MEMORY_BUDGET_REASON,
    is_device_memory_budget_error,
)
from dataframe.dtype import DataType
from dataframe.expr import COL, SUM, COUNT
from dataframe.frame import (
    DataFrame,
)
from dataframe.optimizer.passes import (
    plan_optimized,
)
from dataframe.placement import (
    LinearCost,
    crossover_rows,
    load_costs,
)
from dataframe.planning.context import (
    QueryContext,
    _context_estimate,
    _context_handoff,
    _context_supports,
    plan_computed_slot,
)
from dataframe.planning.explain import (
    plan_label,
)
from dataframe.planning.graph import (
    plan_estimated_rows,
)
from dataframe.planning.model import (
    AGG,
    GROUPING_SETS,
    DROP,
    ASOF,
    RANGE_JOIN,
    FILL_NULL_STRATEGY,
    EXPLODE,
    UNIQUE,
    DROP,
    FILTER,
    HANDOFF_AUTO,
    HANDOFF_FORCED,
    HANDOFF_OFF,
    JOIN,
    SCAN_FRAME,
    CONCAT,
    ROW_INDEX,
    SELECT,
    REVERSE,
    SLICE,
    TAIL,
    GATHER_EVERY,
    GATHER,
    SHIFT,
    UPSAMPLE,
    UNNEST,
    UNPIVOT,
    GROUP_BY_DYNAMIC,
    PIVOT,
    ROLLING,
    SORT,
    WITH_COLUMNS,
)
from dataframe.planning.properties import _is_scan
from dataframe.query_execution.handoff_plan import (
    plan_handoff_input,
    plan_handoff_plan,
    plan_supported_handoff,
)
from dataframe.query_execution.pipeline import plan_selection_batches
from dataframe.query_execution.reporting import (
    plan_record,
    plan_observe,
)
from std.collections import (
    Dict,
    Optional,
)
from std.time import (
    perf_counter_ns,
)


def _placement(
    region: QueryContext, rows: Int, cpu_costs: Dict[String, LinearCost]
) -> Tuple[Bool, String]:
    """Whether the accelerator is estimated faster for `region` at `rows`
    input rows, and both estimates as text for profiles. False, keeping the
    CPU, when either side has no measured cost."""
    var estimate = _context_estimate(region, rows)
    var cpu = cpu_costs.get(estimate[0])
    if estimate[1] < 0 or not cpu:
        return (False, String(" (no measured cost)"))
    var cpu_ns = cpu.value().ns(rows)
    var costs = (
        " (accel "
        + String(round(estimate[1] / 1e6, 3))
        + " ms, cpu "
        + String(round(cpu_ns / 1e6, 3))
        + " ms, "
        + String(rows)
        + " rows)"
    )
    return (estimate[1] < cpu_ns, costs^)


def _handoff_kind(kind: Int) -> Bool:
    return kind in [
        SELECT,
        AGG,
        GROUPING_SETS,
        FILTER,
        DROP,
        WITH_COLUMNS,
        SORT,
        JOIN,
        REVERSE,
        SLICE,
        TAIL,
        GATHER_EVERY,
        GATHER,
        SHIFT,
        UPSAMPLE,
        UNNEST,
        UNPIVOT,
        GROUP_BY_DYNAMIC,
        PIVOT,
        ROLLING,
        ASOF,
        RANGE_JOIN,
        UNIQUE,
        EXPLODE,
        ROW_INDEX,
        FILL_NULL_STRATEGY,
    ]


def _whole_selection(self: QueryContext) -> Bool:
    # Offer group edges, ordered unique and cardinality as linear plans
    # before splitting off a sort or unique producer. The provider
    # checks the exact expressions and key types.
    if self._handoff != HANDOFF_FORCED or len(self._nodes) not in [
        2,
        3,
        4,
        6,
        9,
    ]:
        return False
    # Collection initializes the memo before executing the root. A populated
    # memo can represent an already evaluated stage that must not be repeated.
    if self._prefetched and len(self._prefetched.value()[]) > 0:
        return False
    ref scan = self._nodes[0]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or plan_computed_slot(self, scan.source_slot())
    ):
        return False
    if len(self._nodes) == 9:
        # Only offer a two-scan bounded update as an intact selection.
        ref right = self._nodes[2]
        return (
            self._nodes[8].kind == DROP
            and right.kind == SCAN_FRAME
            and not right.source_failure
            and not plan_computed_slot(self, right.source_slot())
            and _context_supports(self)
        )
    var chain: List[Int] = [
        ROW_INDEX,
        WITH_COLUMNS,
        FILTER,
        SORT,
        SELECT,
    ] if len(self._nodes) == 6 else [SELECT, UNIQUE, SELECT]
    if len(self._nodes) == 2:
        chain = [UNIQUE]
    elif len(self._nodes) == 3:
        chain = [SORT, UNIQUE]
    elif len(self._nodes) == 6 and self._nodes[5].kind == DROP:
        chain = [ROW_INDEX, SORT, UNIQUE, SORT, DROP]
    for i in range(len(chain)):
        ref stage = self._nodes[i + 1]
        if stage.kind != chain[i] or stage.left != i or stage.right >= 0:
            return False
    return _context_supports(self)


def _direct_concat_context(
    self: QueryContext, index: Int
) -> Optional[QueryContext]:
    if (
        index == 2
        and len(self._nodes) == 3
        and self._nodes[index].kind == CONCAT
    ):
        if (
            self._nodes[0].kind != SCAN_FRAME
            or self._nodes[1].kind != SCAN_FRAME
        ):
            return None
        if self._prefetched and len(self._prefetched.value()[]) > 0:
            return None
        for i in range(2):
            if self._nodes[i].source_failure or plan_computed_slot(
                self, self._nodes[i].source_slot()
            ):
                return None
        var direct = self.copy()
        direct._handoff = HANDOFF_OFF
        return direct^
    if index != 3 or len(self._nodes) != 4:
        return None
    ref left_scan = self._nodes[0]
    ref right_scan = self._nodes[1]
    ref concat = self._nodes[2]
    ref sort = self._nodes[3]
    if (
        left_scan.kind != SCAN_FRAME
        or right_scan.kind != SCAN_FRAME
        or concat.kind != CONCAT
        or concat.left != 0
        or concat.right != 1
        or sort.kind != SORT
        or sort.left != 2
    ):
        return None
    var context = self.copy()
    context._handoff = HANDOFF_OFF
    return context^


def plan_handoff_region(
    self: QueryContext, index: Int, streaming: Bool, batch_size: Int
) raises -> Optional[DataFrame]:
    """Node `index`'s result when it is handed to the provider; None to
    execute it as usual.

    A projection or aggregation is offered with the filters directly
    below it. The provider decides from the input's schema alone, before
    any input runs. HANDOFF_FORCED hands every accepted node over.
    HANDOFF_AUTO compares the provider's estimate with the CPU's
    measured cost for the same operator (`placement.mojo`) at the
    input's rows: estimated from the plan when `_estimated_rows` can,
    before anything runs, so a node the CPU keeps executes exactly as
    it would have; otherwise counted once the input has run, and the CPU
    then runs the node on those columns, so nothing runs twice."""
    var kind = self._nodes[index].kind
    if kind in [SORT, CONCAT] and self._handoff == HANDOFF_FORCED:
        var merge_offer = _direct_concat_context(self, index)
        if merge_offer:
            var region = merge_offer.take()
            if _context_supports(region):
                ref left_scan = region._nodes[0]
                ref right_scan = region._nodes[1]
                var rows = (
                    region._frames[left_scan.source_slot()].height()
                    + region._frames[right_scan.source_slot()].height()
                )
                return _execute_handoff(
                    self,
                    index,
                    region^,
                    rows,
                    "concat promotion" if kind
                    == CONCAT else "stable sorted two-input merge",
                    streaming,
                    batch_size,
                )
    # A trailing drop can complete an ordered unique or bounded update.
    if (
        index == len(self._nodes) - 1
        and kind in [SELECT, UNIQUE, DROP]
        and _whole_selection(self)
    ):
        var region = self.copy()
        region._handoff = HANDOFF_OFF
        var source = self._execute(0, False, streaming, batch_size)
        var algorithm = String(
            "handoff bounded update"
        ) if index == 8 else String("handoff ordered unique")
        if kind == SELECT:
            algorithm = (
                "handoff window selection" if index
                == 5 else "handoff row cardinality"
            )
        return _execute_handoff(
            self,
            index,
            region^,
            source.height(),
            algorithm,
            streaming,
            batch_size,
        )
    if not _handoff_kind(kind):
        return None
    if (
        kind in [SELECT, AGG]
        and not streaming
        and self._handoff == HANDOFF_FORCED
    ):
        var joined = _resident_join_aggregate(self, index)
        if joined:
            var region = joined.take()
            var rows = region._frames[0].height()
            return _execute_handoff(
                self,
                index,
                region^,
                rows,
                "handoff join aggregation" if kind
                == AGG else "handoff join filter reduction",
                streaming,
                batch_size,
            )
    var observation = plan_observe(self, index)
    # Pipeline placement may already have kept this region on the CPU.
    # A later handoff decline must retain that measured decision.
    var cpu_costs = Dict[String, LinearCost]()
    if self._handoff == HANDOFF_AUTO:
        cpu_costs = load_costs("cpu")
        if len(cpu_costs) == 0:
            if observation and not observation.value()[].reason:
                observation.value()[].cpu("missing_cpu_calibration")
            return None
    var found = plan_handoff_input(self, index)
    var input = found[0]
    if input < 0:
        return None
    var schema = self._execute(input, True, streaming, batch_size)
    var build_schema = Optional[DataFrame]()
    if kind in [JOIN, ASOF, RANGE_JOIN, GATHER]:
        if self._nodes[index].right < 0:
            return None
        build_schema = self._execute(
            self._nodes[index].right, True, streaming, batch_size
        )
    if (
        streaming
        and self._handoff == HANDOFF_FORCED
        and self._integral_combine
        and kind == SELECT
        and self._nodes[input].kind == JOIN
        and _integral_reductions(self, index, schema)
    ):
        # Sink the join vectors into private aggregate states while each
        # worker still holds the match indexes. Only state rows cross over.
        var partial = self.copy()
        partial._handoff = HANDOFF_OFF
        partial._integral_node = index
        var result = partial._execute(index, False, True, batch_size)
        if observation and observation.value()[].completed_launches.load() > 0:
            plan_record(
                self,
                index,
                "pipeline",
                0,
                0,
                executions=0,
                algorithm="handoff integral partials",
            )
        return result^
    var filters = found[1].copy()
    var offered = plan_supported_handoff(
        self,
        index,
        filters,
        schema,
        build_schema,
        allow_split_sort=self._handoff == HANDOFF_FORCED,
    )
    if found[1] and not filters:
        # The sort accepted only the standalone offer. Its child produces the
        # filtered rows once; no predicates remain in the submitted region.
        input = self._nodes[index].left
    if (
        streaming
        and self._handoff == HANDOFF_FORCED
        and kind in [SELECT, AGG]
        and (not offered or not _is_scan(self._nodes[input].kind))
    ):
        # Keep an already-supported scan/filter on the device. A CPU
        # producer (a join, or a filter the device cannot run) can instead
        # pass its final vectors to a runtime's optional batch consumer.
        var selected = _handoff_selections(self, index, batch_size)
        if selected:
            return selected^
    if not offered:
        if observation and not observation.value()[].reason:
            observation.value()[].cpu("unsupported_operator_or_dtype")
        return None
    var algorithm = String("handoff")
    var decided = False
    if self._handoff == HANDOFF_AUTO:
        var estimated = plan_estimated_rows(self, input)
        if estimated >= 0:
            var verdict = _placement(offered.value(), estimated, cpu_costs)
            if not verdict[0]:
                if observation and not observation.value()[].reason:
                    observation.value()[].cpu(
                        "missing_calibration" if "no measured cost"
                        in verdict[1] else "cost_model_prefers_cpu"
                    )
                plan_record(
                    self,
                    index,
                    "placement",
                    0,
                    0,
                    executions=0,
                    algorithm="placed cpu" + verdict[1],
                )
                return None
            algorithm += verdict[1]
            decided = True
    var columns = self._execute(input, False, streaming, batch_size)
    var build = Optional[DataFrame]()
    if kind in [JOIN, ASOF, RANGE_JOIN, GATHER]:
        build = self._execute(
            self._nodes[index].right, False, streaming, batch_size
        )
    var rows = columns.height()
    var region = plan_handoff_plan(self, index, filters, columns, build)
    # The zero-row schema can preserve only the first input chunk. A provider
    # may require all chunks to share a physical encoding. Recheck before
    # submission and keep the materialized input if its layout is unsuitable.
    var cpu_algorithm = String()
    if not _context_supports(region):
        if observation:
            observation.value()[].cpu("unsupported_operator_or_dtype")
        cpu_algorithm = "placed cpu (unsupported input layout)"
    elif self._handoff == HANDOFF_AUTO and not decided:
        var verdict = _placement(region, rows, cpu_costs)
        if not verdict[0]:
            if observation and not observation.value()[].reason:
                observation.value()[].cpu(
                    "missing_calibration" if "no measured cost"
                    in verdict[1] else "cost_model_prefers_cpu"
                )
            cpu_algorithm = "placed cpu" + verdict[1]
        else:
            algorithm += verdict[1]
    if cpu_algorithm:
        var began = Int(perf_counter_ns())
        var placed = region._execute(
            len(region._nodes) - 1, False, streaming, batch_size
        )
        plan_record(
            self,
            index,
            "eager",
            rows,
            placed.height(),
            algorithm=cpu_algorithm,
            wall_ns=Int(perf_counter_ns()) - began,
        )
        return placed^
    return _execute_handoff(
        self, index, region^, rows, algorithm, streaming, batch_size
    )


def _resident_join_aggregate(
    self: QueryContext, index: Int
) raises -> Optional[QueryContext]:
    """Offer a resident join and its terminal aggregate without gathering rows."""
    var join = self._nodes[index].left
    var filters = List[Int]()
    if self._nodes[index].kind == SELECT:
        var input = plan_handoff_input(self, index)
        join = input[0]
        filters = input[1].copy()
        if not filters:
            return None
    if join < 0 or self._nodes[join].kind != JOIN:
        return None
    ref node = self._nodes[join]
    if self._prefetched:
        ref ready = self._prefetched.value()[]
        if join in ready or node.left in ready or node.right in ready:
            return None
        for filter_node in filters:
            if filter_node in ready:
                return None
    var inputs = List[DataFrame](capacity=2)
    for at in [node.left, node.right]:
        if at < 0:
            return None
        ref scan = self._nodes[at]
        if (
            scan.kind != SCAN_FRAME
            or scan.source_failure
            or plan_computed_slot(self, scan.source_slot())
        ):
            return None
        ref frame = self._frames[scan.source_slot()]
        inputs.append(
            frame.select(
                scan.scan_projection()
            ) if scan.scan_projection() else frame.copy()
        )
    var offered = plan_handoff_plan(
        self, join, List[Int](), inputs[0], Optional(inputs[1].copy())
    )
    for f in reversed(range(len(filters))):
        offered = offered.push(self._nodes[filters[f]].copy())
    offered = offered.push(self._nodes[index].copy())
    if not _context_supports(offered):
        return None
    # Read the original scan nodes once so their execution is reported.
    _ = self._execute(node.left, False)
    _ = self._execute(node.right, False)
    return offered^


def _execute_handoff(
    self: QueryContext,
    index: Int,
    var region: QueryContext,
    rows: Int,
    algorithm: String,
    streaming: Bool,
    batch_size: Int,
) raises -> DataFrame:
    var observation = plan_observe(self, index)
    var began = Int(perf_counter_ns())
    region._device_observation = observation
    if observation:
        observation.value()[].begin()
    var result: DataFrame
    try:
        result = _context_handoff(region)
    except error:
        if self._handoff == HANDOFF_AUTO and is_device_memory_budget_error(
            error
        ):
            if observation:
                observation.value()[].cpu(DEVICE_MEMORY_BUDGET_REASON)
            result = region._execute(
                len(region._nodes) - 1, False, streaming, batch_size
            )
            plan_record(
                self,
                index,
                "eager",
                rows,
                result.height(),
                algorithm="placed cpu (device memory budget)",
                wall_ns=Int(perf_counter_ns()) - began,
            )
            return result^
        if observation:
            observation.value()[].failed(String(error))
        plan_record(
            self,
            index,
            "accel",
            rows,
            0,
            algorithm=algorithm,
            wall_ns=Int(perf_counter_ns()) - began,
        )
        raise error^
    if observation:
        observation.value()[].complete()
    plan_record(
        self,
        index,
        "accel",
        rows,
        result.height(),
        algorithm=algorithm,
        wall_ns=Int(perf_counter_ns()) - began,
    )
    return result^


def _integral_reductions(
    self: QueryContext, index: Int, schema: DataFrame
) raises -> Bool:
    for expression in self._nodes[index].exprs:
        ref nodes = expression._nodes
        if (
            len(nodes) != 2
            or nodes[0].op != COL
            or nodes[1].left != 0
            or (nodes[1].op != COUNT and nodes[1].op != SUM)
        ):
            return False
        if nodes[0].text not in schema.columns() or schema.column(
            nodes[0].text
        ).dtype() not in [DataType.INT32, DataType.INT64]:
            return False
    return len(self._nodes[index].exprs) > 0


def _handoff_selections(
    self: QueryContext, index: Int, batch_size: Int
) raises -> Optional[DataFrame]:
    var input = self._nodes[index].left
    if input < 0:
        return None
    var schema = self._execute(input, True, True, batch_size)
    var region = plan_handoff_plan(self, index, List[Int](), schema)
    if not self._selection_supports(region):
        return None
    var observation = (
        self._device_observation if self._retained_reduction else plan_observe(
            self, index
        )
    )
    region._device_observation = observation
    var batches = plan_selection_batches(self, input, batch_size)
    var began = Int(perf_counter_ns())
    var result: DataFrame
    var algorithm = String("handoff selections")
    var selected = Optional[DataFrame]()
    if observation:
        observation.value()[].begin()
    try:
        if not batches[].fallback:
            selected = self._selection_execute(region, batches[])
        if selected:
            result = selected.take()
        else:
            # A declined layout still uses the producer already run above.
            var ordinary = plan_handoff_plan(
                self, index, List[Int](), batches[].materialize()
            )
            ordinary._device_observation = observation
            if not self._retained_reduction and _context_supports(ordinary):
                result = _context_handoff(ordinary)
                algorithm = "handoff"
            else:
                if observation and not observation.value()[].reason:
                    observation.value()[].cpu("selection_layout_unsupported")
                result = ordinary._execute(
                    len(ordinary._nodes) - 1, False, True, batch_size
                )
                algorithm = "selection layout on cpu"
    except error:
        if observation:
            observation.value()[].failed(String(error))
        plan_record(
            self,
            index,
            "accel",
            batches[].rows,
            0,
            algorithm=algorithm,
            wall_ns=Int(perf_counter_ns()) - began,
        )
        raise error^
    if observation:
        observation.value()[].complete()
    plan_record(
        self,
        index,
        "eager" if algorithm == "selection layout on cpu" else "accel",
        batches[].rows,
        result.height(),
        algorithm=algorithm,
        wall_ns=Int(perf_counter_ns()) - began,
    )
    return result^


def plan_placement_lines(self: QueryContext) raises -> String:
    """One `PLACE` line per node the provider supports: both measured
    cost models and the row count from which the accelerator is
    estimated faster, since rows are known only when the node runs."""
    var cpu_costs = load_costs("cpu")
    var out = String()
    for index in range(len(self._nodes)):
        var kind = self._nodes[index].kind
        if not _handoff_kind(kind):
            continue
        var found = plan_handoff_input(self, index)
        if found[0] < 0:
            continue
        var schema = self._execute(found[0], True)
        var build = Optional[DataFrame]()
        if kind in [JOIN, ASOF, RANGE_JOIN, GATHER]:
            build = self._execute(self._nodes[index].right, True)
        var region = plan_handoff_plan(self, index, found[1], schema, build)
        if not _context_supports(region):
            continue
        var at_zero = _context_estimate(region, 0)
        var at_million = _context_estimate(region, 1_000_000)
        var cpu = cpu_costs.get(at_zero[0])
        out += "PLACE " + plan_label(self, index) + ": " + at_zero[0] + ": "
        if at_zero[1] < 0 or not cpu:
            out += "no measured cost; cpu\n"
            continue
        var accel = LinearCost(at_zero[1], (at_million[1] - at_zero[1]) / 1e6)
        var from_rows = crossover_rows(cpu.value(), accel)
        out += (
            "cpu "
            + String(round(cpu.value().fixed_ns / 1e3, 1))
            + " us + "
            + String(round(cpu.value().row_ns, 3))
            + " ns/row, accel "
            + String(round(accel.fixed_ns / 1e3, 1))
            + " us + "
            + String(round(accel.row_ns, 3))
            + " ns/row; "
            + (
                "accel from " + String(from_rows) + " rows" if from_rows
                >= 0 else "cpu at every size"
            )
            + "\n"
        )
    return out^


def plan_handoff_nodes(self: QueryContext) raises -> List[String]:
    """The nodes of the optimized plan the provider would run, as
    `explain` labels them: each projection or aggregation it accepts
    from its input's schema."""
    if _whole_selection(self):
        return [plan_label(self, len(self._nodes) - 1)]
    var plan = plan_optimized(self)
    var labels = List[String]()
    for index in range(len(plan._nodes)):
        var kind = plan._nodes[index].kind
        if not _handoff_kind(kind):
            continue
        var found = plan_handoff_input(plan, index)
        if found[0] < 0:
            continue
        var schema = plan._execute(found[0], True)
        var build = Optional[DataFrame]()
        if kind in [JOIN, ASOF, RANGE_JOIN, GATHER]:
            build = plan._execute(plan._nodes[index].right, True)
        var filters = found[1].copy()
        var accepted = Bool(
            plan_supported_handoff(
                plan, index, filters, schema, build, allow_split_sort=True
            )
        )
        if not accepted and kind in [SELECT, AGG]:
            var input = plan._nodes[index].left
            var selected = plan_handoff_plan(
                plan, index, List[Int](), plan._execute(input, True)
            )
            accepted = plan._selection_supports(selected)
        if accepted:
            labels.append(plan_label(plan, index))
    return labels^
