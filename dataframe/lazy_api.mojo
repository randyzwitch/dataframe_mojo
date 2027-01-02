"""Public lazy query construction and backend dispatch."""
from dataframe._native import SHARED_ENGINE, linked
from std.math import isfinite
from dataframe.aggregation.expressions import count_rows_by
from dataframe.io.file_sources import has_pattern, resolve_paths
from dataframe.io.dataset_options import DatasetOptions, DatasetSpec
from dataframe.io.sinks import FileSink
from dataframe.time.upsample import check_upsample
from dataframe.promotion import common_type
from dataframe.planning.node_builders import (
    _aggregate_node,
    _concat_node,
    _drop_node,
    _dynamic_window_node,
    _explode_node,
    _fill_null_strategy_node,
    _upsample_node,
    _map_frame_node,
    _filter_node,
    _frame_scan_node,
    _gather_every_node,
    _gather_node,
    _grouping_sets_node,
    _hconcat_node,
    _insert_column_node,
    _ipc_scan_node,
    _join_node,
    _ndjson_scan_node,
    _parquet_scan_node,
    _pivot_node,
    _reverse_node,
    _rolling_window_node,
    _row_index_node,
    _select_node,
    _shift_node,
    _slice_node,
    _sort_node,
    _tail_node,
    _unique_node,
    _unnest_node,
    _unpivot_node,
    _with_columns_node,
)
from dataframe._accel_provider import (
    describe as _describe_accel,
    execute as _execute_accel,
    execute_profiled as _profile_accel,
    handoff_estimate as _handoff_estimate,
    handoff_execute as _handoff_execute,
    handoff_supports as _handoff_supports,
    installed as _accel_installed,
    devices as _accel_devices,
    transfer_model as _accel_transfer_model,
    pipeline_supports as _accel_pipeline_supports,
    pipeline_estimate as _accel_pipeline_estimate,
    pipeline_costs as _accel_pipeline_costs,
    run_pipeline as _accel_run_pipeline,
)
from dataframe.planning.device_placement import (
    CPU as _PLACE_CPU,
    Placement,
    PlacementPipeline,
    PlacementProblem,
    plan_pipeline_cuts,
    plan_pipeline_estimates,
    plan_substitute,
    plan_substitute_node,
    plan_unit_region,
    solve_placement,
)
from dataframe.storage.column import (
    Column,
)
from dataframe.dtype import (
    DataType,
)
from dataframe.execution_backend import (
    _BackendDecision,
    _select_backend,
)
from dataframe.execution_report import (
    ExecutionReport,
    execution_trace_path,
    trace_execution,
)
from std.time import perf_counter_ns
from dataframe.execution_observation import DeviceObservation
from dataframe.execution_settings import (
    DEVICE_MEMORY_BUDGET_REASON,
    ExecutionSettings,
)
from dataframe.expr import (
    COL,
    Expr,
    all_predicates,
    variadic_exprs,
    variadic_strings,
    group_sequence_rows,
    coalesce,
    col,
    exclude,
    has_grouping,
    is_grouping,
    lit,
    null,
    when,
)
from dataframe.frame_udf import FrameFunction, frame_address, schema_type
from dataframe.row_expressions import int_range, len as row_len
from dataframe.schema import Schema
from dataframe.frame import (
    DataFrame,
    _check_same_schema,
    _describe_percentiles,
    _keys_not_null,
    _pivot_on_label,
)
from dataframe.aggregation.group_by import (
    _reduce_column,
)
from dataframe.io.csv import (
    CsvSchema,
)
from dataframe.io.csv_types import (
    _CsvScanOptions,
)
from dataframe.io.json import (
    _options as _json_options,
)
from dataframe.join_order import (
    JoinEdge,
)
from dataframe.join_type import (
    JOIN_CROSS,
    JOIN_ANTI,
    JOIN_SEMI,
    join_code,
    join_validate_code,
)
from dataframe.optimizer.aggregate_functions import (
    plan_compute_elementwise_calls,
    plan_silence_functions,
)
from dataframe.optimizer.expressions import (
    _fold_casts,
)
from dataframe.optimizer.partial_aggregates import (
    plan_push_partial_aggregates,
)
from dataframe.optimizer.enum_order import plan_order_enums
from dataframe.optimizer.explain_selectors import plan_expand_selectors
from dataframe.optimizer.join_where import plan_lower_join_where
from dataframe.optimizer.passes import (
    plan_align_join_keys,
    plan_align_union_inputs,
    plan_eliminate_common_subexpressions,
    plan_filter_shared_subplans,
    plan_fold_casts,
    plan_fuse_top_k,
    plan_join_input_columns,
    plan_lower_right_joins,
    plan_narrow_join_inputs,
    plan_optimized,
    plan_prune_outputs,
    plan_push_predicates,
    plan_push_projections,
    plan_prepare_dataset_projections,
    plan_push_slices,
    plan_slice_over_ipc,
    plan_lower_whole_input_filters,
    plan_unique_as_aggregate,
)
from dataframe.parallel import (
    Crew,
)
from dataframe.placement import (
    LinearCost,
    _calibration,
    calibration_path,
    load_costs,
)
from dataframe.planning.cost.sampling import _frame_bytes
from dataframe.devices import (
    CPUExecutorChoice,
    DeviceInfo,
    MEMORY_UNIFIED,
    PipelineFeatures,
    TransferModel,
)
from dataframe.planning.context import (
    _ResidentLayout,
    FrameSlots,
    PlanNodes,
    QueryContext,
    RetainedReduction,
    _ReadyIndex,
)
from dataframe.selector_expansion import selected_names
from dataframe.planning.explain import (
    plan_describe,
    plan_describe_tree,
    plan_label,
)
from dataframe.planning.graph import (
    plan_aggregated,
    plan_canonical_slot,
    GraphJoin,
    plan_collect_graph,
    plan_columns_of,
    plan_compact_scan_slots,
    plan_cover,
    plan_ends_in_breaker,
    plan_estimated_rows,
    plan_filtered_table,
    plan_filters_rows,
    plan_forget_schema,
    plan_forget_schemas_above,
    plan_graph_step,
    plan_grouped_on,
    plan_has_join,
    plan_has_kind,
    plan_height_bound,
    plan_input_name,
    plan_keeps_column,
    plan_key_source,
    plan_largest_scan,
    plan_live_parents,
    plan_merge_inputs,
    plan_node_hash,
    plan_order_free_above,
    plan_parents,
    plan_projection_visits,
    plan_provider_scan,
    plan_remember_schemas,
    plan_reorder,
    plan_resident_probe,
    plan_repeats_a_scan,
    plan_same_node,
    plan_share_copy_schemas,
    plan_spine_frame,
    plan_spine_rows,
    plan_subplan_classes,
    plan_topological,
)
from dataframe.planning.model import (
    AGG,
    ASOF,
    CONCAT,
    DROP,
    EXPLODE,
    FILL_NULL_STRATEGY,
    FILTER,
    GATHER,
    GATHER_EVERY,
    GROUPING_SETS,
    GROUP_BY_DYNAMIC,
    HANDOFF_AUTO,
    HANDOFF_FORCED,
    HCONCAT,
    INSERT_COLUMN,
    JOIN,
    PIVOT,
    PlanNode,
    REVERSE,
    ROLLING,
    ROW_INDEX,
    SCAN_FRAME,
    SCAN_IPC,
    SCAN_NDJSON,
    SCAN_PARQUET,
    SELECT,
    SHIFT,
    SLICE,
    SORT,
    TAIL,
    UNIQUE,
    UNNEST,
    UNPIVOT,
    WITH_COLUMNS,
)
from dataframe.planning.physical import (
    plan_cost_order_joins,
    plan_joins_below,
    plan_order_joins,
)
from dataframe.planning.statistics import (
    DistinctCount,
    PlanStatistics,
    plan_cardinality,
    plan_distinct,
)
from dataframe.planning.properties import (
    _bare_column,
    _is_scan,
    _same_names,
)
from dataframe.planning.expression_inputs import (
    _references,
)
from dataframe.planning.scans import (
    _csv_scan_node,
)
from dataframe.query_execution.executor import (
    plan_both_inputs,
    plan_concat,
    plan_execute,
    plan_execute_node,
)
from dataframe.query_execution.materialize import (
    plan_share_subplans,
)
from dataframe.query_execution.operators import (
    plan_join_frames,
)
from dataframe.query_execution.pipeline import (
    plan_run_shared,
    plan_stream_execute,
)
from dataframe.query_execution.handoff_plan import (
    plan_handoff_input,
    plan_handoff_plan,
)
from dataframe.query_execution.placement import (
    plan_handoff_nodes,
    plan_handoff_region,
    plan_placement_lines,
)
from dataframe.query_execution.reporting import (
    plan_record,
    plan_observe,
)
from dataframe.series import (
    Series,
)
from dataframe.time.windows import (
    negate_period,
)
from dataframe.value import (
    AnyValue,
)
from std.collections import (
    Dict,
    Optional,
)
from std.sys import (
    stderr,
)
from std.memory import (
    ArcPointer,
    Pointer,
)
from std.os import (
    getenv,
)


@fieldwise_init
struct _BoundResidentLayout(Copyable, Movable):
    # Retaining the owners prevents address recycling and forces graph and
    # frame-slot edits to detach before they can affect an existing binding.
    var nodes: PlanNodes
    var frames: FrameSlots
    var layout: ArcPointer[_ResidentLayout]

    def matches(self, context: QueryContext) -> Bool:
        return (
            self.nodes._shared.ptr() == context._nodes._shared.ptr()
            and self.frames._shared.ptr() == context._frames._shared.ptr()
        )


struct LazyFrame(Copyable, Deinitable, Movable):
    """A deferred query; build it with DataFrame.lazy() or scan_csv()."""

    var _plan: QueryContext
    var _layout: Optional[ArcPointer[_BoundResidentLayout]]

    def __init__(out self, frame: DataFrame):
        self._layout = None
        self._plan = _new_context(
            [_frame_scan_node(slot=0)],
            [frame.copy()],
            [Optional[CsvSchema]()],
        )

    def __init__(
        out self,
        var nodes: List[PlanNode],
        var frames: List[DataFrame],
        var schemas: List[Optional[CsvSchema]],
    ):
        self._layout = None
        self._plan = _new_context(nodes^, frames^, schemas^)

    def __init__(out self, *, var _context: QueryContext):
        # Internal rewrapping already has its execution callbacks and state.
        self._layout = None
        self._plan = _context^

    def _resident_layout(
        self, physical: Bool
    ) -> Optional[ArcPointer[_ResidentLayout]]:
        if self._layout:
            if physical and self._layout.value()[].matches(self._plan):
                return self._layout.value()[].layout.copy()
            return None
        if physical:
            return None
        var layout = self._plan._nodes._shared[].resident_layout(
            self._plan._frames
        )
        if layout and layout.value()[].stable(self._plan._frames[0]):
            return layout^
        return None

    def _with_accelerator_settings(
        self, optimize: Bool, streaming: Bool, batch_size: Int
    ) raises -> Self:
        var configured = self.copy()
        configured._plan._accelerator_settings = ExecutionSettings(
            optimize, streaming, batch_size
        )
        return configured^

    def _with_handoff(self, mode: Int = HANDOFF_FORCED) -> Self:
        """This plan, run by the CPU executor with each node offered to the
        registered accelerator provider (`_handoff_region`). A provider whose
        device shares memory with the CPU runs its `execute` this way, with
        HANDOFF_FORCED; `engine="auto"` uses HANDOFF_AUTO."""
        var plan = self.copy()
        plan._plan._handoff = mode
        return plan^

    def _handoff_input(self, index: Int) -> Tuple[Int, List[Int]]:
        return plan_handoff_input(self._plan, index=index)

    def _handoff_plan(
        self, index: Int, filters: List[Int], columns: DataFrame
    ) -> Self:
        return _from_context(
            plan_handoff_plan(
                self._plan, index=index, filters=filters, columns=columns
            )
        )

    def _handoff_region(
        self, index: Int, streaming: Bool, batch_size: Int
    ) raises -> Optional[DataFrame]:
        return plan_handoff_region(
            self._plan, index=index, streaming=streaming, batch_size=batch_size
        )

    def _placement_lines(self) raises -> String:
        return plan_placement_lines(self._plan)

    def _handoff_nodes(self) raises -> List[String]:
        return plan_handoff_nodes(self._plan)

    def _record(
        self,
        node: Int,
        executor: String,
        input_rows: Int,
        output_rows: Int,
        *,
        executions: Int = 1,
        build_rows: Int = 0,
        builds: Int = 0,
        algorithm: String = "",
        build_side: String = "",
        busy_ns: Int = 0,
        wall_ns: Int = 0,
    ):
        plan_record(
            self._plan,
            node=node,
            executor=executor,
            input_rows=input_rows,
            output_rows=output_rows,
            executions=executions,
            build_rows=build_rows,
            builds=builds,
            algorithm=algorithm,
            build_side=build_side,
            busy_ns=busy_ns,
            wall_ns=wall_ns,
        )

    def _push(self, var node: PlanNode) -> Self:
        var result = self.copy()
        node.left = len(result._plan._nodes) - 1
        result._plan._nodes.append(node^, logical=True)
        result._layout = None
        return result^

    def filter(self, predicate: Expr) -> Self:
        return self._push(_filter_node(exprs=[predicate.copy()]))

    def filter(self, *predicates: Expr) raises -> Self:
        """The rows every predicate keeps (they are combined with `&`)."""
        return self.filter(all_predicates(variadic_exprs(predicates)))

    def select(self, expr: Expr) -> Self:
        return self.select_exprs([expr.copy()])

    def select(self, *exprs: Expr) -> Self:
        """`select_exprs` with the expressions as separate arguments."""
        return self.select_exprs(variadic_exprs(exprs))

    def select(self, *names: String) -> Self:
        """`select` with the column names as separate arguments."""
        return self.select(variadic_strings(names))

    def select(self, names: List[String]) -> Self:
        var exprs = List[Expr]()
        for name in names:
            exprs.append(col(name))
        return self.select_exprs(exprs)

    def select_exprs(self, exprs: List[Expr]) -> Self:
        return self._push(_select_node(exprs=exprs))

    def with_columns(self, expr: Expr) -> Self:
        return self.with_columns([expr.copy()])

    def with_columns(self, *exprs: Expr) -> Self:
        """`with_columns` with the expressions as separate arguments."""
        return self.with_columns(variadic_exprs(exprs))

    def with_columns(self, exprs: List[Expr]) -> Self:
        return self._push(_with_columns_node(exprs=exprs))

    def group_by(
        self,
        keys: List[String],
        *,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) -> LazyGroupBy:
        """Group by one or more columns, as DataFrame.group_by: the group
        output order is unspecified (it may differ between runs and thread
        counts) unless maintain_order=True, which guarantees
        first-occurrence order. drop_null_keys=True filters out rows with
        a null key first."""
        if drop_null_keys and len(keys) > 0:
            var exprs = List[Expr](capacity=len(keys))
            for key in keys:
                exprs.append(col(key))
            return LazyGroupBy(
                self.filter(_keys_not_null(exprs)),
                keys.copy(),
                maintain_order,
                List[Expr](),
            )
        return LazyGroupBy(
            self.copy(), keys.copy(), maintain_order, List[Expr]()
        )

    def group_by(
        self,
        key: String,
        *,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) -> LazyGroupBy:
        return self.group_by(
            [key], maintain_order=maintain_order, drop_null_keys=drop_null_keys
        )

    def group_by(
        self,
        *keys: String,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) -> LazyGroupBy:
        """`group_by` with the key columns as separate arguments."""
        return self.group_by(
            variadic_strings(keys),
            maintain_order=maintain_order,
            drop_null_keys=drop_null_keys,
        )

    def group_by(
        self,
        *keys: Expr,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) -> LazyGroupBy:
        """`group_by` with computed keys as separate arguments."""
        return self.group_by(
            variadic_exprs(keys),
            maintain_order=maintain_order,
            drop_null_keys=drop_null_keys,
        )

    def group_by(
        self,
        keys: List[Expr],
        *,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) -> LazyGroupBy:
        """Group by computed keys, as DataFrame.group_by(List[Expr]): each
        key is evaluated once and named by its output name, and the
        aggregations still read the input's columns. Keys that are columns
        under their own names group as names do. drop_null_keys=True
        filters out rows where a key is null first."""
        var names = List[String](capacity=len(keys))
        var computed = False
        for key in keys:
            names.append(key._name)
            computed = computed or not _bare_column(key)
        var input = self.copy()
        if drop_null_keys and len(keys) > 0:
            input = self.filter(_keys_not_null(keys))
        return LazyGroupBy(
            input^,
            names^,
            maintain_order,
            keys.copy() if computed else List[Expr](),
        )

    def group_by_rollup(self, keys: List[String]) -> LazyGroupingSets:
        """Expand to the rollup sets (k1, k2, ...), (k1, ..., k(n-1)),
        ..., (k1), and () in one plan. Finish with `agg`; see
        LazyGroupingSets for the output."""
        var sets = List[List[String]]()
        for n in range(len(keys), -1, -1):
            sets.append(List[String](keys[:n]))
        return LazyGroupingSets(self.copy(), sets^)

    def group_by_cube(self, keys: List[String]) -> LazyGroupingSets:
        """Every subset of the keys as a grouping set, for 2^n sets. A
        repeated key in `keys` yields repeated sets. Finish with `agg`."""
        var sets = List[List[String]]()
        var n = len(keys)
        for mask in range((1 << n) - 1, -1, -1):
            var members = List[String]()
            for j in range(n):
                if (mask >> (n - 1 - j)) & 1 == 1:
                    members.append(keys[j])
            sets.append(members^)
        return LazyGroupingSets(self.copy(), sets^)

    def group_by_grouping_sets(
        self, sets: List[List[String]]
    ) -> LazyGroupingSets:
        """One grouping per listed set; an empty set produces the grand
        total. A set listed twice yields its rows twice. Finish with `agg`."""
        return LazyGroupingSets(self.copy(), sets.copy())

    def sort(
        self,
        by: String,
        *more_by: String,
        descending: Bool = False,
        nulls_last: Bool = False,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by several keys given as separate arguments, one direction."""
        var keys: List[String] = [by]
        keys.extend(variadic_strings(more_by))
        return self.sort(
            keys, descending, nulls_last, maintain_order=maintain_order
        )

    def sort(
        self,
        by: String,
        *more_by: String,
        descending: List[Bool],
        nulls_last: Bool = False,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by several keys given as separate arguments, with a
        direction per key."""
        var keys: List[String] = [by]
        keys.extend(variadic_strings(more_by))
        return self.sort(
            keys,
            descending=descending,
            nulls_last=List[Bool](length=len(keys), fill=nulls_last),
            maintain_order=maintain_order,
        )

    def sort(
        self,
        by: Expr,
        *more_by: Expr,
        descending: Bool = False,
        nulls_last: Bool = False,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by several keys given as separate arguments, one direction."""
        var keys: List[Expr] = [by.copy()]
        keys.extend(variadic_exprs(more_by))
        return self.sort(
            keys, descending, nulls_last, maintain_order=maintain_order
        )

    def sort(
        self,
        by: Expr,
        *more_by: Expr,
        descending: List[Bool],
        nulls_last: Bool = False,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by several keys given as separate arguments, with a
        direction per key."""
        var keys: List[Expr] = [by.copy()]
        keys.extend(variadic_exprs(more_by))
        return self.sort(
            keys,
            descending=descending,
            nulls_last=List[Bool](length=len(keys), fill=nulls_last),
            maintain_order=maintain_order,
        )

    def sort(
        self,
        by: List[String],
        descending: Bool = False,
        nulls_last: Bool = False,
        *,
        maintain_order: Bool = False,
    ) -> Self:
        """Sort by `by`. Rows with equal keys have unspecified order unless
        `maintain_order` preserves their input order."""
        var n = len(by)
        return self._push(
            _sort_node(
                keys=by,
                maintain_order=maintain_order,
                descending=List[Bool](length=n, fill=descending),
                nulls_last=List[Bool](length=n, fill=nulls_last),
            )
        )

    def sort(
        self,
        by: List[String],
        *,
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort with a direction and null placement per key, as the eager
        DataFrame.sort takes them; equal keys in no particular order unless
        `maintain_order`."""
        if len(descending) != len(by) or len(nulls_last) != len(by):
            raise Error("sort needs one descending and nulls_last flag per key")
        return self._push(
            _sort_node(
                keys=by,
                maintain_order=maintain_order,
                descending=descending,
                nulls_last=nulls_last,
            )
        )

    def sort(
        self,
        by: String,
        descending: Bool = False,
        nulls_last: Bool = False,
        *,
        maintain_order: Bool = False,
    ) -> Self:
        """Sort by one column; see the List overload."""
        return self.sort(
            [by], descending, nulls_last, maintain_order=maintain_order
        )

    def sort(
        self,
        by: Expr,
        descending: Bool = False,
        nulls_last: Bool = False,
        *,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by an expression, evaluated once before sorting."""
        return self.sort(
            [by.copy()], descending, nulls_last, maintain_order=maintain_order
        )

    def sort(
        self,
        by: List[Expr],
        descending: Bool = False,
        nulls_last: Bool = False,
        *,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by expression keys with common direction and null placement."""
        var keys = self._input_schema()._sort_key_exprs(by)
        return self._sort_by_keys(
            keys,
            List[Bool](length=len(keys), fill=descending),
            List[Bool](length=len(keys), fill=nulls_last),
            maintain_order,
        )

    def sort(
        self,
        by: List[Expr],
        *,
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by expression keys with a direction and null placement each."""
        return self._sort_by_keys(
            self._input_schema()._sort_key_exprs(by),
            descending,
            nulls_last,
            maintain_order,
        )

    def _sort_by_keys(
        self,
        keys: List[Expr],
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool,
    ) raises -> Self:
        if len(descending) != len(keys) or len(nulls_last) != len(keys):
            raise Error("sort needs one descending and nulls_last flag per key")
        if len(keys) == 0:
            return self.copy()
        var names = List[String](capacity=len(keys))
        for key in keys:
            names.append(key._name)
        return (
            self.with_columns(keys)
            .sort(
                names,
                descending=descending,
                nulls_last=nulls_last,
                maintain_order=maintain_order,
            )
            ._push(_drop_node(columns=names))
        )

    def gather_every(self, n: Int, offset: Int = 0) raises -> Self:
        """Take every nth row from a nonnegative offset; n must be positive."""
        if n <= 0 or offset < 0:
            raise Error("gather_every needs positive n and nonnegative offset")
        return self._push(_gather_every_node(row_offset=offset, stride=n))

    def insert_column(self, index: Int, column: Series) raises -> Self:
        """Insert a column by position; validate its height when collecting."""
        var schema = self._input_schema()
        var position = index + schema.width() if index < 0 else index
        if position < 0 or position > schema.width():
            raise Error("Column insertion index out of bounds")
        if column.name() in schema.columns():
            raise Error("Duplicate column name: " + column.name())
        return self._binary(
            DataFrame([column.copy()]).lazy(),
            _insert_column_node(position=position),
        )

    def slice(self, offset: Int, length: Int = -1) -> Self:
        return self._push(_slice_node(row_offset=offset, row_count=length))

    def head(self, n: Int = 5) -> Self:
        return self.slice(0, n)

    def limit(self, n: Int = 5) -> Self:
        return self.head(n)

    def pivot(
        self,
        on: String,
        on_columns: List[String],
        *,
        index: List[String],
        values: String,
        aggregate_function: String = "",
        maintain_order: Bool = False,
    ) raises -> Self:
        """Long to wide, as DataFrame.pivot, with the new columns named up
        front so the plan's schema
        is known before it runs: one column per entry of `on_columns`, in
        that order, holding the cells whose `on` value reads as that name
        ("null" for a null). A name no row has gives a column of nulls;
        rows whose `on` value is not listed still give their index key a
        row. Filters above it on index columns alone move below it.
        Index keys come in first-appearance order whatever
        `maintain_order` says, as DataFrame.pivot's do."""
        return self.pivot(
            [on],
            on_columns,
            index=index,
            values=[values],
            aggregate_function=aggregate_function,
        )

    def pivot(
        self,
        on: String,
        on_columns: Series,
        *,
        index: List[String],
        values: String,
        aggregate_function: String = "",
        maintain_order: Bool = False,
    ) raises -> Self:
        """`pivot` with the new columns given as `on` values, named as
        DataFrame.pivot names them."""
        var names = List[String](capacity=len(on_columns))
        for k in range(len(on_columns)):
            names.append(String(on_columns.get(k)))
        return self.pivot(
            on,
            names,
            index=index,
            values=values,
            aggregate_function=aggregate_function,
        )

    def pivot(
        self,
        on: List[String],
        on_columns: List[String],
        *,
        index: List[String],
        values: List[String],
        aggregate_function: String = "",
        maintain_order: Bool = False,
        separator: String = "_",
    ) raises -> Self:
        """`pivot` of several `on` or `values` columns, named as
        DataFrame.pivot names them: with several `on` columns,
        `on_columns` are their labels (`{"x",1}`); with several `values`,
        each value's block of columns is prefixed with its name and
        `separator` (`v_x`, `v_y`, `w_x`, `w_y`). One plan node groups the
        cells once and reduces every values column in that pass."""
        if len(on) == 0 or len(values) == 0:
            raise Error("pivot needs at least one on and one values column")
        var plan = self.copy()
        var key = on[0]
        if len(on) > 1:
            var schema = self._input_schema()
            key = _unused_name("__pivot_on", schema.columns())
            plan = self.with_columns(
                _pivot_on_label(on, schema.select(on).dtypes()).alias(key)
            )
        var node = _pivot_node(
            index=index,
            on=key,
            values=values,
            output_columns=on_columns,
            aggregate_function=aggregate_function,
            separator=separator,
        )
        var seen = Dict[String, Bool]()
        for name in index:
            seen[name] = True
        for name in node.pivot_names(on_columns):
            if name in seen:
                raise Error("pivot column name collides: " + name)
            seen[name] = True
        return plan._push(node^)

    def _pivot_found(
        self,
        on: String,
        *,
        index: List[String],
        values: List[String],
        aggregate_function: String,
        sort_columns: Bool,
        separator: String,
    ) -> Self:
        """`pivot` with a column for every `on` value the rows hold, in
        first-appearance order (or sorted by value with `sort_columns`), as
        DataFrame.pivot makes them: its schema is known only once the rows
        are read."""
        return self._push(
            _pivot_node(
                index=index,
                on=on,
                values=values,
                output_columns=List[String](),
                aggregate_function=aggregate_function,
                found=True,
                sort_columns=sort_columns,
                separator=separator,
            )
        )

    def unique(
        self,
        subset: List[String] = List[String](),
        *,
        keep: String = "any",
        maintain_order: Bool = False,
        order_by: List[String] = List[String](),
    ) raises -> Self:
        """Drop duplicate rows, as DataFrame.unique. With `order_by`, keep
        'first' and 'last' mean first and last in that order (nulls first,
        ties in input order) instead of input order. maintain_order=True
        still returns the surviving rows in input order."""
        if len(order_by) == 0:
            return self._push(
                _unique_node(
                    subset=subset, keep=keep, maintain_order=maintain_order
                )
            )
        if not maintain_order:
            return self.sort(order_by, maintain_order=True)._push(
                _unique_node(subset=subset, keep=keep)
            )
        # Number the rows, deduplicate in `order_by` order, then put the
        # survivors back in input order.
        var columns = self._input_schema().columns()
        var token = _unused_name("__unique_order", columns)
        var keys = subset.copy() if len(subset) > 0 else columns^
        return (
            self.with_row_index(token)
            .sort(order_by, maintain_order=True)
            ._push(_unique_node(subset=keys, keep=keep))
            .sort([token])
            ._push(_drop_node(columns=[token]))
        )

    def unique(
        self,
        subset: List[String] = List[String](),
        *,
        keep: String = "any",
        maintain_order: Bool = False,
        order_by: String,
    ) raises -> Self:
        return self.unique(
            subset,
            keep=keep,
            maintain_order=maintain_order,
            order_by=[order_by],
        )

    def drop(self, names: List[String], *, strict: Bool = True) raises -> Self:
        """Remove columns, as DataFrame.drop: a name the input lacks
        raises, or with strict=False is ignored. The input's names are
        resolved here, as collect_schema resolves them, without reading
        rows."""
        var schema: DataFrame
        try:
            schema = self._input_schema()
        except e:
            # A plan whose schema only resolves once optimized (a join on
            # keys a later cast makes alike) reports its own errors at
            # collect; drop then names what it was given.
            if not strict:
                raise e^
            return self._push(_drop_node(columns=names))
        var present = schema.columns()
        var kept = List[String]()
        for name in names:
            if name in present:
                kept.append(name)
            elif strict:
                _ = schema._index(name)
        return self._push(_drop_node(columns=kept))

    def drop(self, *names: String, strict: Bool = True) raises -> Self:
        """`drop` with the names as separate arguments."""
        return self.drop(variadic_strings(names), strict=strict)

    def drop(self, columns: Expr) raises -> Self:
        """Remove the columns a selector (or `col`) names, resolved against
        this plan's schema while the plan is built."""
        return self.drop(selected_names(columns, self._input_schema()._columns))

    def rename(
        self, mapping: Dict[String, String], *, strict: Bool = True
    ) raises -> Self:
        """Rename columns by old name, with the result and errors of
        DataFrame.rename. This is a select of every
        input column, aliased where renamed, so filters and column
        selections above it move below it in the input's names. The
        input's names are resolved here, as collect_schema resolves them,
        without reading rows. With strict=False, names the input lacks are
        ignored."""
        var names = self._input_schema().columns()
        if strict:
            for old in mapping.keys():
                if old not in names:
                    raise Error("Unknown column: " + old)
        var exprs = List[Expr](capacity=len(names))
        var seen = Dict[String, Bool]()
        var renamed = False
        for name in names:
            var output = mapping.get(name, name)
            if output in seen:
                raise Error("Rename produces duplicate column name: " + output)
            seen[output] = True
            if output != name:
                exprs.append(col(name).alias(output))
                renamed = True
            else:
                exprs.append(col(name))
        if not renamed:
            return self.copy()
        return self.select_exprs(exprs)

    def rename(
        self, function: def(String) raises thin -> String
    ) raises -> Self:
        """Rename every column using a Mojo function, resolving only schema."""
        var mapping = Dict[String, String]()
        for name in self._input_schema().columns():
            mapping[name] = function(name)
        return self.rename(mapping)

    def rename(self, function: def(String) thin -> String) raises -> Self:
        """Rename every column using a Mojo function, resolving only schema."""
        var mapping = Dict[String, String]()
        for name in self._input_schema().columns():
            mapping[name] = function(name)
        return self.rename(mapping)

    def cast(
        self, columns: Expr, dtype: DataType, *, strict: Bool = True
    ) raises -> Self:
        """Cast the columns a selector (or `col`) names to `dtype`, resolved
        against this plan's schema while the plan is built."""
        var dtypes = Dict[String, DataType]()
        for name in selected_names(columns, self._input_schema()._columns):
            dtypes[name] = dtype
        return self.cast(dtypes, strict=strict)

    def cast(
        self, dtypes: Dict[String, DataType], *, strict: Bool = True
    ) -> Self:
        """Cast named columns in place, as the `Dict[String, String]` form
        does."""
        var casts = List[Expr](capacity=len(dtypes))
        for item in dtypes.items():
            casts.append(col(item.key).cast(item.value, strict))
        if len(casts) == 0:
            return self.copy()
        return self.with_columns(casts)

    def cast(
        self, columns: Expr, dtype: String, *, strict: Bool = True
    ) raises -> Self:
        """Cast the columns a selector (or `col`) names to `dtype`, resolved
        against this plan's schema while the plan is built."""
        var dtypes = Dict[String, String]()
        for name in selected_names(columns, self._input_schema()._columns):
            dtypes[name] = dtype
        return self.cast(dtypes, strict=strict)

    def cast(
        self, dtypes: Dict[String, String], *, strict: Bool = True
    ) -> Self:
        """Cast named columns in place, as DataFrame.cast: a with_columns of
        `col(name).cast(dtype, strict)` per entry, so
        filters on other columns move below it and a cast column nothing
        above reads is not computed. An unknown name raises when the plan
        runs."""
        var casts = List[Expr](capacity=len(dtypes))
        for item in dtypes.items():
            casts.append(col(item.key).cast(item.value, strict))
        if len(casts) == 0:
            return self.copy()
        return self.with_columns(casts)

    def concat(self, other: Self) -> Self:
        """This plan's rows followed by `other`'s (SQL UNION ALL), as one
        plan: both inputs are optimized with the rest of it, and a column
        selection above reaches both scans. The inputs must have the same
        column names; a numeric column typed differently in the two takes
        the type that holds both, as in `concat`, and other types must
        match. `other`'s columns are taken in this plan's order. SQL UNION is `concat` followed by `unique`."""
        return self._binary(other, _concat_node())

    def _binary(self, other: Self, var node: PlanNode) -> Self:
        """`node` over this plan (left) and `other`'s (right), as one plan."""
        var result = self.copy()
        var left_root = len(result._plan._nodes) - 1
        var shift = len(result._plan._nodes)
        var slot_of = plan_merge_inputs(result._plan, other._plan)
        for node in other._plan._nodes:
            var copied = node.copy()
            if copied.left >= 0:
                copied.left += shift
            if copied.right >= 0:
                copied.right += shift
            if _is_scan(copied.kind):
                copied.set_source_slot(slot_of[copied.source_slot()])
            result._plan._nodes.append(copied^)
        node.left = left_root
        node.right = len(result._plan._nodes) - 1
        result._plan._nodes.append(node^)
        return result^

    def merge_sorted(
        self, other: Self, key: String, *, maintain_order: Bool = False
    ) raises -> Self:
        """`merge_sorted` on one key column."""
        return self.merge_sorted(other, [key], maintain_order=maintain_order)

    def merge_sorted(
        self, other: Self, key: List[String], *, maintain_order: Bool = False
    ) raises -> Self:
        """Interleave two plans that are each sorted by `key` (ascending,
        nulls first) into one plan sorted by `key`.

        The schemas must match exactly: the same names in the same order,
        with the same types. Rows with equal keys keep this plan's rows
        before `other`'s, and each side's own order, whatever
        `maintain_order` says (it is accepted for compatibility).

        Runs as a stable sort of this plan's rows followed by `other`'s.
        With one key of a number, temporal or decimal type, the sort reads
        the key once, finds each input as one ascending run and merges the
        two: only keys are compared and rows copied. Other keys, and inputs
        that are not sorted, take the full sort, so unsorted inputs still
        come out sorted by `key`. A later sort on the same keys finds its
        input already in that order and is dropped from the plan."""
        _ = maintain_order
        if len(key) == 0:
            raise Error("merge_sorted needs at least one key column")
        var left = self._input_schema()
        var right = other._input_schema()
        _check_same_schema("merge_sorted", left, right)
        var names = left.columns()
        for name in key:
            if name not in names:
                raise Error("merge_sorted: key column not found: " + name)
        return self.concat(other).sort(key, maintain_order=True)

    def update(
        self,
        other: Self,
        on: List[String] = List[String](),
        how: String = "left",
        *,
        include_nulls: Bool = False,
        maintain_order: String = "left",
    ) raises -> Self:
        """Overwrite this plan's values with `other`'s non-null values, on
        the rows whose `on` keys match (by row position when `on` is
        empty); see DataFrame.update."""
        return self._update(other, on, on, how, include_nulls, maintain_order)

    def update(
        self,
        other: Self,
        on: String,
        how: String = "left",
        *,
        include_nulls: Bool = False,
        maintain_order: String = "left",
    ) raises -> Self:
        """`update` on one key column."""
        return self._update(
            other, [on], [on], how, include_nulls, maintain_order
        )

    def update(
        self,
        other: Self,
        *,
        left_on: List[String],
        right_on: List[String],
        how: String = "left",
        include_nulls: Bool = False,
        maintain_order: String = "left",
    ) raises -> Self:
        """`update` matching left_on[i] in this plan to right_on[i] in
        `other`."""
        return self._update(
            other, left_on, right_on, how, include_nulls, maintain_order
        )

    def _update(
        self,
        other: Self,
        left_on: List[String],
        right_on: List[String],
        how: String,
        include_nulls: Bool,
        maintain_order: String,
    ) raises -> Self:
        """A join of this plan to `other` on the keys, then for each column
        both share (keys aside) the value from `other` where it has one
        and this plan's otherwise.

        Without `include_nulls` that is `coalesce(other's, this)`. With it a
        null from `other` wins too, so the join also carries a column that
        is true on every row `other` supplied: where it is null the row had
        no match and keeps this plan's value. The join's output order is
        not fixed, so row numbers taken on both sides before it put the
        rows back in the order `maintain_order` names; they and the joined
        copies of `other`'s columns are dropped at the end."""
        if how != "left" and how != "inner" and how != "full":
            raise Error(
                "update: how must be 'left', 'inner' or 'full', got '"
                + how
                + "'"
            )
        if (
            maintain_order != "none"
            and maintain_order != "left"
            and maintain_order != "right"
            and maintain_order != "left_right"
            and maintain_order != "right_left"
        ):
            raise Error(
                "update: maintain_order must be 'none', 'left', 'right',"
                " 'left_right' or 'right_left', got '" + maintain_order + "'"
            )
        if len(left_on) != len(right_on):
            raise Error(
                "update: left_on and right_on need the same number of keys"
            )
        var left_names = self._input_schema().columns()
        var right_names = other._input_schema().columns()
        return self._update_with_names(
            other,
            left_on,
            right_on,
            how,
            include_nulls,
            maintain_order,
            left_names,
            right_names,
        )

    def _update_with_names(
        self,
        other: Self,
        left_on: List[String],
        right_on: List[String],
        how: String,
        include_nulls: Bool,
        maintain_order: String,
        left_names: List[String],
        right_names: List[String],
    ) raises -> Self:
        """Lower an update with resolved column names and validated options."""
        for name in left_on:
            if name not in left_names:
                raise Error("update: left join column not found: " + name)
        for name in right_on:
            if name not in right_names:
                raise Error("update: right join column not found: " + name)
        var positional = len(left_on) == 0
        # With only key columns, `other` has nothing to write.
        if how != "full" and not positional:
            if len(right_names) == len(right_on):
                return self.copy()
        var taken = left_names.copy()
        taken.extend(right_names.copy())
        var left = self.copy()
        var right = other.copy()
        var left_keys = left_on.copy()
        var right_keys = right_on.copy()
        # Order columns: this plan's row numbers, then other's (positional
        # rows share one number, the key, so it alone orders them).
        var order = List[String]()
        var hidden = List[String]()
        if positional:
            var index = _unused_name("__update_row", taken)
            taken.append(index)
            left = left.with_row_index(index)
            right = right.with_row_index(index)
            left_keys = [index]
            right_keys = [index]
            hidden.append(index)
            if maintain_order != "none":
                order.append(index)
        var right_row = String()
        if not positional and maintain_order != "none":
            var left_row = _unused_name("__update_left_row", taken)
            taken.append(left_row)
            right_row = _unused_name("__update_right_row", taken)
            taken.append(right_row)
            left = left.with_row_index(left_row)
            right = right.with_row_index(right_row)
            hidden.append(left_row)
            hidden.append(right_row)
            if maintain_order.startswith("right"):
                order = [right_row, left_row]
            else:
                order = [left_row, right_row]
        var picked = List[Expr]()
        for name in right_keys:
            picked.append(col(name))
        if right_row != "":
            picked.append(col(right_row))
        var updated = List[String]()
        var copies = List[String]()
        for name in right_names:
            if name in left_names and name not in right_keys:
                var copy = _unused_name("__update_" + name, taken)
                taken.append(copy)
                updated.append(name)
                copies.append(copy)
                hidden.append(copy)
                picked.append(col(name).alias(copy))
        var matched = String()
        if include_nulls:
            matched = _unused_name("__update_matched", taken)
            taken.append(matched)
            hidden.append(matched)
            picked.append(lit(True).alias(matched))
        var joined = left.join(
            right.select_exprs(picked),
            left_on=left_keys,
            right_on=right_keys,
            how=how,
            coalesce=True,
        )
        var writes = List[Expr]()
        for i in range(len(updated)):
            if include_nulls:
                writes.append(
                    when(col(matched).is_null())
                    .then(col(updated[i]))
                    .otherwise(col(copies[i]))
                    .alias(updated[i])
                )
            else:
                writes.append(
                    coalesce([col(copies[i]), col(updated[i])]).alias(
                        updated[i]
                    )
                )
        if len(writes) > 0:
            joined = joined.with_columns(writes)
        if len(order) > 0:
            joined = joined.sort(order, nulls_last=True, maintain_order=True)
        return joined._push(_drop_node(columns=hidden))

    def sum(self) raises -> Self:
        """Sum each numeric column; unsupported columns are null."""
        return self._reduce_frame("sum")

    def mean(self) raises -> Self:
        """Mean each numeric column; unsupported columns are null."""
        return self._reduce_frame("mean")

    def min(self) raises -> Self:
        """Minimum of each ordered column; nested columns are null."""
        return self._reduce_frame("min")

    def max(self) raises -> Self:
        """Maximum of each ordered column; nested columns are null."""
        return self._reduce_frame("max")

    def median(self) raises -> Self:
        """Median of each numeric column; unsupported columns are null."""
        return self._reduce_frame("median")

    def count(self) raises -> Self:
        """Count non-null values in every column, as UInt32."""
        return self._reduce_frame("count")

    def product(self) raises -> Self:
        """Product of each numeric column; unsupported columns are null."""
        return self._reduce_frame("product")

    def std(self, ddof: Int = 1) raises -> Self:
        """Column-wise standard deviation, with nonnegative ddof."""
        return self._reduce_frame("std", ddof=ddof)

    def var(self, ddof: Int = 1) raises -> Self:
        """Column-wise variance, with nonnegative ddof."""
        return self._reduce_frame("var", ddof=ddof)

    def quantile(
        self, quantile: Float64, interpolation: String = "nearest"
    ) raises -> Self:
        """Numeric column quantiles; interpolation defaults to nearest."""
        return self._reduce_frame(
            "quantile", quantile=quantile, interpolation=interpolation
        )

    def _reduce_frame(
        self,
        reduction: String,
        *,
        ddof: Int = 1,
        quantile: Float64 = 0.5,
        interpolation: String = "nearest",
    ) raises -> Self:
        var expressions = self._input_schema()._frame_reduction_exprs(
            reduction, ddof, quantile, interpolation
        )
        if len(expressions) == 0:
            return DataFrame(List[Series](), height=1).lazy()
        return self.select_exprs(expressions)

    def describe(
        self,
        percentiles: List[Float64] = [0.25, 0.5, 0.75],
        interpolation: String = "nearest",
    ) raises -> DataFrame:
        """DataFrame.describe's summary of this plan's result: one select of
        the summary reductions over the plan, collected without
        materializing all rows."""
        var schema = self._input_schema()
        var qs = _describe_percentiles(percentiles)
        var exprs = schema._describe_exprs(qs, interpolation)
        var stats = self.select_exprs(exprs).collect() if len(
            exprs
        ) > 0 else DataFrame(List[Series](), height=1)
        return schema._described(qs, stats)

    def clear(self, n: Int = 0) raises -> Self:
        """This plan's schema with n rows of nulls, as DataFrame.clear. With
        n = 0 it is head(0) of this plan; otherwise a new
        plan over a frame of nulls built from the schema."""
        if n < 0:
            raise Error("clear: n must be nonnegative")
        if n == 0:
            return self.head(0)
        return Self(self._input_schema().clear(n))

    def gather(
        self, indices: List[Int], *, null_on_oob: Bool = False
    ) raises -> Self:
        """The rows at `indices`, in that order; see DataFrame.gather."""
        var values = List[Int64](capacity=len(indices))
        for i in indices:
            values.append(Int64(i))
        return self.gather(
            Self(DataFrame([Series("index", Column[Int64](values^))])),
            null_on_oob=null_on_oob,
        )

    def gather(self, indices: Self, *, null_on_oob: Bool = False) -> Self:
        """The rows at the positions `indices` (a plan with one integer
        column) lists, in its order: a negative index
        counts from the end, a null index gives a row of nulls, and an
        index out of range raises when the plan runs, or with
        null_on_oob=True gives a row of nulls. Filters and slices above it
        stay above it."""
        return self._binary(indices, _gather_node(null_on_oob=null_on_oob))

    def top_k(
        self, k: Int, by: List[String], *, reverse: Bool = False
    ) raises -> Self:
        """The k rows with greatest keys in `by`, using descending order
        (ascending with reverse=True), nulls last, and a top-k selection."""
        if k < 0:
            raise Error("k must be nonnegative")
        var n = len(by)
        return self.sort(
            by,
            descending=List[Bool](length=n, fill=not reverse),
            nulls_last=List[Bool](length=n, fill=True),
        ).head(k)

    def top_k(
        self, k: Int, by: String, *, reverse: Bool = False
    ) raises -> Self:
        return self.top_k(k, [by], reverse=reverse)

    def bottom_k(
        self, k: Int, by: List[String], *, reverse: Bool = False
    ) raises -> Self:
        """The k rows DataFrame.bottom_k gives: a sort by `by` ascending
        (descending with reverse=True), nulls last, then head(k)."""
        if k < 0:
            raise Error("k must be nonnegative")
        var n = len(by)
        return self.sort(
            by,
            descending=List[Bool](length=n, fill=reverse),
            nulls_last=List[Bool](length=n, fill=True),
        ).head(k)

    def bottom_k(
        self, k: Int, by: String, *, reverse: Bool = False
    ) raises -> Self:
        return self.bottom_k(k, [by], reverse=reverse)

    def tail(self, n: Int = 5) -> Self:
        """The last n rows; a negative n drops the first -n rows. See
        DataFrame.tail. Filters and slices written above it stay above
        it."""
        return self._push(_tail_node(count=n))

    def reverse(self) -> Self:
        """The rows in reverse order; see DataFrame.reverse."""
        return self._push(_reverse_node())

    def shift(self, n: Int = 1, *, fill_value: Optional[Expr] = None) -> Self:
        """Every column moved n rows later (earlier when negative), the
        vacated rows null or `fill_value`; see DataFrame.shift."""
        var exprs = List[Expr]()
        if fill_value:
            exprs.append(fill_value.value().copy())
        return self._push(_shift_node(fill=exprs, count=n))

    def with_row_index(self, name: String = "index", offset: Int64 = 0) -> Self:
        """Prepend an Int64 row number starting at offset; see
        DataFrame.with_row_index. The numbers count the rows this plan
        produces here, so filters and slices above it stay above it."""
        return self._push(_row_index_node(name=name, start=Int(offset)))

    def with_row_index(
        self,
        name: String = "index",
        offset: Int64 = 0,
        *,
        order_by: List[String],
    ) raises -> Self:
        """Prepend each row's Int64 position in `order_by` order (ascending,
        nulls first, ties in input order), plus offset, keeping the rows
        where they are: `int_range(len()).over(order_by=...)` before every
        column."""
        if len(order_by) == 0:
            return self.with_row_index(name, offset)
        var columns = self._input_schema().columns()
        if name in columns:
            raise Error("Row index name collides with column: " + name)
        var position = int_range(row_len()).over(order_by=order_by)
        if offset != 0:
            position = position + lit(offset)
        var exprs = List[Expr](capacity=len(columns) + 1)
        exprs.append(position.alias(name))
        for column in columns:
            exprs.append(col(column))
        return self.select_exprs(exprs)

    def with_row_index(
        self, name: String = "index", offset: Int64 = 0, *, order_by: String
    ) raises -> Self:
        return self.with_row_index(name, offset, order_by=[order_by])

    def explode(
        self,
        columns: List[String],
        *,
        empty_as_null: Bool = True,
        keep_nulls: Bool = True,
    ) raises -> Self:
        """One row per list element; see DataFrame.explode. Without
        empty_as_null or keep_nulls, a filter on the first column drops
        the rows whose empty or null list gives no row, before the
        explode."""
        if (empty_as_null and keep_nulls) or len(columns) == 0:
            return self._push(_explode_node(columns=columns))
        var first = col(columns[0])
        var keep: Expr
        if not keep_nulls:
            keep = first.is_not_null()
        else:
            keep = first.is_null()
        if not empty_as_null:
            var dtype = self._input_schema().column(columns[0]).dtype()
            var count = first.arr().len() if dtype.is_array() else (
                first.list().len()
            )
            var nonempty = count > lit(0)
            keep = (keep | nonempty) if keep_nulls else nonempty^
        return self.filter(keep)._push(_explode_node(columns=columns))

    def explode(
        self,
        column: String,
        *,
        empty_as_null: Bool = True,
        keep_nulls: Bool = True,
    ) raises -> Self:
        return self.explode(
            [column], empty_as_null=empty_as_null, keep_nulls=keep_nulls
        )

    def explode(
        self,
        *columns: String,
        empty_as_null: Bool = True,
        keep_nulls: Bool = True,
    ) raises -> Self:
        """`explode` with the column names as separate arguments."""
        return self.explode(
            variadic_strings(columns),
            empty_as_null=empty_as_null,
            keep_nulls=keep_nulls,
        )

    def unnest(self, column: String) -> Self:
        """Replace a struct column with its fields; see DataFrame.unnest."""
        return self._push(_unnest_node(column=column))

    def unpivot(
        self,
        on: Expr,
        index: List[String] = List[String](),
        *,
        variable_name: String = "variable",
        value_name: String = "value",
    ) raises -> Self:
        """Unpivot the columns a selector (or `col`) names, resolved against
        this plan's schema while the plan is built; it must match at least
        one column."""
        var names = selected_names(on, self._input_schema()._columns)
        if len(names) == 0:
            raise Error("unpivot: the `on` selector matched no columns")
        return self.unpivot(
            names, index, variable_name=variable_name, value_name=value_name
        )

    def unpivot(
        self,
        on: List[String] = List[String](),
        index: List[String] = List[String](),
        *,
        variable_name: String = "variable",
        value_name: String = "value",
    ) -> Self:
        """Wide to long: one row per (input row, `on` column), with the
        same output and errors as DataFrame.unpivot. `on` defaults to every
        non-index column. Filters and slices above it stay above it."""
        return self._push(
            _unpivot_node(
                columns=on,
                index=index,
                variable_name=variable_name,
                value_name=value_name,
            )
        )

    def _input_schema(self) raises -> DataFrame:
        """This plan's output names and types with no rows, using
        `collect_schema` (every scan yields no rows), for
        the methods below that choose columns by type or take every
        column, by expanding selectors against the input schema."""
        return self._execute(len(self._plan._nodes) - 1, True).clear()

    def fill_null(self, value: Expr, subset: Expr) raises -> Self:
        """Fill nulls in the columns a selector (or `col`) names, resolved
        against this plan's schema while the plan is built. A selector
        matching nothing changes nothing."""
        var names = selected_names(subset, self._input_schema()._columns)
        if len(names) == 0:
            return self.copy()
        return self.fill_null(value, names)

    def fill_null(self, value: String, subset: Expr) raises -> Self:
        """Fill nulls in the selected string columns with a string."""
        return self.fill_null(lit(value), subset)

    def fill_null(
        self, value: String, subset: List[String] = List[String]()
    ) raises -> Self:
        """Fill nulls in string columns with a string; see the Expr
        overload."""
        return self.fill_null(lit(value), subset)

    def fill_null(
        self, value: Expr, subset: List[String] = List[String]()
    ) raises -> Self:
        """Fill nulls with a scalar value, choosing columns from this plan's
        schema: a with_columns of `col(c).fill_null(value)` for each
        selected column.
        Unknown subset names raise here, while the plan is built."""
        var fills = self._input_schema()._fill_null_exprs(value, subset)
        if len(fills) == 0:
            return self.copy()
        return self.with_columns(fills)

    def fill_null(
        self,
        *,
        strategy: String,
        limit: Optional[Int] = None,
        subset: List[String] = List[String](),
    ) raises -> Self:
        """Fill nulls by strategy over the whole input; see DataFrame.fill_null."""
        var run_limit = self._input_schema()._fill_strategy_limit(
            strategy, limit, subset
        )
        return self._push(
            _fill_null_strategy_node(
                strategy=strategy, limit=run_limit, subset=subset
            )
        )

    def map_batches(self, function: FrameFunction) raises -> Self:
        """`map_batches` whose result has this plan's columns."""
        return self._map_batches(function, None)

    def map_batches(
        self, function: FrameFunction, schema: Schema
    ) raises -> Self:
        """Call a Mojo function on the whole frame: `def(DataFrame) raises
        -> DataFrame`.

        `schema` declares the result's columns (names, order and types), so
        the plan knows them without calling the function, and a result that
        differs raises. Without one, the result is assumed to have this
        plan's columns. The call is a boundary in the plan: it reads every
        column of its input, filters and slices above it stay above it,
        and those below it still run first. It is called once, on all rows
        (never on none: with no rows the result is empty), possibly on a
        worker thread.
        """
        return self._map_batches(function, schema_type(schema))

    def _map_batches(
        self, function: FrameFunction, schema: Optional[DataType]
    ) -> Self:
        return self._push(
            _map_frame_node(
                frame_address(function), List[Expr](), schema, False
            )
        )

    def upsample(
        self,
        time_column: String,
        *,
        every: String,
        group_by: List[String] = List[String](),
        maintain_order: Bool = False,
    ) raises -> Self:
        """Insert rows for missing time steps; see DataFrame.upsample. The
        arguments are checked against this plan's schema here; the rows'
        order is checked when it runs. Filters above it stay above it."""
        check_upsample(self._input_schema(), time_column, every, group_by)
        return self._push(
            _upsample_node(
                time_column=time_column,
                every=every,
                group_by=group_by,
                maintain_order=maintain_order,
            )
        )

    def upsample(
        self,
        time_column: String,
        *,
        every: String,
        group_by: String,
        maintain_order: Bool = False,
    ) raises -> Self:
        return self.upsample(
            time_column,
            every=every,
            group_by=[group_by],
            maintain_order=maintain_order,
        )

    def fill_nan(self, value: Float64) raises -> Self:
        """Replace floating NaNs with a numeric scalar, preserving column dtypes."""
        return self.fill_nan(lit(value))

    def fill_nan(self, value: Expr) raises -> Self:
        """Replace NaNs in floating columns; see DataFrame.fill_nan."""
        return self.with_columns(self._input_schema()._fill_nan_exprs(value))

    def drop_nans(self, subset: List[String] = List[String]()) raises -> Self:
        """Remove NaN rows, retaining nulls; see DataFrame.drop_nans."""
        var predicate = self._input_schema()._drop_nan_predicate(subset)
        return self.filter(predicate.value()) if predicate else self.copy()

    def drop_nulls(self, subset: List[String] = List[String]()) raises -> Self:
        """Keep rows with no null in subset (default: every column), using
        each column's `is_not_null` predicate."""
        var names = subset.copy()
        if len(names) == 0:
            names = self._input_schema().columns()
        if len(names) == 0:
            return self.copy()
        var keep = col(names[0]).is_not_null()
        for k in range(1, len(names)):
            keep = keep & col(names[k]).is_not_null()
        return self.filter(keep)

    def null_count(self) raises -> Self:
        """One row holding each column's null count as Int64, as
        DataFrame.null_count: a select of `col(c).null_count()` per
        column."""
        var counts = List[Expr]()
        for name in self._input_schema().columns():
            counts.append(col(name).null_count())
        return self.select_exprs(counts)

    def n_unique(self, subset: List[String] = List[String]()) raises -> Self:
        """One row, one Int64 column "n_unique": the number of distinct
        rows on subset (default: every column), the value
        DataFrame.n_unique returns. Built as the subset's unique rows
        counted."""
        var keys = subset.copy()
        if len(keys) == 0:
            keys = self._input_schema().columns()
        if len(keys) == 0:
            raise Error("n_unique requires at least one column")
        return (
            self.select(keys)
            .unique()
            .select(col(keys[0]).len().alias("n_unique"))
        )

    def is_duplicated(
        self, subset: List[String] = List[String]()
    ) raises -> Self:
        """One Boolean column "is_duplicated", true for every row whose key
        on subset (default: every column) occurs more than once: the
        Series DataFrame.is_duplicated returns, as a frame."""
        return self._key_occurs(subset, "is_duplicated")

    def is_unique(self, subset: List[String] = List[String]()) raises -> Self:
        """One Boolean column "is_unique", true for every row whose key on
        subset (default: every column) occurs exactly once: the Series
        DataFrame.is_unique returns, as a frame."""
        return self._key_occurs(subset, "is_unique")

    def _key_occurs(self, subset: List[String], name: String) raises -> Self:
        # Each row's key count is a row count over the key's partition
        # (nulls are one key, as in DataFrame.is_duplicated).
        var keys = subset.copy()
        if len(keys) == 0:
            keys = self._input_schema().columns()
        if len(keys) == 0:
            raise Error(name + " requires at least one column")
        var occurs = col(keys[0]).len().over(keys)
        var flag = occurs == lit(Int64(1))
        if name == "is_duplicated":
            flag = occurs > lit(Int64(1))
        return self.select_exprs([flag.alias(name)])

    def group_by_dynamic(
        self,
        index_column: String,
        every: String,
        period: Optional[String] = None,
        offset: Optional[String] = None,
        closed: String = "left",
        label: String = "left",
        group_by: List[String] = List[String](),
    ) -> LazyTimeGroupBy:
        """Group rows into calendar-aligned, possibly overlapping windows of
        the index column; see DataFrame.group_by_dynamic.

        The index need not be sorted; see DataFrame.group_by_dynamic for the
        output order. Filters and slices above the aggregation stay above it,
        and its input is read in full before any window is formed.
        """
        return LazyTimeGroupBy(
            self.copy(),
            _dynamic_window_node(
                index_column=index_column,
                groups=group_by,
                every=every,
                period=period.value() if period else every,
                offset=offset.value() if offset else "0d",
                closed=closed,
                label=label,
            ),
        )

    def group_by_dynamic(
        self,
        index_column: String,
        every: String,
        period: Optional[String] = None,
        offset: Optional[String] = None,
        closed: String = "left",
        label: String = "left",
        *,
        group_by: String,
    ) -> LazyTimeGroupBy:
        return self.group_by_dynamic(
            index_column,
            every,
            period,
            offset,
            closed,
            label,
            List[String]([group_by]),
        )

    def group_by_dynamic(
        self,
        index_column: String,
        every: String,
        period: Optional[String] = None,
        offset: Optional[String] = None,
        closed: String = "left",
        label: String = "left",
        *,
        group_by: NoneType,
    ) -> LazyTimeGroupBy:
        return self.group_by_dynamic(
            index_column, every, period, offset, closed, label, List[String]()
        )

    def rolling(
        self,
        index_column: String,
        period: String,
        offset: Optional[String] = None,
        closed: String = "right",
        group_by: List[String] = List[String](),
    ) -> LazyTimeGroupBy:
        """Aggregate a duration window ending at each row's index value;
        see DataFrame.rolling.

        The index need not be sorted; output rows keep input row order within
        each group. Filters and slices above the aggregation stay above it,
        and its input is read in full before any window is formed.
        """
        return LazyTimeGroupBy(
            self.copy(),
            _rolling_window_node(
                index_column=index_column,
                groups=group_by,
                period=period,
                offset=offset.value() if offset else negate_period(period),
                closed=closed,
            ),
        )

    def rolling(
        self,
        index_column: String,
        period: String,
        offset: Optional[String] = None,
        closed: String = "right",
        *,
        group_by: String,
    ) -> LazyTimeGroupBy:
        return self.rolling(
            index_column, period, offset, closed, List[String]([group_by])
        )

    def rolling(
        self,
        index_column: String,
        period: String,
        offset: Optional[String] = None,
        closed: String = "right",
        *,
        group_by: NoneType,
    ) -> LazyTimeGroupBy:
        return self.rolling(
            index_column, period, offset, closed, List[String]()
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: List[String] = List[String](),
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Optional[AnyValue] = None,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        """As-of join, sorting unsorted sides at execution; see DataFrame.join_asof.

        Inputs are materialized for a complete ordered scan. Optimizations
        do not push filters or slices across this order-sensitive join.
        """
        var lhs = left_on
        var rhs = right_on
        if on != "":
            if lhs != "" or rhs != "":
                raise Error("join_asof: use on or left_on/right_on, not both")
            lhs = on
            rhs = on
        if lhs == "" or rhs == "":
            raise Error("join_asof requires on or both left_on and right_on")
        if len(by_left) > 0 or len(by_right) > 0:
            var renames = _asof_right_renames(
                other._input_schema().columns(), by, by_left, by_right, suffix
            )
            return self.join_asof(
                other.rename(renames),
                left_on=lhs,
                right_on=rhs,
                by=by_left,
                strategy=strategy,
                tolerance=tolerance,
                suffix=suffix,
                allow_exact_matches=allow_exact_matches,
            )
        var result = self.join(
            other, left_on=[lhs], right_on=[rhs], suffix=suffix
        )
        ref node = result._plan._nodes[len(result._plan._nodes) - 1]
        node.set_asof_options(strategy, allow_exact_matches, tolerance, by)
        return result^

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: List[String] = List[String](),
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Int,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=by,
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=Optional(AnyValue(Int64(tolerance))),
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: List[String] = List[String](),
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Float64,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=by,
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=Optional(AnyValue(tolerance)),
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: String,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Optional[AnyValue] = None,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=[by],
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: String,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Int,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=[by],
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: String,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Float64,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=[by],
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: NoneType,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Optional[AnyValue] = None,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=List[String](),
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: NoneType,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Int,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=List[String](),
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: NoneType,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Float64,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=List[String](),
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join(
        self,
        other: Self,
        on: List[String],
        how: String = "inner",
        suffix: String = "_right",
        coalesce: Bool = True,
        validate: String = "m:m",
    ) -> Self:
        """Join with another lazy plan on keys named alike on both sides;
        see DataFrame.join."""
        return self.join(
            other,
            left_on=on,
            right_on=on,
            how=how,
            suffix=suffix,
            coalesce=coalesce,
            validate=validate,
        )

    def join(
        self,
        other: Self,
        *,
        left_on: List[String],
        right_on: List[String],
        how: String = "inner",
        suffix: String = "_right",
        coalesce: Bool = True,
        validate: String = "m:m",
    ) -> Self:
        """Join with another lazy plan on paired keys: left_on[i] matches
        right_on[i], as in DataFrame.join. Projection and predicate
        pushdown see both key lists, so each input reads only its own keys
        and the columns used above the join. `validate` ("m:m", "1:m",
        "m:1" or "1:1") checks keys are unique as DataFrame.join does; an
        unknown name raises when the plan runs."""
        var result = self.copy()
        var left_root = len(result._plan._nodes) - 1
        var shift = len(result._plan._nodes)
        var slot_of = plan_merge_inputs(result._plan, other._plan)
        for node in other._plan._nodes:
            var copied = node.copy()
            if copied.left >= 0:
                copied.left += shift
            if copied.right >= 0:
                copied.right += shift
            if _is_scan(copied.kind):
                copied.set_source_slot(slot_of[copied.source_slot()])
            result._plan._nodes.append(copied^)
        var join = _join_node(
            left=left_root,
            right=len(result._plan._nodes) - 1,
            left_keys=left_on,
            join_type=how,
            type_code=join_code(how),
            right_keys=right_on,
            coalesce=coalesce,
            suffix=suffix,
            validate=join_validate_code(validate),
        )
        result._plan._nodes.append(join^)
        return result^

    def join(
        self,
        other: Self,
        *,
        left_on: List[Expr],
        right_on: List[Expr],
        how: String = "inner",
        suffix: String = "_right",
        coalesce: Bool = True,
        validate: String = "m:m",
    ) raises -> Self:
        """Join on key expressions: left_on[i], computed over this plan's
        rows, matches right_on[i], computed over `other`'s. Each key is
        computed once per side, as a hidden column the output drops, so the
        output has the inputs' columns and not the computed keys. When any
        key is more than a plain column, both sides' columns are all kept
        (coalesce does not apply: a computed key has no input column to
        fill); keys that are all plain columns join as the key-name
        overload does."""
        if len(left_on) == 0 or len(left_on) != len(right_on):
            raise Error(
                "Join requires the same nonzero number of left and right keys"
            )
        var left_names = List[String]()
        var right_names = List[String]()
        var plain = True
        for k in range(len(left_on)):
            var l = _plain_key(left_on[k])
            var r = _plain_key(right_on[k])
            if not l or not r:
                plain = False
                break
            left_names.append(l.value())
            right_names.append(r.value())
        if plain:
            return self.join(
                other,
                left_on=left_names,
                right_on=right_names,
                how=how,
                suffix=suffix,
                coalesce=coalesce,
                validate=validate,
            )
        var taken = Dict[String, Bool]()
        for name in self._columns_of(len(self._plan._nodes) - 1):
            taken[name] = True
        for name in other._columns_of(len(other._plan._nodes) - 1):
            taken[name] = True
        var left_keys = List[String]()
        var right_keys = List[String]()
        var left_exprs = List[Expr]()
        var right_exprs = List[Expr]()
        for k in range(len(left_on)):
            # Named after the key's own name, so an error about the key
            # (validate's) reads naturally.
            var l = _hidden_key_name(left_on[k]._name + " (key)", taken)
            var r = _hidden_key_name(right_on[k]._name + " (right key)", taken)
            left_keys.append(l)
            right_keys.append(r)
            left_exprs.append(left_on[k].alias(l))
            right_exprs.append(right_on[k].alias(r))
        var joined = self.with_columns(left_exprs).join(
            other.with_columns(right_exprs),
            left_on=left_keys,
            right_on=right_keys,
            how=how,
            suffix=suffix,
            coalesce=False,
            validate=validate,
        )
        var code = join_code(how)
        var hidden = left_keys.copy()
        if code != JOIN_SEMI and code != JOIN_ANTI:
            hidden.extend(right_keys.copy())
        return joined._push(_drop_node(columns=hidden))

    def join(
        self,
        other: Self,
        on: String,
        how: String = "inner",
        suffix: String = "_right",
        coalesce: Bool = True,
        validate: String = "m:m",
    ) -> Self:
        return self.join(other, [on], how, suffix, coalesce, validate)

    def join(
        self, other: Self, *, how: String, suffix: String = "_right"
    ) raises -> Self:
        """Cross join: every row of this plan paired with every row of
        `other`, in an unspecified order; see
        DataFrame.join(right, how="cross")."""
        if join_code(how) != JOIN_CROSS:
            raise Error("Join how='" + how + "' requires key columns")
        return self.join(
            other,
            left_on=List[String](),
            right_on=List[String](),
            how=how,
            suffix=suffix,
        )

    def join_where(
        self, other: Self, predicates: List[Expr], suffix: String = "_right"
    ) raises -> Self:
        """Inner join on arbitrary predicates over both inputs' columns, as
        `events.join_where(sessions, [col("ts") >= col("start"),
        col("ts") < col("end")])`: every pair of a left and a right row for
        which all predicates hold. Predicates name right columns as the
        output does: a right name the left side also has carries `suffix`.
        The output is every left column, then every right column, in an
        unspecified row order.

        It plans as a cross join under a filter, which planning lowers:
        equalities of a left and a right column become a hash join; failing
        that, up to two inequalities (<, <=, >, >=) of number or temporal
        expressions become an inequality join, which finds matches from
        sorted keys (a range join when both bound one key of a side, else a
        two-key join) instead of pairing every row; the other predicates
        filter the joined rows."""
        if len(predicates) == 0:
            raise Error("join_where requires at least one predicate")
        var predicate = predicates[0].copy()
        for k in range(1, len(predicates)):
            predicate = predicate & predicates[k]
        return self.join(other, how="cross", suffix=suffix).filter(predicate)

    def sink_parquet(
        self,
        file: String,
        *,
        compression: String = "zstd",
        row_group_size: Int = 1_000_000,
        batch_size: Int = 65536,
        optimize: Bool = True,
    ) raises:
        """Execute the query into an atomic Parquet output, rows in the
        query's order.

        Rows straight from a scan's steps and joins are written as each
        morsel completes, without collecting them. Row groups span batches.
        Aggregates, sorts and other materializing operators keep their
        usual memory requirements.
        """
        self._sink_file(
            file,
            "parquet",
            compression=compression,
            row_group_size=row_group_size,
            batch_size=batch_size,
            optimize=optimize,
        )

    def sink_csv(
        self,
        path: String,
        *,
        has_header: Bool = True,
        separator: String = ",",
        quote_style: String = "necessary",
        null_value: String = "",
        line_terminator: String = "\n",
        buffer_size: Int = 65536,
        batch_size: Int = 65536,
        optimize: Bool = True,
    ) raises:
        """Execute the query into CSV in the query's row order, publishing
        after successful close.

        Formatting options match write_csv. One header is written, including
        for an empty result. A scan may safely replace its own source path.
        """
        self._sink_file(
            path,
            "csv",
            has_header=has_header,
            separator=separator,
            quote_style=quote_style,
            null_value=null_value,
            line_terminator=line_terminator,
            buffer_size=buffer_size,
            batch_size=batch_size,
            optimize=optimize,
        )

    def _sink_file(
        self,
        path: String,
        format: String,
        *,
        compression: String = "zstd",
        row_group_size: Int = 1_000_000,
        has_header: Bool = True,
        separator: String = ",",
        quote_style: String = "necessary",
        null_value: String = "",
        line_terminator: String = "\n",
        buffer_size: Int = 65536,
        batch_size: Int = 65536,
        optimize: Bool = True,
    ) raises:
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        var plan = self._optimized() if optimize else self.copy()
        if not optimize:
            plan_prepare_dataset_projections(plan._plan)
            plan_order_enums(plan._plan)
            plan_unique_as_aggregate(plan._plan)
            plan_lower_whole_input_filters(plan._plan)
            plan_lower_right_joins(plan._plan)
            plan_lower_join_where(plan._plan)
            plan_align_join_keys(plan._plan)
            plan_compute_elementwise_calls(plan._plan)
        var shared = List[QueryContext]()
        if optimize:
            shared = plan._share_subplans(True, batch_size)
            plan._order_joins(True, batch_size)
            plan._push_partial_aggregates()
        plan._plan._prefetched = Optional(ArcPointer(Dict[Int, DataFrame]()))
        plan._plan._prefetched_indexes = Optional(
            ArcPointer(Dict[Int, _ReadyIndex]())
        )
        var index = len(plan._plan._nodes) - 1
        var schema = plan._execute(index, True, False, batch_size).clear()
        var output = FileSink(
            schema,
            path,
            format,
            compression=compression,
            row_group_size=row_group_size,
            has_header=has_header,
            separator=separator,
            quote_style=quote_style,
            null_value=null_value,
            line_terminator=line_terminator,
            buffer_size=buffer_size,
        )
        # The query runs as `collect` runs it, through the same sinks. When
        # its rows come straight from a pipeline's materialized morsels,
        # the workers write each morsel's batch as it completes, in source
        # order (`FileSink.offer`), and the result left here has no rows;
        # otherwise the result (an aggregate's, a top-N's, a slice's) is
        # written here.
        var crew = Crew.start()
        try:
            var final: Optional[DataFrame]
            if len(shared) > 0:
                final = plan_run_shared(
                    plan._plan,
                    shared,
                    index,
                    True,
                    batch_size,
                    Int(Pointer(to=output)),
                )
            else:
                final = plan_stream_execute(
                    plan._plan, index, batch_size, Int(Pointer(to=output))
                )
            var frame = final.take() if final else plan._execute(
                index, False, True, batch_size
            )
            output.write_frame(frame, batch_size)
            output.finish()
            crew.release()
        except e:
            crew.release()
            raise e^

    def collect(
        self,
        *,
        optimize: Bool = True,
        streaming: Bool = True,
        batch_size: Int = 65536,
        engine: String = "auto",
    ) raises -> DataFrame:
        """Optimize (unless disabled) and execute the plan.

        Streaming batches default to 65,536 rows. Set streaming=False to use
        the materializing executor. Stateful/global operations retain their
        documented boundaries; collecting still retains the final output.

        Parallel work inside runs on one crew of threads started for the
        query (`parallel.Crew`) and joined before this returns.

        engine='auto' places work on the CPU or an installed provider's
        device by this machine's measured costs; without a provider or a
        calibration it uses the CPU. 'cpu' forces CPU; 'accel' uses an
        optional registered provider or an explicit runtime.
        """
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        var backend = _select_backend(engine)
        backend.require_available()
        if engine == "accel":
            return _execute_accel(
                self._with_accelerator_settings(optimize, streaming, batch_size)
            )[0].copy()
        # A device region's CPU retry belongs to its enclosing observation.
        if (
            execution_trace_path()
            and not self._plan._report
            and not self._plan._device_observation
        ):
            return self.profile(
                engine=engine,
                optimize=optimize,
                streaming=streaming,
                batch_size=batch_size,
            )[0].copy()
        # A placement that keeps every unit on the CPU hands back the plan
        # it optimized, so it is not optimized twice.
        var cpu_streaming = streaming
        var optimized = Optional[LazyFrame]()
        if engine == "auto":
            var placed = _collect_placed(
                self,
                _RegisteredProvider(),
                optimize,
                cpu_streaming,
                batch_size,
                optimized,
                registered_provider=True,
            )
            if placed:
                return placed.take()
        var crew = Crew.start()
        try:
            var result: DataFrame
            if optimized:
                var plan = optimized.take()
                # Pipeline placement already priced these units. Offering the
                # terminal again can materialize its input (e.g. a join) just
                # to discover that its layout has no measured device cost.
                result = plan._collect(
                    optimize=optimize,
                    streaming=cpu_streaming,
                    batch_size=batch_size,
                    optimized=True,
                )
            elif engine == "auto" and _automatic_handoff():
                var handoff = self._with_handoff(HANDOFF_AUTO)
                handoff._plan.prepare_default_device_memory_limit()
                result = handoff._collect(
                    optimize=optimize,
                    streaming=streaming,
                    batch_size=batch_size,
                )
            else:
                result = self._collect(
                    optimize=optimize,
                    streaming=streaming,
                    batch_size=batch_size,
                )
            crew.release()
            return result^
        except e:
            crew.release()
            raise e^

    def collect[
        B: AcceleratorBackend
    ](
        self,
        *,
        accelerator: B,
        engine: String = "accel",
        optimize: Bool = True,
        streaming: Bool = True,
        batch_size: Int = 65536,
    ) raises -> DataFrame:
        """Execute with an explicit optional runtime and its placement policy.

        Requested execution settings travel with a dispatch copy of the plan.
        A provider runs the plan its own way: a discrete device runs whole
        plans, and a device sharing memory with the CPU runs the plan on the
        CPU executor with supported nodes handed over (`_with_handoff`).
        """
        _ = _select_backend(engine)
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        if engine == "auto":
            if (
                execution_trace_path()
                and not self._plan._report
                and not self._plan._device_observation
            ):
                return self.profile(
                    accelerator=accelerator,
                    engine=engine,
                    optimize=optimize,
                    streaming=streaming,
                    batch_size=batch_size,
                )[0].copy()
            var cpu_streaming = streaming
            var optimized = Optional[LazyFrame]()
            var placed = _collect_placed(
                self,
                accelerator,
                optimize,
                cpu_streaming,
                batch_size,
                optimized,
            )
            if placed:
                return placed.take()
            if not optimized:
                return self.collect(
                    engine="cpu",
                    optimize=optimize,
                    streaming=streaming,
                    batch_size=batch_size,
                )
            var crew = Crew.start()
            try:
                var result = optimized.value()._collect(
                    optimize=optimize,
                    streaming=cpu_streaming,
                    batch_size=batch_size,
                    optimized=True,
                )
                crew.release()
                return result^
            except e:
                crew.release()
                raise e^
        if engine != "accel":
            return self.collect(
                engine=engine,
                optimize=optimize,
                streaming=streaming,
                batch_size=batch_size,
            )
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        return accelerator.execute(
            self._with_accelerator_settings(optimize, streaming, batch_size)
        )[0].copy()

    def profile[
        B: AcceleratorBackend
    ](
        self,
        *,
        accelerator: B,
        engine: String = "accel",
        optimize: Bool = True,
        streaming: Bool = True,
        batch_size: Int = 65536,
    ) raises -> Tuple[DataFrame, DataFrame]:
        """Execute with a provider and report its observed execution regions."""
        _ = _select_backend(engine)
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        if engine == "auto":
            var plan = self.copy()
            var report = self._plan._report.value().copy() if self._plan._report else ArcPointer(
                ExecutionReport()
            )
            plan._plan._report = report
            var result: DataFrame
            try:
                result = plan.collect(
                    accelerator=accelerator,
                    engine=engine,
                    optimize=optimize,
                    streaming=streaming,
                    batch_size=batch_size,
                )
            except error:
                if not self._plan._report:
                    trace_execution(report[].frame(), "failed")
                raise error^
            var measured = report[].frame()
            if not self._plan._report:
                trace_execution(measured)
            return (result^, measured^)
        if engine != "accel":
            return self.profile(
                engine=engine,
                optimize=optimize,
                streaming=streaming,
                batch_size=batch_size,
            )
        return accelerator.execute_profiled(
            self._with_accelerator_settings(optimize, streaming, batch_size)
        )

    def profile(
        self,
        *,
        optimize: Bool = True,
        streaming: Bool = True,
        batch_size: Int = 65536,
        engine: String = "auto",
    ) raises -> Tuple[DataFrame, DataFrame]:
        """Collect, and report what each plan node did (#439).

        The result, then one row per executed node in node order: `node`,
        `operator` (its `explain` label), `executor` ("pipeline" for
        steps run as thread-owned pipelines over morsels, "streaming" or
        "eager"), `algorithm` and `build_side` for joins, `input_rows`
        (read from the left or probe input), `build_rows` (the right input
        a join indexed), `output_rows`, `builds` (indexes built),
        `executions` (times the node ran), `busy_ms` (a streamed operation's
        time summed over its batches, across workers) and `wall_ms` (an
        eager node's wall time including its inputs; on a stream's last
        node, the whole stream's). Counts are observed, never estimated,
        and the result is the one `collect` returns.
        Engine selection follows `collect`. `pipeline` identifies the
        terminal node of each execution pipeline. `plan_id` is zero for
        the consumer plan and distinct for each shared producer; node IDs
        remain unique across those plans. `result_device`,
        `device_status` and `fallback_reason` describe observed execution;
        `gpu_launches` and `gpu_completed_launches` count submitted and
        synchronized kernels. Zero launches never establish GPU execution.
        Phase columns ending in `wall_ms` measure host elapsed time;
        `phase_timing_kind` is "host_wall" or "unavailable" (values -1).
        Device work includes submission, transfer and synchronization,
        rather than device-only kernel time. `query_id`, `execution_attempt`
        and `result_used` distinguish discarded attempts from the result.
        """
        comptime if SHARED_ENGINE:
            return linked[_ProfileEntry, "dataframe_native_profile"]()(
                self, optimize, streaming, batch_size, engine
            )
        else:
            return self._impl_profile(
                optimize=optimize,
                streaming=streaming,
                batch_size=batch_size,
                engine=engine,
            )

    def _impl_profile(
        self,
        *,
        optimize: Bool = True,
        streaming: Bool = True,
        batch_size: Int = 65536,
        engine: String = "auto",
    ) raises -> Tuple[DataFrame, DataFrame]:
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        var backend = _select_backend(engine)
        backend.require_available()
        if engine == "accel":
            return _profile_accel(
                self._with_accelerator_settings(optimize, streaming, batch_size)
            )
        var plan = self.copy()
        var report = self._plan._report.value().copy() if self._plan._report else ArcPointer(
            ExecutionReport()
        )
        plan._plan._report = report
        var result: DataFrame
        try:
            result = plan.collect(
                engine=engine,
                optimize=optimize,
                streaming=streaming,
                batch_size=batch_size,
            )
        except error:
            if not self._plan._report:
                trace_execution(report[].frame(), "failed")
            raise error^
        var measured = report[].frame()
        if not self._plan._report:
            trace_execution(measured)
        return (result^, measured^)

    def explain[
        B: AcceleratorBackend
    ](
        self,
        *,
        accelerator: B,
        engine: String = "accel",
        optimize: Bool = True,
        streaming: Bool = True,
        batch_size: Int = 65536,
    ) raises -> String:
        """Describe provider capability without submitting device work."""
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        _ = _select_backend(engine)
        if engine == "auto":
            return (
                _select_backend(engine).describe()
                + _device_placement_lines(
                    self._optimized() if optimize else self.copy(),
                    accelerator,
                    streaming,
                    optimize and batch_size == 65536,
                )
                + self.explain(
                    engine="cpu",
                    optimize=optimize,
                    streaming=streaming,
                    batch_size=batch_size,
                )
            )
        if engine != "accel":
            return self.explain(
                engine=engine,
                optimize=optimize,
                streaming=streaming,
                batch_size=batch_size,
            )
        return accelerator.describe(
            self._with_accelerator_settings(optimize, streaming, batch_size)
        )

    def explain(
        self,
        *,
        optimize: Bool = True,
        streaming: Bool = True,
        batch_size: Int = 65536,
        engine: String = "cpu",
        format: String = "plain",
    ) raises -> String:
        """The (optimized) plan, one operator per line, root first. With
        `engine="auto"` (what `collect` uses), an `ENGINE` line comes first,
        then where each pipeline runs and why.

        Streaming annotations show batch-capable operators, aggregate state
        and materialization boundaries. streaming=False omits annotations.
        Non-default engines prepend the backend decision. An unavailable
        backend can be explained without executing or probing a device;
        the operator lines still describe the logical/CPU plan.

        `format="plain"` indents each operator's inputs below it;
        `format="tree"` joins them to it with drawn lines instead.
        """
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        if format != "plain" and format != "tree":
            raise Error(
                'explain format must be "plain" or "tree", got "' + format + '"'
            )
        var backend = _select_backend(engine)
        if engine == "accel" and backend.available:
            return _describe_accel(
                self._with_accelerator_settings(optimize, streaming, batch_size)
            )
        var plan = self._optimized() if optimize else self.copy()
        if not optimize:
            plan_prepare_dataset_projections(plan._plan)
            plan_order_enums(plan._plan)
            plan_unique_as_aggregate(plan._plan)
            plan_lower_whole_input_filters(plan._plan)
            plan_lower_right_joins(plan._plan)
            plan_lower_join_where(plan._plan)
            plan_align_join_keys(plan._plan)
            plan_compute_elementwise_calls(plan._plan)
        plan_expand_selectors(plan._plan)
        var out = String()
        if engine != "cpu":
            out = backend.describe()
        if engine == "auto" and _automatic_handoff():
            out += plan._placement_lines()
        if engine == "auto":
            out += _device_placement_lines(
                plan,
                _RegisteredProvider(),
                streaming,
                optimize and batch_size == 65536,
            )
        if format == "tree":
            plan_describe_tree(
                plan._plan, len(plan._plan._nodes) - 1, "", "", out, streaming
            )
        else:
            plan._describe(len(plan._plan._nodes) - 1, 0, out, streaming)
        return out^

    # --- execution -----------------------------------------------------

    def fetch[
        B: AcceleratorBackend
    ](
        self, n: Int = 5, *, accelerator: B, engine: String = "accel"
    ) raises -> DataFrame:
        """Collect the first n rows using an explicit provider."""
        return self.head(n).collect(accelerator=accelerator, engine=engine)

    def fetch(self, n: Int = 5, *, engine: String = "auto") raises -> DataFrame:
        """Collect only the first n rows of the result."""
        return self.head(n).collect(engine=engine)

    def _collect(
        self,
        *,
        optimize: Bool,
        streaming: Bool,
        batch_size: Int,
        optimized: Bool = False,
    ) raises -> DataFrame:
        """With `optimized`, this plan is already `_optimized()` and only
        the passes after it run."""
        comptime if SHARED_ENGINE:
            return linked[_CollectEntry, "dataframe_native_collect"]()(
                self, optimize, streaming, batch_size, optimized
            )
        else:
            return self._impl_collect(
                optimize=optimize,
                streaming=streaming,
                batch_size=batch_size,
                optimized=optimized,
            )

    def _impl_collect(
        self,
        *,
        optimize: Bool,
        streaming: Bool,
        batch_size: Int,
        optimized: Bool = False,
    ) raises -> DataFrame:
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        if (
            getenv("DATAFRAME_EXECUTION_REPORT")
            and not self._plan._report
            and not self._plan._device_observation
        ):
            # One `dataframe-operator:` line per executed node on stderr,
            # the columns of `profile`'s report, for benchmark traces.
            var profiled = self.profile(
                optimize=optimize,
                streaming=streaming,
                batch_size=batch_size,
                engine="cpu",
            )
            var report = profiled[1].copy()
            for r in range(report.height()):
                var parts = List[String]()
                for name in report.columns():
                    var cell = report.item(r, name)
                    if cell.dtype() == DataType.INT64:
                        parts.append(String(cell.int64()))
                    elif cell.dtype() == DataType.FLOAT64:
                        parts.append(String(round(cell.float64(), 3)))
                    elif cell.dtype() == DataType.BOOL:
                        parts.append("true" if cell.bool() else "false")
                    else:
                        parts.append(cell.string())
                print(
                    "dataframe-operator:\t" + String("\t").join(parts),
                    file=stderr,
                )
            return profiled[0].copy()
        var plan = (
            self._optimized() if optimize and not optimized else self.copy()
        )
        if not optimize:
            plan_prepare_dataset_projections(plan._plan)
            plan_order_enums(plan._plan)
            plan_unique_as_aggregate(plan._plan)
            plan_lower_whole_input_filters(plan._plan)
            plan_lower_right_joins(plan._plan)
            plan_lower_join_where(plan._plan)
            plan_align_join_keys(plan._plan)
            plan_compute_elementwise_calls(plan._plan)
        var shared = List[QueryContext]()
        if optimize:
            shared = plan._share_subplans(streaming, batch_size)
            plan._order_joins(streaming, batch_size)
            plan._push_partial_aggregates()
        # Retain shared producers without colliding with the consumer's IDs.
        var report_base = plan._plan._report_node_base + len(plan._plan._nodes)
        for k in range(len(shared)):
            shared[k]._report = plan._plan._report
            shared[k]._report_node_base = report_base
            report_base += len(shared[k]._nodes)
        plan._plan._prefetched = Optional(ArcPointer(Dict[Int, DataFrame]()))
        plan._plan._prefetched_indexes = Optional(
            ArcPointer(Dict[Int, _ReadyIndex]())
        )
        return _run_query(
            plan._plan,
            shared,
            len(plan._plan._nodes) - 1,
            streaming,
            batch_size,
        )

    def collect_schema(self) raises -> Schema:
        """Output names and dtypes, computed without reading rows: every
        scan yields zero rows, then the plan runs as usual, so binding
        validates each expression exactly as collect would."""
        return self.schema()

    def schema(self) raises -> Schema:
        """Output names and dtypes, computed without reading rows; see
        collect_schema."""
        var plan = self._optimized()
        # User functions are not called: their results are empty values of
        # their declared types.
        plan_silence_functions(plan._plan)
        return plan._execute(len(plan._plan._nodes) - 1, True).schema()

    def columns(self) raises -> List[String]:
        """Output names, computed without reading rows; see collect_schema."""
        return self.schema().names()

    def lazy(self) -> Self:
        """This query, so code can call lazy() on a DataFrame or a LazyFrame."""
        return self.copy()

    def pipe[
        R: Copyable & Deinitable
    ](self, function: def(Self) raises thin -> R) raises -> R:
        """Call `function` on this query and return its result."""
        return function(self.copy())

    def _joins_below(self, index: Int) -> Bool:
        return plan_joins_below(self._plan, index=index)

    def _height_bound(self, index: Int) -> Int:
        return plan_height_bound(self._plan, index=index)

    def _keeps_column(self, index: Int, name: String) -> Bool:
        return plan_keeps_column(self._plan, index=index, name=name)

    def _input_name(self, index: Int, name: String) -> Optional[String]:
        return plan_input_name(self._plan, index=index, name=name)

    def _grouped_on(self, index: Int, key: String) -> Tuple[Int, String]:
        return plan_grouped_on(self._plan, index=index, key=key)

    def _key_source(self, index: Int, key: String) raises -> Optional[Series]:
        return plan_key_source(self._plan, index=index, key=key)

    def _ends_in_breaker(self, index: Int) -> Bool:
        return plan_ends_in_breaker(self._plan, index=index)

    def _stream_execute(
        self, index: Int, batch_size: Int
    ) raises -> Optional[DataFrame]:
        return plan_stream_execute(
            self._plan, index=index, batch_size=batch_size
        )

    def _execute(
        self,
        index: Int,
        empty: Bool,
        streaming: Bool = False,
        batch_size: Int = 65536,
    ) raises -> DataFrame:
        return plan_execute(
            self._plan,
            index=index,
            empty=empty,
            streaming=streaming,
            batch_size=batch_size,
        )

    def _join_frames(
        self,
        index: Int,
        var input: DataFrame,
        var right: DataFrame,
        empty: Bool,
    ) raises -> DataFrame:
        return plan_join_frames(self._plan, index, input^, right^, empty)

    def _both_inputs(
        self, index: Int, empty: Bool, streaming: Bool, batch_size: Int
    ) raises -> Tuple[DataFrame, DataFrame]:
        return plan_both_inputs(
            self._plan,
            index=index,
            empty=empty,
            streaming=streaming,
            batch_size=batch_size,
        )

    def _concat(
        self, index: Int, empty: Bool, streaming: Bool, batch_size: Int
    ) raises -> DataFrame:
        return plan_concat(
            self._plan,
            index=index,
            empty=empty,
            streaming=streaming,
            batch_size=batch_size,
        )

    def _execute_node(
        self,
        index: Int,
        empty: Bool,
        streaming: Bool,
        batch_size: Int,
    ) raises -> DataFrame:
        return plan_execute_node(
            self._plan,
            index=index,
            empty=empty,
            streaming=streaming,
            batch_size=batch_size,
        )

    def _optimized(self) raises -> Self:
        return _from_context(plan_optimized(self._plan))

    def _eliminate_common_subexpressions(mut self) raises:
        plan_eliminate_common_subexpressions(self._plan)

    def _fold_casts(mut self) raises:
        plan_fold_casts(self._plan)

    def _share_subplans(
        mut self, streaming: Bool, batch_size: Int
    ) raises -> List[QueryContext]:
        return plan_share_subplans(
            self._plan, streaming=streaming, batch_size=batch_size
        )

    def _cover(self, index: Int, mut covered: List[Bool]):
        plan_cover(self._plan, index, covered)

    def _node_hash(
        self, index: Int, classes: List[Int], canonical: List[Int]
    ) -> UInt64:
        return plan_node_hash(
            self._plan, index=index, classes=classes, canonical=canonical
        )

    def _canonical_slot(self, index: Int, canonical: List[Int]) -> Int:
        return plan_canonical_slot(self._plan, index=index, canonical=canonical)

    def _same_node(
        self, a: Int, b: Int, classes: List[Int], canonical: List[Int]
    ) -> Bool:
        return plan_same_node(
            self._plan, a=a, b=b, classes=classes, canonical=canonical
        )

    def _parents(self) -> List[Int]:
        return plan_parents(self._plan)

    def _columns_of(self, index: Int) raises -> List[String]:
        return plan_columns_of(self._plan, index=index)

    def _unique_as_aggregate(mut self) raises:
        plan_unique_as_aggregate(self._plan)

    def _repeats_a_scan(self) -> Bool:
        return plan_repeats_a_scan(self._plan)

    def _projection_visits(self) -> Tuple[List[Int], List[Int]]:
        return plan_projection_visits(self._plan)

    def _subplan_classes(
        self,
    ) -> Tuple[List[Int], List[Int]]:
        return plan_subplan_classes(self._plan)

    def _filter_shared_subplans(mut self) raises:
        plan_filter_shared_subplans(self._plan)

    def _order_joins(mut self, streaming: Bool, batch_size: Int) raises:
        plan_order_joins(self._plan, streaming=streaming, batch_size=batch_size)

    def _push_partial_aggregates(mut self) raises:
        plan_push_partial_aggregates(self._plan)

    def _filtered_table(self, index: Int) -> Bool:
        return plan_filtered_table(self._plan, index=index)

    def _provider_scan(
        self, index: Int, name: String
    ) raises -> Tuple[Int, String]:
        return plan_provider_scan(self._plan, index=index, name=name)

    def _has_kind(self, index: Int, kind: Int) -> Bool:
        return plan_has_kind(self._plan, index=index, kind=kind)

    def _filters_rows(self, index: Int) -> Bool:
        return plan_filters_rows(self._plan, index=index)

    def _has_join(self, index: Int) -> Bool:
        return plan_has_join(self._plan, index=index)

    def _largest_scan(self, index: Int) -> Int:
        return plan_largest_scan(self._plan, index=index)

    def _live_parents(self, root: Int) -> List[Int]:
        return plan_live_parents(self._plan, root=root)

    def _order_free_above(
        self, top: Int, parents: List[Int], through_joins: Bool = False
    ) -> Bool:
        return plan_order_free_above(
            self._plan, top=top, parents=parents, through_joins=through_joins
        )

    def _estimated_rows(self, index: Int) raises -> Int:
        return plan_estimated_rows(self._plan, index=index)

    def _graph_step(self, index: Int) -> Bool:
        return plan_graph_step(self._plan, index=index)

    def _collect_graph(
        self,
        index: Int,
        mut relations: List[Int],
        mut pairs: List[Tuple[String, String]],
        mut filters: List[Int],
    ):
        var joins = List[GraphJoin]()
        plan_collect_graph(self._plan, index, relations, pairs, filters, joins)

    def _cost_order_joins(
        mut self, root: Int, streaming: Bool, batch_size: Int
    ) raises -> Bool:
        return plan_cost_order_joins(
            self._plan, root=root, streaming=streaming, batch_size=batch_size
        )

    def _estimate(self, index: Int) raises -> Int:
        var stats = PlanStatistics()
        return plan_cardinality(self._plan, stats, index)

    def _distinct(self, index: Int, name: String) raises -> DistinctCount:
        var stats = PlanStatistics()
        return plan_distinct(self._plan, stats, index, name)

    def _spine_frame(self, index: Int) -> Optional[DataFrame]:
        return plan_spine_frame(self._plan, index=index)

    def _aggregated(self, index: Int) -> Bool:
        return plan_aggregated(self._plan, index=index)

    def _spine_rows(self, index: Int) -> Int:
        return plan_spine_rows(self._plan, index=index)

    def _compact_scan_slots(mut self):
        plan_compact_scan_slots(self._plan)

    def _remember_schemas(mut self) -> Bool:
        return plan_remember_schemas(self._plan)

    def _forget_schema(mut self, index: Int):
        plan_forget_schema(self._plan, index=index)

    def _push_predicates(mut self) raises:
        plan_push_predicates(self._plan)

    def _reorder(mut self, root: Int = -1):
        plan_reorder(self._plan, root=root)

    def _topological(self, root: Int = -1) -> List[Int]:
        return plan_topological(self._plan, root=root)

    def _push_slices(mut self) raises:
        plan_push_slices(self._plan)

    def _slice_over_ipc(self, index: Int) -> Bool:
        return plan_slice_over_ipc(self._plan, index=index)

    def _fuse_top_k(mut self):
        plan_fuse_top_k(self._plan)

    def _push_projections(mut self) raises:
        plan_push_projections(self._plan)

    def _align_union_inputs(
        mut self, unions: List[Int], columns: List[List[String]]
    ) raises -> Bool:
        return plan_align_union_inputs(
            self._plan, unions=unions, columns=columns
        )

    def _forget_schemas_above(mut self, index: Int, parents: List[Int]):
        plan_forget_schemas_above(self._plan, index=index, parents=parents)

    def _share_copy_schemas(mut self, copy_of: List[Int], head: Int):
        plan_share_copy_schemas(self._plan, copy_of=copy_of, head=head)

    def _prune_outputs(mut self, index: Int, wanted: List[String]):
        plan_prune_outputs(self._plan, index=index, wanted=wanted)

    def _join_input_columns(
        self, index: Int, wanted: List[String]
    ) raises -> Optional[List[List[String]]]:
        return plan_join_input_columns(self._plan, index=index, wanted=wanted)

    def _narrow_join_inputs(
        mut self,
        joins: List[Int],
        right_sides: List[Bool],
        columns: List[List[String]],
    ) raises -> Bool:
        return plan_narrow_join_inputs(
            self._plan, joins=joins, right_sides=right_sides, columns=columns
        )

    def _label(self, index: Int) -> String:
        return plan_label(self._plan, index=index)

    def _describe(
        self, index: Int, depth: Int, mut out: String, streaming: Bool = True
    ):
        plan_describe(self._plan, index, depth, out, streaming)


def _automatic_handoff() -> Bool:
    """Whether `engine="auto"` places handed-off nodes by measured cost:
    a provider is installed and a calibration is configured."""
    return _accel_installed() and Bool(calibration_path())


trait AcceleratorBackend(Copyable):
    """Optional execution provider; importing dataframe needs no GPU SDK."""

    def execute(self, plan: LazyFrame) raises -> Tuple[DataFrame, DataFrame]:
        ...

    def describe(self, plan: LazyFrame) -> String:
        ...

    def execute_profiled(
        self, plan: LazyFrame
    ) raises -> Tuple[DataFrame, DataFrame]:
        """Optional measured execution; providers may retain the base report."""
        return self.execute(plan)

    def devices(self) -> List[DeviceInfo]:
        """Devices this runtime runs pipelines on; none by default."""
        return List[DeviceInfo]()

    def transfer_model(self, device: Int) -> TransferModel:
        return TransferModel.unmeasured()

    def pipeline_supports(self, pipeline: LazyFrame, device: Int) -> Bool:
        return False

    def pipeline_estimate(
        self, pipeline: LazyFrame, device: Int, features: PipelineFeatures
    ) -> Float64:
        return Float64(-1)

    def pipeline_costs(
        self, pipeline: LazyFrame, device: Int, features: PipelineFeatures
    ) -> Tuple[Float64, Float64]:
        """Matched CPU/device costs; -1 CPU keeps the generic calibration."""
        return (Float64(-1), self.pipeline_estimate(pipeline, device, features))

    def supports_retained_reduction(
        self, pipeline: LazyFrame, device: Int
    ) -> Bool:
        """Whether this backend accepts a whole streaming producer and reducer."""
        return False

    def run_pipeline(
        self, pipeline: LazyFrame, device: Int
    ) raises -> DataFrame:
        raise Error("provider does not run pipelines")


def _group_edge_name(mut names: List[String], stem: String) -> String:
    var name = stem.copy()
    while name in names:
        name += "_"
    names.append(name.copy())
    return name^


def _asof_right_renames(
    right_columns: List[String],
    by: List[String],
    by_left: List[String],
    by_right: List[String],
    suffix: String,
) raises -> Dict[String, String]:
    """The renames that let `join_asof(by_left=, by_right=)` run as a join
    on `by=by_left`: each right group column takes its left name, and a
    right column that already has one of those names (and is not itself a
    group column) takes `suffix`, as it would beside the left's column."""
    if len(by) > 0:
        raise Error("join_asof: use by or by_left/by_right, not both")
    if len(by_left) != len(by_right):
        raise Error("join_asof: by_left and by_right need the same length")
    var renames = Dict[String, String]()
    for name in right_columns:
        if name in by_left and name not in by_right:
            renames[name] = name + suffix
    for k in range(len(by_left)):
        if by_right[k] != by_left[k]:
            renames[by_right[k]] = by_left[k]
    return renames^


def _unused_name(stem: String, names: List[String]) -> String:
    """`stem`, lengthened with underscores until no name in `names` has it:
    a column a rewrite adds and drops again."""
    var name = stem.copy()
    while name in names:
        name += "_"
    return name^


@fieldwise_init
struct _RegisteredProvider(AcceleratorBackend):
    """The provider chosen at build time (`_accel_provider`), seen through
    the same trait as an explicit runtime, so placement has one path."""

    def execute(self, plan: LazyFrame) raises -> Tuple[DataFrame, DataFrame]:
        return _execute_accel(plan)

    def describe(self, plan: LazyFrame) -> String:
        return _describe_accel(plan)

    def devices(self) -> List[DeviceInfo]:
        return _accel_devices()

    def transfer_model(self, device: Int) -> TransferModel:
        return _accel_transfer_model(device)

    def pipeline_supports(self, pipeline: LazyFrame, device: Int) -> Bool:
        return _accel_pipeline_supports(pipeline, device)

    def pipeline_estimate(
        self, pipeline: LazyFrame, device: Int, features: PipelineFeatures
    ) -> Float64:
        return _accel_pipeline_estimate(pipeline, device, features)

    def pipeline_costs(
        self, pipeline: LazyFrame, device: Int, features: PipelineFeatures
    ) -> Tuple[Float64, Float64]:
        return _accel_pipeline_costs(pipeline, device, features)

    def supports_retained_reduction(
        self, pipeline: LazyFrame, device: Int
    ) -> Bool:
        return _accel_pipeline_supports(pipeline, device)

    def run_pipeline(
        self, pipeline: LazyFrame, device: Int
    ) raises -> DataFrame:
        return _accel_run_pipeline(pipeline, device)


def _ms(ns: Float64) -> String:
    return String(round(ns / 1e6, 3)) + " ms"


def _device_label(device: DeviceInfo) -> String:
    return device.backend + ":" + String(device.ordinal)


@fieldwise_init
struct _DevicePlacement(Movable):
    """A plan's placement units, the numbers they were placed from, and the
    placement, for `explain` and `collect`."""

    var devices: List[DeviceInfo]
    var units: List[PlacementPipeline]
    var problem: PlacementProblem
    var placement: Placement
    var supported: List[List[Bool]]
    var compare_cpu_modes: Bool
    var materialized_cpu: Bool
    var priced_resident: Bool


def _price_unit[
    B: AcceleratorBackend
](
    backend: B,
    region: LazyFrame,
    devices: List[DeviceInfo],
    supported: List[Bool],
    var features: PipelineFeatures,
    compare_cpu_modes: Bool,
    streaming: Bool,
    pipeline_key: String,
    mut run_ns: List[Float64],
) -> Bool:
    """Price a unit against every supported device and keep the CPU executor
    associated with the lowest matched CPU cost."""
    var matched_cpu = Float64(-1)
    var materialized = False
    var fallback_materialized = False
    for d in range(len(devices)):
        if not supported[d]:
            continue
        if compare_cpu_modes:
            features.cpu_executor = ArcPointer(
                CPUExecutorChoice(streaming, False, pipeline_key)
            )
        var costs = backend.pipeline_costs(region, devices[d].ordinal, features)
        run_ns[d + 1] = costs[1] if isfinite(costs[1]) and costs[
            1
        ] >= 0 else Float64(-1)
        if (
            isfinite(costs[0])
            and costs[0] >= 0
            and (matched_cpu < 0 or costs[0] < matched_cpu)
        ):
            matched_cpu = costs[0]
            materialized = (
                Bool(features.cpu_executor)
                and features.cpu_executor.value()[].materialized
            )
        elif costs[0] < 0 and costs[1] < 0 and features.cpu_executor:
            fallback_materialized |= (
                features.cpu_executor.value()[].materialized
            )
    if matched_cpu >= 0:
        run_ns[_PLACE_CPU] = matched_cpu
        return materialized
    return fallback_materialized


def _retained_reduction_placement[
    B: AcceleratorBackend
](
    plan: LazyFrame,
    backend: B,
    devices: List[DeviceInfo],
    explain: Bool,
    materialized_cpu: Bool,
) raises -> Optional[_DevicePlacement]:
    """The regular units stayed on CPU. Compare a measured complete streaming
    alternative including the producer, before any of those units has run."""
    from dataframe.devices import RETAINED_REDUCTION

    ref nodes = plan._plan._nodes
    if (
        len(nodes) < 3
        or nodes[len(nodes) - 1].kind not in [SELECT, AGG]
        or not len(plan._plan._frames)
        or nodes[0].kind != SCAN_FRAME
    ):
        return None
    var probe = plan_resident_probe(plan._plan, require_selection=True)
    var rows = probe[1]
    if rows < 0:
        return None
    var probe_slot = -1
    if len(devices) == 1 and not (
        explain or materialized_cpu or plan._plan._report
    ):
        probe_slot = plan._plan._nodes[probe[0]].source_slot()
    var offered = plan.copy()
    offered._plan._report = None
    offered._plan._retained_reduction = ArcPointer(
        RetainedReduction(String(), probe_slot)
    )
    var support = List[Bool]()
    for device in devices:
        support.append(
            backend.supports_retained_reduction(offered, device.ordinal)
        )
    if True not in support:
        return None
    var bytes = 0
    for i in range(len(offered._plan._frames)):
        ref frame = offered._plan._frames[i]
        bytes += _frame_bytes(frame)
    var features = PipelineFeatures(rows, bytes, 1, -1, -1, not explain)
    var problem = PlacementProblem(1, len(devices) + 1)
    var materialized = _price_unit(
        backend,
        offered,
        devices,
        support,
        features.copy(),
        True,
        True,
        RETAINED_REDUCTION,
        problem.run_ns[0],
    )
    if problem.run_ns[0][_PLACE_CPU] < 0:
        return None
    problem.source_bytes[0] = bytes
    problem.output_bytes[0] = _frame_bytes(
        offered._plan._execute(len(offered._plan._nodes) - 1, True)
    )
    # Source rows need not bound join matches. Leave working bytes unknown so
    # a device with a finite placement budget declines this alternative.
    for d in range(len(devices)):
        var model = backend.transfer_model(devices[d].ordinal)
        problem.transfers[d + 1] = model.copy()
        problem.budgets[d + 1] = devices[d].budget_bytes
        problem.startup_ns[d + 1] = model.startup_ns
    var choice = solve_placement(problem)
    if (
        choice.devices[0] == _PLACE_CPU
        and materialized == materialized_cpu
        and not (explain or plan._plan._report)
    ):
        # Pricing left both the location and the CPU executor unchanged.
        return None
    var top = len(offered._plan._nodes) - 1
    var unit = PlacementPipeline(
        top,
        top,
        List[Int](),
        probe[0],
        probe[0],
        List[Int](),
        offered._plan.copy(),
        RETAINED_REDUCTION,
        features^,
        problem.output_bytes[0],
        bytes,
        -1,
    )
    return _DevicePlacement(
        devices.copy(),
        [unit^],
        problem^,
        choice^,
        [support^],
        True,
        materialized,
        True,
    )


def _solve_devices[
    B: AcceleratorBackend
](
    plan: LazyFrame,
    backend: B,
    var devices: List[DeviceInfo],
    estimate_all: Bool = False,
    *,
    streaming: Bool = True,
    calibrated_settings: Bool = True,
    layout: Optional[ArcPointer[_ResidentLayout]] = None,
) raises -> _DevicePlacement:
    """Cut the plan into units, ask each device which it runs, and estimate
    rows and bytes only for those units and the units below them, whose
    output they read. A unit only the CPU runs costs the same wherever its
    neighbours run, so its estimate (which may sample filters) cannot change
    the placement; `estimate_all` estimates every unit, as `explain` does."""
    # Each unit reads its input's schema and every unit above reads it
    # again; remembered, each node's schema is derived once. Cutting and
    # estimating change no node.
    var context = plan._plan.copy()
    context._report = None
    _ = plan_remember_schemas(context)
    var units = plan_pipeline_cuts(context)
    # Capture measures a complete, optimized query over a resident frame
    # using the default batch size. Keep all other CPU plans as requested.
    var compare_cpu_modes = (
        calibrated_settings
        and len(units) == 1
        and units[0].source >= 0
        and context._nodes[units[0].source].kind == SCAN_FRAME
    )
    var materialized_cpu = False
    var count = len(devices) + 1
    var problem = PlacementProblem(len(units), count)
    var cpu_costs = load_costs("cpu")
    # A device is compared only against a measured CPU cost.
    var supported = List[List[Bool]]()
    var wanted = List[Bool](length=len(units), fill=estimate_all)
    for p in range(len(units)):
        var row = List[Bool](length=len(devices), fill=False)
        if units[p].key in cpu_costs:
            var region = _from_context(units[p].region.copy())
            for d in range(len(devices)):
                row[d] = backend.pipeline_supports(region, devices[d].ordinal)
                wanted[p] = wanted[p] or row[d]
        supported.append(row^)
    # Children come before parents, so walking back marks every unit below
    # a marked one.
    for p in range(len(units) - 1, -1, -1):
        if wanted[p]:
            for c in units[p].children:
                wanted[c] = True
    plan_pipeline_estimates(context, units, wanted)
    var priced_resident = compare_cpu_modes and True in supported[0]
    for d in range(len(devices)):
        var model = backend.transfer_model(devices[d].ordinal)
        problem.transfers[d + 1] = model.copy()
        problem.budgets[d + 1] = devices[d].budget_bytes
        problem.startup_ns[d + 1] = model.startup_ns
    for p in range(len(units)):
        ref unit = units[p]
        problem.children[p] = unit.children.copy()
        problem.output_bytes[p] = unit.output_bytes
        problem.source_bytes[p] = unit.source_bytes
        problem.working_bytes[p] = unit.working_bytes
        var rows = unit.features.input_rows
        var cpu = cpu_costs.get(unit.key)
        if cpu and rows >= 0 and not priced_resident:
            problem.run_ns[p][
                _PLACE_CPU
            ] = cpu.value().fixed_ns + cpu.value().row_ns * Float64(rows)
            var features = unit.features.copy()
            features.collect_request = not estimate_all
            materialized_cpu = _price_unit(
                backend,
                _from_context(unit.region.copy()),
                devices,
                supported[p],
                features^,
                compare_cpu_modes,
                streaming,
                unit.key,
                problem.run_ns[p],
            )
    var placement: Placement
    if priced_resident:
        # This is the full pipeline over its existing input. Its retained bytes
        # and residence are already known, and no child can replace the frame.
        # Give the provider those exact facts on its one request to price it.
        placement = _decide_at_start(
            backend,
            devices,
            problem,
            units[0],
            0,
            units[0].region,
            cpu_costs,
            compare_cpu_modes,
            streaming,
            materialized_cpu,
            collect_request=not estimate_all,
            known_support=supported[0],
            layout=layout,
        )
    else:
        placement = solve_placement(problem)
    from dataframe.devices import RETAINED_REDUCTION

    if streaming and calibrated_settings and RETAINED_REDUCTION in cpu_costs:
        var all_cpu = True
        for chosen in placement.devices:
            all_cpu &= chosen == _PLACE_CPU
        if all_cpu:
            var retained = _retained_reduction_placement(
                plan, backend, devices, estimate_all, materialized_cpu
            )
            if retained:
                return retained.take()
    return _DevicePlacement(
        devices^,
        units^,
        problem^,
        placement^,
        supported^,
        compare_cpu_modes,
        materialized_cpu,
        priced_resident,
    )


def _device_placement_lines[
    B: AcceleratorBackend
](
    plan: LazyFrame, backend: B, streaming: Bool, calibrated_settings: Bool
) raises -> String:
    """`DEVICES`, one `PIPELINE` line per placement unit and a `PLACEMENT`
    summary: where each unit runs under `engine="auto"` and why. Nothing
    when the backend reports no devices."""
    var found = backend.devices()
    if len(found) == 0:
        return String()
    var solved = _solve_devices(
        plan,
        backend,
        found^,
        estimate_all=True,
        streaming=streaming,
        calibrated_settings=calibrated_settings,
    )
    ref devices = solved.devices
    ref units = solved.units
    ref problem = solved.problem
    ref placement = solved.placement
    var count = len(devices) + 1
    var names = List[String]()
    names.append("cpu")
    var out = String("DEVICES cpu")
    for device in devices:
        names.append(_device_label(device))
        out += (
            ", "
            + _device_label(device)
            + " "
            + device.name
            + (
                " (unified)" if device.memory
                == MEMORY_UNIFIED else " (discrete)"
            )
        )
    out += "\n"
    for p in range(len(units)):
        ref unit = units[p]
        out += (
            "PIPELINE "
            + String(p)
            + " "
            + unit.key
            + ": rows "
            + String(unit.features.input_rows)
        )
        for d in range(count):
            var cost = problem.run_ns[p][d]
            out += "; " + names[d] + " "
            if cost >= 0:
                out += _ms(cost)
            elif d == _PLACE_CPU:
                out += "not measured"
            else:
                out += "not compared"
        out += "; on " + names[placement.devices[p]]
        if placement.devices[p] == _PLACE_CPU and solved.materialized_cpu:
            out += " (materialized)"
        out += "\n"
    out += (
        "PLACEMENT estimated "
        + _ms(placement.total_ns)
        + "; all cpu "
        + _ms(placement.cpu_ns)
        + "\n"
    )
    return out^


def _frame_location(frame: DataFrame, labels: List[String]) -> Int:
    """The device holding every column of `frame`, or the CPU."""
    if frame.width() == 0:
        return _PLACE_CPU
    var first = frame._columns[0]._residence()
    for column in frame._columns:
        if column._residence() != first:
            return _PLACE_CPU
    for d in range(1, len(labels)):
        if labels[d] == first:
            return d
    return _PLACE_CPU


def _decide_at_start[
    B: AcceleratorBackend
](
    backend: B,
    devices: List[DeviceInfo],
    mut problem: PlacementProblem,
    unit: PlacementPipeline,
    p: Int,
    region: QueryContext,
    cpu_costs: Dict[String, LinearCost],
    compare_cpu_modes: Bool,
    streaming: Bool,
    mut materialized_cpu: Bool,
    *,
    collect_request: Bool = False,
    known_support: List[Bool] = List[Bool](),
    layout: Optional[ArcPointer[_ResidentLayout]] = None,
) raises -> Placement:
    """Place the remaining plan with the current unit's known inputs. Any
    children have run, so their costs are spent and their results are sources."""
    materialized_cpu = False
    var labels = List[String]()
    labels.append("cpu")
    for device in devices:
        labels.append(_device_label(device))
    ref input = region._frames[0]
    var rows = input.height()
    var bytes = _frame_bytes(input)
    var location = _frame_location(input, labels)
    var build_rows = -1
    if len(region._frames) > 1:
        ref build = region._frames[1]
        build_rows = build.height()
        bytes += _frame_bytes(build)
        if _frame_location(build, labels) != location:
            location = _PLACE_CPU
    var output_rows = unit.features.output_rows
    # A join can grow its input; every other unit is bounded by it.
    if output_rows >= 0 and not unit.key.startswith("pipeline:join"):
        output_rows = min(output_rows, rows)
    var features = PipelineFeatures(
        rows,
        bytes,
        output_rows,
        unit.features.groups,
        build_rows,
        collect_request,
    )
    problem.children[p] = List[Int]()
    problem.source_bytes[p] = bytes
    problem.source_device[p] = location
    if problem.output_bytes[p] >= 0 and unit.features.output_rows > 0:
        problem.output_bytes[p] = (
            problem.output_bytes[p] // unit.features.output_rows
        ) * max(output_rows, 0)
    problem.working_bytes[p] = (
        bytes + problem.output_bytes[p] if problem.output_bytes[p] >= 0 else -1
    )
    for d in range(problem.devices()):
        problem.run_ns[p][d] = -1
    var cpu = cpu_costs.get(unit.key)
    if cpu:
        problem.run_ns[p][
            _PLACE_CPU
        ] = cpu.value().fixed_ns + cpu.value().row_ns * Float64(rows)
        var lazy = _from_context(region.copy(), layout)
        var supported = known_support.copy()
        if not supported:
            for device in devices:
                supported.append(
                    backend.pipeline_supports(lazy, device.ordinal)
                )
        materialized_cpu = _price_unit(
            backend,
            lazy,
            devices,
            supported,
            features^,
            compare_cpu_modes,
            streaming,
            unit.key,
            problem.run_ns[p],
        )
    return solve_placement(problem)


def _frame_to_host(frame: DataFrame) raises:
    for column in frame._columns:
        column._copy_to_host()


def _collect_placed[
    B: AcceleratorBackend
](
    query: LazyFrame,
    backend: B,
    optimize: Bool,
    mut streaming: Bool,
    batch_size: Int,
    mut optimized: Optional[LazyFrame],
    *,
    registered_provider: Bool = False,
) raises -> Optional[DataFrame]:
    """Collect with the units placement puts on a device run there; None
    when the backend reports no devices or every unit stays on the CPU. In
    the second case `optimized` holds the plan it optimized, for the CPU
    collect to run without optimizing again.

    Units run children first. A device unit runs through `run_pipeline` on
    its inputs, and its result, which may stay in device memory, replaces
    its top node, so the rest of the plan reads it as a frame. A result a
    CPU unit or the caller reads is copied to the host here, where a
    failed copy raises. The CPU executor then runs what remains. Errors
    from a device propagate; nothing reruns on the CPU."""
    # The calibration is read once per process; asking for devices may
    # query a driver, so it comes second.
    var costs = _calibration()
    if not costs or not (
        costs.value()[].ordinary_pipelines or costs.value()[].retained_reduction
    ):
        if query._plan._report:
            query._plan._report.value()[].default_reason = "missing_calibration"
        return None
    var found = backend.devices()
    if len(found) == 0:
        if query._plan._report:
            query._plan._report.value()[].default_reason = (
                "no_accelerator_available"
            )
        return None
    var plan = query._optimized() if optimize else query.copy()
    if not optimize:
        plan_order_enums(plan._plan)
        plan_unique_as_aggregate(plan._plan)
        plan_lower_whole_input_filters(plan._plan)
        plan_lower_right_joins(plan._plan)
        plan_lower_join_where(plan._plan)
        plan_align_join_keys(plan._plan)
        plan_compute_elementwise_calls(plan._plan)
    var layout = Optional[ArcPointer[_ResidentLayout]]()
    var calibrated_settings = optimize and batch_size == 65536
    var solved: _DevicePlacement
    if not costs.value()[].ordinary_pipelines and not query._plan._report:
        # Without a measured ordinary pipeline, all ordinary units must keep
        # the requested CPU executor. Price the complete retained alternative
        # directly against the current source, device costs and startup.
        if not (streaming and calibrated_settings):
            optimized = plan^
            return None
        var retained = _retained_reduction_placement(
            plan, backend, found, False, False
        )
        if not retained:
            optimized = plan^
            return None
        solved = retained.take()
    else:
        if calibrated_settings:
            layout = query._resident_layout(False)
        solved = _solve_devices(
            plan,
            backend,
            found^,
            streaming=streaming,
            calibrated_settings=calibrated_settings,
            layout=layout,
        )
    if not solved.priced_resident:
        layout = None
    var chosen = solved.placement.devices.copy()
    var any_device = False
    for d in chosen:
        any_device |= d != _PLACE_CPU
    for p in range(len(solved.units)):
        if chosen[p] != _PLACE_CPU:
            continue
        var observed = plan_observe(plan._plan, solved.units[p].top)
        if observed:
            var supported = False
            var measured = False
            var allowed = False
            for d in range(len(solved.devices)):
                supported |= solved.supported[p][d]
                measured |= solved.problem.run_ns[p][d + 1] >= 0
                allowed |= solved.problem.allowed(p, d + 1)
            var reason = String("cost_model_prefers_cpu")
            if solved.problem.run_ns[p][_PLACE_CPU] < 0:
                reason = "missing_cpu_calibration"
            elif not supported:
                reason = "unsupported_operator_or_dtype"
            elif not measured:
                reason = "unmeasured_device_cost_or_layout"
            elif not allowed:
                reason = "device_memory_budget"
            observed.value()[].cpu(reason)
    if not any_device:
        # The execution report profiles the plan from the start.
        streaming = streaming and not solved.materialized_cpu
        optimized = plan^
        return None
    ref units = solved.units
    var problem = solved.problem.copy()
    var cpu_costs = Dict[
        String, LinearCost
    ]() if solved.priced_resident else load_costs("cpu")
    var labels = List[String]()
    labels.append("cpu")
    for device in solved.devices:
        labels.append(_device_label(device))
    var parent = List[Int](length=len(units), fill=-1)
    for p in range(len(units)):
        for c in units[p].children:
            parent[c] = p
    var context = plan._plan.copy()
    if registered_provider:
        context.prepare_default_device_memory_limit()
    var crew = Crew.start()
    try:
        for p in range(len(units)):
            var device = chosen[p]
            if device == _PLACE_CPU:
                continue
            var region = (
                units[p]
                .region.copy() if units[p]
                .region._retained_reduction else plan_unit_region(
                    context, units[p]
                )
            )
            var input_rows = (
                units[p]
                .features.input_rows if region._retained_reduction else region._frames[
                    0
                ]
                .height()
            )
            var observed = plan_observe(context, units[p].top)
            region._device_memory_limit = context._device_memory_limit
            region._default_device_memory_limit = (
                context._default_device_memory_limit
            )
            region._device_observation = observed
            # Its inputs have run: decide again from exact rows, bytes and
            # where they live, with finished units' costs spent and
            # started devices' start-up paid.
            var planned = device
            if not solved.priced_resident:
                var revised = _decide_at_start(
                    backend,
                    solved.devices,
                    problem,
                    units[p],
                    p,
                    region,
                    cpu_costs,
                    solved.compare_cpu_modes,
                    streaming,
                    solved.materialized_cpu,
                )
                for q in range(p, len(units)):
                    chosen[q] = revised.devices[q]
                device = chosen[p]
            if getenv("DATAFRAME_TRACE_PATHS"):
                print(
                    "dataframe-placement:",
                    units[p].key,
                    "rows",
                    input_rows,
                    "planned",
                    labels[planned],
                    "at start",
                    labels[device],
                    file=stderr,
                )
            if device == _PLACE_CPU:
                streaming = streaming and not solved.materialized_cpu
                if observed:
                    observed.value()[].cpu("placement_changed_after_input")
                # The CPU runs it with the rest, on the inputs computed
                # here, copied to the host now so a failed copy raises.
                _frame_to_host(region._frames[0])
                plan_substitute_node(
                    context, units[p].input, region._frames[0].copy()
                )
                if len(region._frames) > 1:
                    _frame_to_host(region._frames[1])
                    plan_substitute_node(
                        context,
                        context._nodes[units[p].sink].right,
                        region._frames[1].copy(),
                    )
                continue
            # An attempted region that declines its resource reservation may
            # discard its context. Keep the startup price for the next unit.
            if (
                not observed
                and registered_provider
                and solved.problem.startup_ns[device] > 0
            ):
                observed = ArcPointer(DeviceObservation())
                region._device_observation = observed
            if observed:
                observed.value()[].begin()
            var algorithm = String(
                "placed retained selections"
            ) if region._retained_reduction else String("placed accelerator")
            var began = Int(perf_counter_ns())
            var result: DataFrame
            try:
                result = backend.run_pipeline(
                    _from_context(region.copy(), layout),
                    solved.devices[device - 1].ordinal,
                )
            except error:
                if observed:
                    observed.value()[].failed(String(error))
                plan_record(
                    context,
                    units[p].top,
                    "accel",
                    input_rows,
                    0,
                    algorithm=algorithm,
                    wall_ns=Int(perf_counter_ns()) - began,
                )
                raise error^
            var executor = String("accel")
            problem.startup_ns[device] = 0
            if observed:
                observed.value()[].complete()
                if observed.value()[].reason == DEVICE_MEMORY_BUDGET_REASON:
                    executor = "eager"
                    algorithm = "placed cpu (device memory budget)"
                    problem.startup_ns[device] = solved.problem.startup_ns[
                        device
                    ]
            plan_record(
                context,
                units[p].top,
                executor,
                input_rows,
                result.height(),
                algorithm=algorithm,
                wall_ns=Int(perf_counter_ns()) - began,
            )
            context._reported_materializations.append(units[p].top)
            var consumer = chosen[parent[p]] if parent[p] >= 0 else _PLACE_CPU
            if consumer != device:
                _frame_to_host(result)
            plan_substitute(context, units[p], result^)
        var result = _from_context(context^)._collect(
            optimize=False, streaming=streaming, batch_size=batch_size
        )
        crew.release()
        return result^
    except e:
        crew.release()
        raise e^


@fieldwise_init
struct LazyGroupBy(Copyable):
    """A pending lazy grouping; finish it with agg, len or a reduction of
    every other column such as sum."""

    var _frame: LazyFrame
    var _keys: List[String]
    var _maintain_order: Bool
    # A group_by on expressions: its keys, parallel to `_keys` (their
    # output names); empty when every key is a column under its own name.
    var _key_exprs: List[Expr]

    def head(self, n: Int = 5) raises -> LazyFrame:
        """First n rows of each group, retaining the original column schema."""
        return self._edge_rows(n, False)

    def tail(self, n: Int = 5) raises -> LazyFrame:
        """Last n rows of each group, retaining the original column schema."""
        return self._edge_rows(n, True)

    def _edge_rows(self, n: Int, tail: Bool) raises -> LazyFrame:
        if n < 0:
            raise Error("GroupBy.head/tail count must be nonnegative")
        var names = self._frame._input_schema().columns()
        var original = names.copy()
        var row = _group_edge_name(names, "__group_edge_row")
        var first = _group_edge_name(names, "__group_edge_first")
        var count = _group_edge_name(names, "__group_edge_count")
        var frame = self._frame.with_row_index(row)
        var partitions = self._keys.copy()
        if len(self._key_exprs) > 0:
            partitions = List[String]()
            var computed = List[Expr]()
            for key in self._key_exprs:
                if _bare_column(key):
                    partitions.append(key._name)
                else:
                    var name = _group_edge_name(names, "__group_edge_key")
                    computed.append(key.alias(name))
                    partitions.append(name)
            frame = frame.with_columns(computed)
        if len(partitions) == 0:
            raise Error("GroupBy.head/tail requires grouping keys")
        # The non-null row index counts every row, including null payloads.
        # Group-first order matches eager first-occurrence grouping; the
        # row index restores input order within each selected group.
        return (
            frame.with_columns(
                [
                    col(row).first().over(partitions).alias(first),
                    col(row).cum_count(tail).over(partitions).alias(count),
                ]
            )
            .filter(col(count) <= n)
            .sort([first, row])
            .select(original)
        )

    def map_groups(self, function: FrameFunction) raises -> LazyFrame:
        """`map_groups` whose results have the input's columns."""
        return self._map_groups(function, None)

    def map_groups(
        self, function: FrameFunction, schema: Schema
    ) raises -> LazyFrame:
        """Call a Mojo function on each group's rows: `def(DataFrame)
        raises -> DataFrame`, the results stacked in order of the groups'
        first rows.

        Each call sees the group's rows of every column, keys included, in
        input order. `schema` declares the result's columns, as for
        `LazyFrame.map_batches`; without one they are assumed to be the
        input's. Every result must have the same columns. Groups are called
        one at a time, possibly on a worker thread.
        """
        return self._map_groups(function, schema_type(schema))

    def _map_groups(
        self, function: FrameFunction, schema: Optional[DataType]
    ) -> LazyFrame:
        var keys = List[Expr]()
        if len(self._key_exprs) > 0:
            for key in self._key_exprs:
                keys.append(key.copy())
        else:
            for name in self._keys:
                keys.append(col(name))
        return self._frame._push(
            _map_frame_node(frame_address(function), keys, schema, True)
        )

    def _grouped(
        self, reads: List[String], every_column: Bool
    ) -> Tuple[LazyFrame, List[String], Bool]:
        """The input with computed keys added as columns, the names to
        group by, and whether some key has a placeholder name.

        Computed keys become a with_columns below the group_by. A key
        named like a column the
        aggregations read (`reads`, or any column when `every_column`)
        would hide that column from them, so it is computed under a
        placeholder name and renamed after."""
        if len(self._key_exprs) == 0:
            return (self._frame.copy(), self._keys.copy(), False)
        var computed = List[Expr]()
        var grouped = List[String](capacity=len(self._keys))
        var hidden = False
        for k in range(len(self._key_exprs)):
            ref key = self._key_exprs[k]
            var name = self._keys[k]
            if _bare_column(key):
                grouped.append(name)
            elif every_column or name in reads:
                var placeholder = "__group_key_" + String(k)
                computed.append(key.alias(placeholder))
                grouped.append(placeholder)
                hidden = True
            else:
                computed.append(key.copy())
                grouped.append(name)
        return (self._frame.with_columns(computed), grouped^, hidden)

    def agg(self, exprs: List[Expr]) -> LazyFrame:
        """One row per group: the keys, then the aggregations; see
        GroupBy.agg."""
        var reads = List[String]()
        var every_column = False
        for e in exprs:
            var r = _references(e)
            if r:
                reads += r.value().copy()
            else:
                every_column = True
        var grouped = self._grouped(reads, every_column)
        var prepared = List[Expr](capacity=len(exprs))
        for expression in exprs:
            if group_sequence_rows(expression):
                prepared.append(expression.implode())
            elif len(grouped[1]) > 0:
                prepared.append(count_rows_by(expression, grouped[1][0]))
            else:
                prepared.append(expression.copy())
        var plan = grouped[0]._push(
            _aggregate_node(
                exprs=prepared,
                keys=grouped[1],
                maintain_order=self._maintain_order,
            )
        )
        if not grouped[2]:
            return plan^
        var outputs = List[Expr](capacity=len(self._keys) + 1)
        for k in range(len(self._keys)):
            outputs.append(col(grouped[1][k]).alias(self._keys[k]))
        outputs.append(exclude(grouped[1]))
        return plan.select_exprs(outputs)

    def agg(self, expr: Expr) -> LazyFrame:
        return self.agg([expr.copy()])

    def agg(self, *exprs: Expr) -> LazyFrame:
        """`agg` with the aggregations as separate arguments."""
        return self.agg(variadic_exprs(exprs))

    def len(self, name: String = "len") -> LazyFrame:
        """Rows per group as Int64, rows with nulls included; see
        GroupBy.len."""
        var grouped = self._grouped(List[String](), False)
        return grouped[0]._push(
            _aggregate_node(
                exprs=[col(grouped[1][0]).len().alias(name)],
                keys=grouped[1],
                maintain_order=self._maintain_order,
            )
        )

    def _each(
        self,
        reduction: String,
        quantile: Float64 = 0.5,
        interpolation: String = "nearest",
    ) raises -> LazyFrame:
        """Apply `reduction` to every non-key column. Resolve the columns
        from the input schema."""
        var columns = self._frame._input_schema().columns()
        var exprs = List[Expr]()
        for name in columns:
            if name not in self._keys:
                exprs.append(
                    _reduce_column(name, reduction, quantile, interpolation)
                )
        return self.agg(exprs)

    def sum(self) raises -> LazyFrame:
        """Each other column's sum per group; see GroupBy.sum."""
        return self._each("sum")

    def mean(self) raises -> LazyFrame:
        """Each other column's mean per group; see GroupBy.mean."""
        return self._each("mean")

    def min(self) raises -> LazyFrame:
        """Each other column's minimum per group; see GroupBy.min."""
        return self._each("min")

    def max(self) raises -> LazyFrame:
        """Each other column's maximum per group; see GroupBy.max."""
        return self._each("max")

    def median(self) raises -> LazyFrame:
        """Each other column's median per group; see GroupBy.median."""
        return self._each("median")

    def first(self) raises -> LazyFrame:
        """Each other column's first value per group; see GroupBy.first."""
        return self._each("first")

    def last(self) raises -> LazyFrame:
        """Each other column's last value per group; see GroupBy.last."""
        return self._each("last")

    def n_unique(self) raises -> LazyFrame:
        """Each other column's distinct values per group; see
        GroupBy.n_unique."""
        return self._each("n_unique")

    def quantile(
        self, quantile: Float64, interpolation: String = "nearest"
    ) raises -> LazyFrame:
        """Each other column's quantile per group; see GroupBy.quantile."""
        return self._each("quantile", quantile, interpolation)


@fieldwise_init
struct LazyGroupingSets(Copyable):
    """A pending `group_by_rollup`, `group_by_cube` or
    `group_by_grouping_sets`; finish it with agg."""

    var _frame: LazyFrame
    var _sets: List[List[String]]

    def agg(self, exprs: List[Expr]) raises -> LazyFrame:
        """The rows of every grouping set, in set order: the keys (every
        key any set names, in order of first appearance), then the
        aggregations. A key a set does not group by is null in that set's
        rows, and `grouping` / `grouping_id` in `exprs` tell those subtotal
        nulls from null key values. Within a set the aggregations act as in
        `group_by(set).agg(exprs)`; the empty set gives one row, over the
        whole input, even when it has no rows. Row order is unspecified
        unless the result is sorted.

        The plan has one node that reads its input once: when the
        aggregations keep their states inline, every morsel of the input is
        sunk into one aggregate table per set; otherwise each set groups the collected input.
        """
        if len(self._sets) == 0:
            raise Error("grouping sets need at least one set")
        var keys = List[String]()
        var membership = List[Bool]()
        for one in self._sets:
            for name in one:
                if name not in keys:
                    keys.append(name)
        if len(keys) == 0:
            raise Error("grouping sets need at least one key")
        for one in self._sets:
            for name in keys:
                membership.append(name in one)
        var schema = self._frame._input_schema()
        for name in keys:
            _ = schema.column(name)
        var aggregates = 0
        for e in exprs:
            if is_grouping(e):
                continue
            if has_grouping(e):
                raise Error(
                    "grouping and grouping_id must be whole aggregation "
                    "expressions, not parts of one"
                )
            aggregates += 1
        if aggregates == 0:
            raise Error("agg needs an aggregation besides grouping")
        return self._frame._push(
            _grouping_sets_node(
                exprs=exprs.copy(), keys=keys, membership=membership
            )
        )

    def agg(self, expr: Expr) raises -> LazyFrame:
        return self.agg([expr.copy()])

    def agg(self, *exprs: Expr) raises -> LazyFrame:
        """`agg` with the aggregations as separate arguments."""
        return self.agg(variadic_exprs(exprs))


@fieldwise_init
struct LazyTimeGroupBy(Copyable):
    """A pending lazy `group_by_dynamic` or `rolling`; finish it with agg."""

    var _frame: LazyFrame
    var _node: PlanNode

    def agg(self, exprs: List[Expr], *, batch_size: Int = 1024) -> LazyFrame:
        """One row per window: the `group_by` keys, the index column (the
        window's label) and the aggregations; see TimeGroupBy.agg."""
        # A window's output row holds one value per expression, as a
        # group's does: an expression that still has a value per row gives
        # the list of them.
        var prepared = List[Expr](capacity=len(exprs))
        for expression in exprs:
            if group_sequence_rows(expression):
                prepared.append(expression.implode())
            else:
                prepared.append(expression.copy())
        var node = self._node.copy()
        node.set_window_aggregations(prepared^, batch_size)
        return self._frame._push(node^)

    def agg(self, expr: Expr, *, batch_size: Int = 1024) -> LazyFrame:
        return self.agg([expr.copy()], batch_size=batch_size)

    def agg(self, *exprs: Expr, batch_size: Int = 1024) -> LazyFrame:
        """`agg` with the aggregations as separate arguments."""
        return self.agg(variadic_exprs(exprs), batch_size=batch_size)


def scan_csv(
    source: String,
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    infer_schema_length: Int = 100,
    schema_overrides: Schema = Schema(),
    try_parse_dates: Bool = False,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Schema = Schema(),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> LazyFrame:
    """Lazily read a CSV file with an inferred schema. Nothing is read until
    collect; projection and head() are pushed into the reader.

    The options are read_csv's, with the same meaning, and reach the reader
    however the plan runs (eagerly, streaming, or for its schema); invalid
    ones raise here, as read_csv would raise them.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        var scan = _CsvScanOptions(
            has_header,
            separator,
            quote_char,
            comment_prefix,
            skip_rows,
            null_values.copy(),
            ignore_errors,
            truncate_ragged_lines,
            encoding,
            infer_schema_length,
            schema_overrides._dtype_names(),
            try_parse_dates,
        )
        return _scan_dataset_csv(
            [source], Optional[CsvSchema](), dataset_options, scan
        )

    if glob and has_pattern(source):
        return scan_csv(
            [source],
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            infer_schema_length=infer_schema_length,
            schema_overrides=schema_overrides,
            try_parse_dates=try_parse_dates,
            glob=True,
        )
    var options = _CsvScanOptions(
        has_header,
        separator,
        quote_char,
        comment_prefix,
        skip_rows,
        null_values.copy(),
        ignore_errors,
        truncate_ragged_lines,
        encoding,
        infer_schema_length,
        schema_overrides._dtype_names(),
        try_parse_dates,
    )
    # Scan slots are parallel: frames[k] and schemas[k] belong to one scan.
    return LazyFrame(
        [_csv_scan_node(source, options)],
        [DataFrame([])],
        [Optional[CsvSchema]()],
    )


def scan_csv(
    source: String,
    schema: CsvSchema,
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Schema = Schema(),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> LazyFrame:
    """Lazily read a CSV file with an explicit schema, which labels the
    fields by position; the options are read_csv's (see the overload
    above)."""
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        var scan = _CsvScanOptions(
            has_header,
            separator,
            quote_char,
            comment_prefix,
            skip_rows,
            null_values.copy(),
            ignore_errors,
            truncate_ragged_lines,
            encoding,
            100,
            Dict[String, String](),
            False,
        )
        return _scan_dataset_csv(
            [source], Optional(schema.copy()), dataset_options, scan
        )

    if glob and has_pattern(source):
        return scan_csv(
            [source],
            schema,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            glob=True,
        )
    var options = _CsvScanOptions.defaults()
    options.has_header = has_header
    options.separator = separator
    options.quote_char = quote_char
    options.comment_prefix = comment_prefix
    options.skip_rows = skip_rows
    options.null_values = null_values.copy()
    options.ignore_errors = ignore_errors
    options.truncate_ragged_lines = truncate_ragged_lines
    options.encoding = encoding
    return LazyFrame(
        [_csv_scan_node(source, options)],
        [DataFrame([])],
        [Optional[CsvSchema](schema.copy())],
    )


def scan_ndjson(
    path: String,
    schema: Optional[DataType] = None,
    *,
    infer_schema_length: Int = 100,
    ignore_errors: Bool = False,
) raises -> LazyFrame:
    """Defer NDJSON reading until collection or sampled schema discovery.

    Projection and head push into the reader. Streaming parses bounded
    row batches on the existing worker pool and preserves source order.
    Schema inference and conversion rules match read_ndjson.
    """
    _json_options(schema, infer_schema_length, 65536)
    return LazyFrame(
        [
            _ndjson_scan_node(
                path=path,
                schema=schema,
                infer_schema_length=infer_schema_length,
                ignore_errors=ignore_errors,
                slot=0,
            )
        ],
        [DataFrame([])],
        [Optional[CsvSchema]()],
    )


def scan_ipc(path: String, *, memory_map: Bool = True) raises -> LazyFrame:
    """Lazily scan an IPC/Feather v2 file in record batches.

    Projection and nonnegative slices push into the reader. Skipped batches
    need only metadata; schema queries read no record-batch bodies. Mapped
    input still copies into owned Mojo buffers. Files are opened on collect
    or schema discovery, so a plan can be collected repeatedly.
    """
    return LazyFrame(
        [_ipc_scan_node(path=path, memory_map=memory_map, slot=0)],
        [DataFrame([])],
        [Optional[CsvSchema]()],
    )


def scan_parquet(
    source: String,
    *,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Schema = Schema(),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> LazyFrame:
    """Lazily read a Parquet file. Nothing is read until collect; projection
    is pushed into the reader, and a filter directly above the scan decodes
    only the row groups whose footer statistics can hold a match."""
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        return _scan_dataset_parquet([source], dataset_options)

    if glob and has_pattern(source):
        return scan_parquet(
            [source],
            glob=True,
        )
    return LazyFrame(
        [_parquet_scan_node(path=source, slot=0)],
        [DataFrame([])],
        [Optional[CsvSchema]()],
    )


def _concat_plans(frames: List[LazyFrame], how: String) raises -> LazyFrame:
    """The plan `concat(frames, how=how)` builds (see frame.concat)."""
    if len(frames) == 0:
        raise Error("concat requires at least one dataframe")
    if how == "vertical_relaxed" or how == "diagonal_relaxed":
        return _concat_plans(frames, String(how[byte = 0 : how.find("_")]))
    if how != "vertical" and how != "diagonal" and how != "horizontal":
        raise Error(
            "concat how must be 'vertical', 'diagonal', or 'horizontal'"
        )
    var inputs = frames.copy()
    if how == "diagonal":
        # The union of the columns in first-seen order; a name shared by
        # inputs takes the type that holds its values in all of them.
        var names = List[String]()
        var dtypes = Dict[String, DataType]()
        var schemas = List[DataFrame](capacity=len(frames))
        for f in range(len(frames)):
            schemas.append(frames[f]._input_schema())
            for field in schemas[f].schema().items():
                if field.name not in dtypes:
                    dtypes[field.name] = field.dtype
                    names.append(field.name)
                    continue
                var found = common_type(dtypes[field.name], field.dtype)
                if found:
                    dtypes[field.name] = found.value()
                else:
                    raise Error(
                        "concat diagonal: column "
                        + field.name
                        + " is "
                        + field.dtype.name()
                        + " in frame "
                        + String(f)
                        + ", expected "
                        + dtypes[field.name].name()
                    )
        for f in range(len(frames)):
            var present = schemas[f].columns()
            if _same_names(present, names):
                continue
            var exprs = List[Expr](capacity=len(names))
            for name in names:
                if name in present:
                    exprs.append(col(name))
                else:
                    exprs.append(null(dtypes[name]).alias(name))
            inputs[f] = frames[f].select_exprs(exprs)
    var result = inputs[0].copy()
    for f in range(1, len(inputs)):
        if how == "horizontal":
            result = result._binary(inputs[f], _hconcat_node())
        else:
            result = result.concat(inputs[f])
    return result^


def _new_context(
    var nodes: List[PlanNode],
    var frames: List[DataFrame],
    var schemas: List[Optional[CsvSchema]],
) -> QueryContext:
    comptime if SHARED_ENGINE:
        return linked[_NewContextEntry, "dataframe_native_new_context"]()(
            nodes^, frames^, schemas^
        )
    else:
        return _impl_new_context(nodes^, frames^, schemas^)


def _impl_new_context(
    var nodes: List[PlanNode],
    var frames: List[DataFrame],
    var schemas: List[Optional[CsvSchema]],
) -> QueryContext:
    return QueryContext(
        nodes^,
        frames^,
        schemas^,
        plan_execute,
        _collect_context,
        _supports_context,
        _estimate_context,
        _handoff_context,
    )


def _collect_context(
    plan: QueryContext,
    optimize: Bool,
    streaming: Bool,
    batch_size: Int,
) raises -> DataFrame:
    return _from_context(plan.copy())._collect(
        optimize=optimize,
        streaming=streaming,
        batch_size=batch_size,
        optimized=plan._optimized,
    )


def _supports_context(plan: QueryContext) -> Bool:
    return _handoff_supports(_from_context(plan.copy()))


def _estimate_context(plan: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return _handoff_estimate(_from_context(plan.copy()), rows)


def _handoff_context(plan: QueryContext) raises -> DataFrame:
    return _handoff_execute(_from_context(plan.copy()))


def _run_query(
    plan: QueryContext,
    shared: List[QueryContext],
    index: Int,
    streaming: Bool,
    batch_size: Int,
) raises -> DataFrame:
    """The query at node `index`, with the shared subplans it reads made
    by pipelines of its own schedule (`plan_run_shared`)."""
    if len(shared) == 0:
        return plan._execute(index, False, streaming, batch_size)
    return plan_run_shared(plan, shared, index, streaming, batch_size)


def _from_context(
    var context: QueryContext,
    layout: Optional[ArcPointer[_ResidentLayout]] = None,
) -> LazyFrame:
    """Move internal plan state into the public facade without copying buffers."""
    var result = LazyFrame(_context=context^)
    if layout and layout.value()[].accepts_input(result._plan._frames):
        result._layout = ArcPointer(
            _BoundResidentLayout(
                result._plan._nodes.copy(),
                result._plan._frames.copy(),
                layout.value(),
            )
        )
    return result^


def scan_csv(
    source: List[String],
    schema: CsvSchema,
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Schema = Schema(),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> LazyFrame:
    """Scan sorted local file sources; input rows are read during collection.

    Strict concatenation requires matching output names, order and dtypes.
    Repeated sources retain repeated rows. Use glob=False for literal paths.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    var scan = _CsvScanOptions(
        has_header,
        separator,
        quote_char,
        comment_prefix,
        skip_rows,
        null_values.copy(),
        ignore_errors,
        truncate_ragged_lines,
        encoding,
        100,
        Dict[String, String](),
        False,
    )
    return _scan_dataset_csv(
        source, Optional(schema.copy()), dataset_options, scan
    )


def scan_csv(
    source: List[String],
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    infer_schema_length: Int = 100,
    schema_overrides: Schema = Schema(),
    try_parse_dates: Bool = False,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Schema = Schema(),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> LazyFrame:
    """Scan sorted local file sources; input rows are read during collection.

    Strict concatenation requires matching output names, order and dtypes.
    Repeated sources retain repeated rows. Use glob=False for literal paths.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    var scan = _CsvScanOptions(
        has_header,
        separator,
        quote_char,
        comment_prefix,
        skip_rows,
        null_values.copy(),
        ignore_errors,
        truncate_ragged_lines,
        encoding,
        infer_schema_length,
        schema_overrides._dtype_names(),
        try_parse_dates,
    )
    return _scan_dataset_csv(
        source, Optional[CsvSchema](), dataset_options, scan
    )


def scan_parquet(
    source: List[String],
    *,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Schema = Schema(),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> LazyFrame:
    """Scan sorted local file sources; input rows are read during collection.

    Strict concatenation requires matching output names, order and dtypes.
    Repeated sources retain repeated rows. Use glob=False for literal paths.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    return _scan_dataset_parquet(source, dataset_options)


def _scan_dataset_csv(
    paths: List[String],
    schema: Optional[CsvSchema],
    options: DatasetOptions,
    scan: _CsvScanOptions,
) raises -> LazyFrame:
    _ = scan.reader()
    var spec = DatasetSpec(paths, options)
    var node = _csv_scan_node(spec.paths[0], scan)
    node.set_dataset(spec)
    return LazyFrame([node^], [DataFrame([])], [schema.copy()])


def _scan_dataset_parquet(
    paths: List[String], options: DatasetOptions
) raises -> LazyFrame:
    var spec = DatasetSpec(paths, options)
    var node = _parquet_scan_node(path=spec.paths[0], slot=0)
    node.set_dataset(spec)
    return LazyFrame([node^], [DataFrame([])], [Optional[CsvSchema]()])


def _plain_key(key: Expr) -> Optional[String]:
    """The column a join key expression only reads, unchanged and with its
    own name; None for a computed key."""
    if len(key._nodes) == 1 and key._nodes[0].op == COL:
        if key._nodes[0].text == key._name:
            return key._nodes[0].text
    return None


def _hidden_key_name(base: String, mut taken: Dict[String, Bool]) -> String:
    """`base`, prefixed with underscores until no column or other hidden
    key has the name."""
    var name = base
    while name in taken:
        name = "_" + name.copy()
    taken[name] = True
    return name


comptime _CollectEntry = def(
    LazyFrame, Bool, Bool, Int, Bool
) raises thin -> DataFrame


def _native_collect(
    plan: LazyFrame,
    optimize: Bool,
    streaming: Bool,
    batch_size: Int,
    optimized: Bool,
) raises -> DataFrame:
    return plan._impl_collect(
        optimize=optimize,
        streaming=streaming,
        batch_size=batch_size,
        optimized=optimized,
    )


comptime _NewContextEntry = def(
    var List[PlanNode], var List[DataFrame], var List[Optional[CsvSchema]]
) thin -> QueryContext


comptime _ProfileEntry = def(
    LazyFrame, Bool, Bool, Int, String
) raises thin -> Tuple[DataFrame, DataFrame]


def _native_profile(
    plan: LazyFrame,
    optimize: Bool,
    streaming: Bool,
    batch_size: Int,
    engine: String,
) raises -> Tuple[DataFrame, DataFrame]:
    return plan._impl_profile(
        optimize=optimize,
        streaming=streaming,
        batch_size=batch_size,
        engine=engine,
    )
