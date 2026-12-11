"""CPU plan interpretation, eager operators, and execution reporting."""
from dataframe._native import SHARED_ENGINE, linked
from dataframe.io.dataset_scan import read_dataset, dataset_schema_frame
from dataframe.io.csv_types import _CsvScanOptions, CsvSchema
from dataframe.io.csv_reader import _open_csv_batches

from dataframe.expr import (
    Expr,
)
from dataframe.frame import (
    DataFrame,
    concat,
)
from dataframe.aggregation.expressions import (
    _row_local,
)
from dataframe.io.csv import (
    read_csv,
)
from dataframe.io.csv_reader import (
    _CsvBatches,
    read_csv_explicit,
    read_csv_inferred,
)
from dataframe.io.csv_types import (
    _map_file,
)
from dataframe.io.ipc import (
    _read_scan,
    _schema_frame as _ipc_schema_frame,
)
from dataframe.io.json import (
    read_ndjson,
)
from dataframe.io.parquet import (
    _pruned_row_groups,
    parquet_row_group_statistics,
    read_parquet,
)
from dataframe.join_type import (
    JOIN_CROSS,
)
from dataframe.planning.context import (
    QueryContext,
    plan_shared_id,
    plan_slot_table,
)
from dataframe.query_execution.materialize import (
    _stack_union,
    plan_take_prefetched,
    plan_union_children,
)
from dataframe.frame_udf import map_frame
from dataframe.series import Series
from dataframe.planning.model import (
    MAP_FRAME,
    AGG,
    PlanNode,
    ASOF,
    RANGE_JOIN,
    CONCAT,
    EXPLODE,
    FILTER,
    GATHER,
    GROUPING_SETS,
    HANDOFF_OFF,
    HCONCAT,
    INSERT_COLUMN,
    JOIN,
    PIVOT,
    SCAN_CSV,
    SCAN_FRAME,
    SCAN_IPC,
    SCAN_NDJSON,
    SCAN_PARQUET,
    SELECT,
    SLICE,
    SORT,
    UNIQUE,
    UNNEST,
    UNPIVOT,
    WITH_COLUMNS,
)
from dataframe.planning.properties import (
    _column_projection,
    _is_scan,
    _is_time_window,
    _schema_of,
)
from dataframe.planning.scans import (
    _scan_options,
)
from dataframe.query_execution.operators import (
    _gathered,
    _pivoted,
    _run_grouping_sets,
    plan_join_frames,
)
from dataframe.query_execution.range_join_sink import (
    range_join,
    range_join_schema,
)
from dataframe.query_execution.asof_sink import (
    asof_join,
)
from dataframe.query_execution.time_window_sink import (
    time_window,
)
from dataframe.query_execution.pipeline import (
    plan_execute_inputs,
    plan_stream_execute,
    plan_union,
)
from dataframe.query_execution.placement import (
    plan_handoff_region,
)
from dataframe.query_execution.reporting import (
    plan_record,
)
from dataframe.query_execution.row_order_sink import (
    row_order,
    row_order_node,
)
from dataframe.query_execution.reshape_sink import (
    reshape,
    reshape_node,
)
from std.collections import (
    Optional,
)
from std.time import (
    perf_counter_ns,
)


def _resident_dictionary_groups(self: QueryContext, index: Int) raises -> Bool:
    ref node = self._nodes[index]
    if node.kind != AGG or node.left < 0:
        return False
    ref scan = self._nodes[node.left]
    if scan.kind != SCAN_FRAME or plan_shared_id(self, scan.source_slot()) >= 0:
        return False
    ref frame = self._frames[scan.source_slot()]
    for key in node.group_keys():
        if key in frame.columns() and frame.column(key)._direct_dictionary():
            return True
    return False


def plan_execute(
    self: QueryContext,
    index: Int,
    empty: Bool,
    streaming: Bool = False,
    batch_size: Int = 65536,
) raises -> DataFrame:
    if not empty:
        var taken = plan_take_prefetched(self, index)
        if taken:
            return taken.take()
    if self._handoff != HANDOFF_OFF and not empty:
        var handed = plan_handoff_region(self, index, streaming, batch_size)
        if handed:
            return handed.take()
    # Whole resident columns can group by their shared dictionary codes.
    # This eager input is already in memory, including all its chunks.
    var stream = streaming and (
        empty or not _resident_dictionary_groups(self, index)
    )
    if stream and not empty and index != self._declined:
        var streamed = plan_stream_execute(self, index, batch_size)
        if streamed:
            return streamed.take()
    if empty and self._schema_memo:
        var memo = self._schema_memo.value()
        var known = memo[].get(index)
        if known:
            return known.take()
        var schema = plan_execute_node(self, index, True, streaming, batch_size)
        memo[][index] = schema.copy()
        return schema^
    if not self._report or empty:
        return plan_execute_node(self, index, empty, stream, batch_size)
    # Record what the node did: its inputs record themselves as they
    # run below it, so the input rows are read back from the report.
    var began = Int(perf_counter_ns())
    var result = plan_execute_node(self, index, empty, stream, batch_size)
    var took = Int(perf_counter_ns()) - began
    ref node = self._nodes[index]
    if _is_scan(node.kind):
        plan_record(self, index, "eager", 0, result.height(), wall_ns=took)
    elif node.kind == JOIN:
        var left = self._report.value()[].find(
            node.left + self._report_node_base
        )
        var right = self._report.value()[].find(
            node.right + self._report_node_base
        )
        var left_rows = left.value().output_rows if left else -1
        var right_rows = right.value().output_rows if right else -1
        plan_record(
            self,
            index,
            "eager",
            left_rows,
            result.height(),
            build_rows=right_rows,
            builds=1,
            algorithm="cross" if node.how == JOIN_CROSS else "eager_hash",
            wall_ns=took,
        )
    else:
        var left = self._report.value()[].find(
            node.left + self._report_node_base
        )
        plan_record(
            self,
            index,
            "eager",
            left.value().output_rows if left else -1,
            result.height(),
            wall_ns=took,
        )
    return result^


def plan_execute_node(
    self: QueryContext,
    index: Int,
    empty: Bool,
    streaming: Bool,
    batch_size: Int,
) raises -> DataFrame:
    comptime if SHARED_ENGINE:
        return linked[
            _PlanExecuteNodeEntry, "dataframe_native_plan_execute_node"
        ]()(self, index, empty, streaming, batch_size)
    else:
        return _impl_plan_execute_node(
            self, index, empty, streaming, batch_size
        )


def _impl_plan_execute_node(
    self: QueryContext,
    index: Int,
    empty: Bool,
    streaming: Bool,
    batch_size: Int,
) raises -> DataFrame:
    ref node = self._nodes[index]
    if node.has_dataset():
        return _execute_dataset_scan(self, node, empty, batch_size)
    if node.kind == SCAN_FRAME:
        if not empty:
            if node.source_failure:
                raise Error(node.source_failure)
            node._record_execution()
        if not empty and plan_shared_id(self, node.source_slot()) >= 0:
            var result = plan_slot_table(self, node.source_slot())
            if len(node.scan_projection()) > 0:
                return result.select(node.scan_projection())
            return result^
        # A projection selects from the shared table without copying
        # all of it first.
        ref table = self._frames[node.source_slot()]
        if len(node.scan_projection()) > 0:
            var frame = table.select(node.scan_projection())
            return frame.clear() if empty else frame^
        return table.clear() if empty else table.copy()
    if node.kind == SCAN_CSV:
        if empty:
            # Metadata probes must not use eager n_rows=0: that API
            # intentionally decodes a source chunk before truncation.
            var opened = _open_csv_batches(
                node.text,
                self._schemas[node.source_slot()],
                node.scan_projection(),
                0,
                batch_size,
                _scan_options(node),
            )
            if opened:
                var batches = opened.take()
                try:
                    var next = batches.next()
                    var job = next.take()
                    job.run()
                    var result = job^.into_frame()
                    batches.finish()
                    return result^
                except error:
                    batches.finish()
                    raise error^
        var rows = 0 if empty else node.scan_row_limit()
        var scan = _scan_options(node)
        if self._schemas[node.source_slot()]:
            return read_csv(
                node.text,
                self._schemas[node.source_slot()].value(),
                has_header=scan.has_header,
                separator=scan.separator,
                quote_char=scan.quote_char,
                comment_prefix=scan.comment_prefix,
                skip_rows=scan.skip_rows,
                n_rows=rows,
                columns=node.scan_projection(),
                null_values=scan.null_values,
                ignore_errors=scan.ignore_errors,
                truncate_ragged_lines=scan.truncate_ragged_lines,
                encoding=scan.encoding,
                glob=False,
            )
        return read_csv(
            node.text,
            infer_schema_length=scan.infer_schema_length,
            schema_overrides=scan.schema_overrides,
            try_parse_dates=scan.try_parse_dates,
            has_header=scan.has_header,
            separator=scan.separator,
            quote_char=scan.quote_char,
            comment_prefix=scan.comment_prefix,
            skip_rows=scan.skip_rows,
            n_rows=rows,
            columns=node.scan_projection(),
            null_values=scan.null_values,
            ignore_errors=scan.ignore_errors,
            truncate_ragged_lines=scan.truncate_ragged_lines,
            encoding=scan.encoding,
            glob=False,
        )
    if node.kind == SCAN_NDJSON:
        if not empty:
            node._record_execution()
        return read_ndjson(
            node.text,
            node.json_schema,
            infer_schema_length=Int(node.ndjson_infer_schema_length()),
            ignore_errors=node.ndjson_ignore_errors(),
            n_rows=0 if empty else node.scan_row_limit(),
            batch_size=batch_size,
            columns=node.scan_projection(),
        )
    if node.kind == SCAN_IPC:
        if empty:
            var schema = _ipc_schema_frame(node.text)
            return (
                schema.select(
                    node.scan_projection()
                ) if node.ipc_has_projection() else schema
                ^
            )
        node._record_execution()
        return _read_scan(
            node.text,
            node.scan_projection(),
            node.ipc_has_projection(),
            node.ipc_memory_map(),
            Int(node.ipc_row_offset()),
            node.scan_row_limit(),
        )
    if node.kind == SCAN_PARQUET:
        if empty:
            return read_parquet(
                node.text,
                columns=node.scan_projection(),
                row_groups=List[Int](),
                glob=False,
            )
        return read_parquet(
            node.text, columns=node.scan_projection(), glob=False
        )
    # Keep a sort's row permutation until after a plain projection, so
    # columns used only as sort keys are never gathered into output.
    if node.kind == SELECT and not empty:
        ref sorted = self._nodes[node.left]
        if sorted.kind == SORT:
            if _column_projection(node):
                if self._handoff != HANDOFF_OFF:
                    # A scheduled SORT already owns the answer. Otherwise
                    # offer it before fusing the CPU permutation. A declined
                    # offer returns None only before running its inputs.
                    var result = plan_take_prefetched(self, node.left)
                    if not result:
                        result = plan_handoff_region(
                            self, node.left, streaming, batch_size
                        )
                    if result:
                        return result.value()._select_exprs(node.exprs)
                var source = self._execute(
                    sorted.left, False, streaming, batch_size
                )
                var n = len(sorted.sort_keys())
                var descending = List[Bool]()
                var nulls_last = List[Bool]()
                for i in range(n):
                    descending.append(sorted.sort_descending(i))
                    nulls_last.append(sorted.sort_nulls_last(i))
                var order = source._arg_sort_head(
                    sorted.sort_keys(),
                    descending,
                    nulls_last,
                    sorted.sort_limit(),
                    maintain_order=sorted.maintain_order,
                ) if sorted.sort_limit() >= 0 else source.arg_sort(
                    sorted.sort_keys(),
                    descending=descending,
                    nulls_last=nulls_last,
                    maintain_order=sorted.maintain_order,
                )
                return source._select_exprs(node.exprs).take(order)
    # Filter each decoded CSV range before assembling the scan result.
    # A row limit and a whole-column predicate require the original
    # materialization order, so retain the eager path for those cases.
    if node.kind == FILTER and not empty and _row_local(node.exprs):
        ref source = self._nodes[node.left]
        if source.has_dataset() and source.scan_row_limit() < 0:
            return _execute_dataset_scan(
                self, source, False, batch_size, Optional(node.exprs[0].copy())
            )._filter(node.exprs[0])
        # Decode only the row groups whose footer bounds admit a match;
        # the filter still runs on what was read.
        if source.kind == SCAN_PARQUET and not source.has_dataset():
            var groups = _pruned_row_groups(
                parquet_row_group_statistics(source.text), node.exprs[0]
            )
            return read_parquet(
                source.text, columns=source.names, row_groups=groups, glob=False
            )._filter(node.exprs[0])
        if (
            source.kind == SCAN_CSV
            and not source.has_dataset()
            and source.scan_row_limit() < 0
        ):
            var scan = _scan_options(source)
            if self._schemas[source.source_slot()]:
                return read_csv_explicit(
                    source.text,
                    self._schemas[source.source_slot()].value(),
                    has_header=scan.has_header,
                    separator=scan.separator,
                    quote_char=scan.quote_char,
                    comment_prefix=scan.comment_prefix,
                    skip_rows=scan.skip_rows,
                    columns=source.names,
                    null_values=scan.null_values,
                    ignore_errors=scan.ignore_errors,
                    truncate_ragged_lines=scan.truncate_ragged_lines,
                    encoding=scan.encoding,
                    predicate=Optional(node.exprs[0].copy()),
                )
            return read_csv_inferred(
                source.text,
                infer_schema_length=scan.infer_schema_length,
                schema_overrides=scan.schema_overrides,
                has_header=scan.has_header,
                separator=scan.separator,
                quote_char=scan.quote_char,
                comment_prefix=scan.comment_prefix,
                skip_rows=scan.skip_rows,
                columns=source.names,
                null_values=scan.null_values,
                ignore_errors=scan.ignore_errors,
                truncate_ragged_lines=scan.truncate_ragged_lines,
                encoding=scan.encoding,
                try_parse_dates=scan.try_parse_dates,
                predicate=Optional(node.exprs[0].copy()),
            )
    if node.kind == CONCAT:
        return plan_concat(self, index, empty, streaming, batch_size)
    if (
        node.kind == HCONCAT
        or node.kind == GATHER
        or node.kind == INSERT_COLUMN
    ):
        var both = plan_both_inputs(self, index, empty, streaming, batch_size)
        var left = both[0].copy()
        var right = both[1].copy()
        if empty:
            # Only the types matter here; a scalar input still has a
            # row, which would not line up with the other's none.
            left = left.clear()
            right = right.clear()
        if node.kind == INSERT_COLUMN:
            return left.insert_column(node.insert_position(), right._columns[0])
        if node.kind == HCONCAT:
            return concat([left^, right^], how="horizontal")
        return _gathered(left, right, node.gather_null_on_oob())
    if (
        node.kind == JOIN
        and not _is_scan(self._nodes[node.left].kind)
        and not _is_scan(self._nodes[node.right].kind)
    ):
        # Both inputs computed (not scans): at once, as a union's.
        var both = plan_both_inputs(self, index, empty, streaming, batch_size)
        return plan_join_frames(
            self, index, both[0].copy(), both[1].copy(), empty
        )
    var input = self._execute(node.left, empty, streaming, batch_size)
    # "Empty" inputs can still have rows: a scalar aggregate over no
    # rows gives one.
    if empty and input.height() == 0:
        var schema = _schema_of(node, input)
        if schema:
            return schema.take()
    if node.kind == FILTER:
        return input._filter(node.exprs[0])
    if node.kind == SELECT:
        return input._select_exprs(node.exprs)
    if node.kind == WITH_COLUMNS:
        return input._with_columns(node.exprs)
    if node.kind == AGG:
        return input.group_by(
            node.group_keys(), maintain_order=node.maintain_order
        )._declined(
            node.exprs,
            batch_size,
            not empty and self._declined != index,
        )
    if node.kind == ASOF:
        var right = self._execute(node.right, empty, streaming, batch_size)
        return asof_join(input^, right^, node)
    if node.kind == RANGE_JOIN:
        var right = self._execute(node.right, empty, streaming, batch_size)
        if empty:
            return range_join_schema(input, right, node)
        return range_join(input^, right^, node)
    if node.kind == JOIN:
        var right = self._execute(node.right, empty, streaming, batch_size)
        return plan_join_frames(self, index, input^, right^, empty)
    if node.kind == SORT:
        var n = len(node.sort_keys())
        var descending = List[Bool]()
        var nulls_last = List[Bool]()
        for i in range(n):
            descending.append(node.sort_descending(i))
            nulls_last.append(node.sort_nulls_last(i))
        if node.sort_limit() >= 0:
            return input.take(
                input._arg_sort_head(
                    node.sort_keys(),
                    descending,
                    nulls_last,
                    node.sort_limit(),
                    maintain_order=node.maintain_order,
                )
            )
        return input._sorted(
            node.sort_keys(), descending, nulls_last, node.maintain_order
        )
    if node.kind == SLICE:
        return input.slice(node.slice_offset(), node.slice_length())
    if node.kind == PIVOT and not node.pivot_cells():
        return _pivoted(input, node)
    if node.kind == UNIQUE:
        return input.unique(
            node.names, keep=node.text, maintain_order=node.maintain_order
        )
    if node.kind == EXPLODE:
        return input._exploded(node.names)
    if node.kind == UNNEST:
        return input._unnested(node.text)
    if reshape_node(node.kind):
        return reshape(input^, node)
    if _is_time_window(node.kind):
        return time_window(input^, node)
    if node.kind == GROUPING_SETS:
        return _run_grouping_sets(node, input)
    if node.kind == MAP_FRAME:
        var grouped = len(node.exprs) > 0
        var keys = List[Series]()
        if grouped and not empty and input.height() > 0:
            keys = input._select_exprs(node.exprs)._columns.copy()
        return map_frame(
            input, keys, grouped, node.map_function(), node.map_schema(), empty
        )
    if row_order_node(node.kind):
        return row_order(input^, node)
    return input.drop(node.names)


# --- optimization --------------------------------------------------


def plan_both_inputs(
    self: QueryContext,
    index: Int,
    empty: Bool,
    streaming: Bool,
    batch_size: Int,
) raises -> Tuple[DataFrame, DataFrame]:
    """A two-input node's inputs, executed at once as pipelines of one
    schedule (`plan_execute_inputs`) outside the empty-schema run, else
    one after the other. An input a stream already ran ahead
    (`plan_schedule_inputs`) is taken, not run again."""
    ref node = self._nodes[index]
    if not empty:
        var ready = List[Optional[DataFrame]]()
        ready.append(plan_take_prefetched(self, node.left))
        ready.append(plan_take_prefetched(self, node.right))
        var wanted = List[Int]()
        var sides = [node.left, node.right]
        for k in range(2):
            if not ready[k]:
                wanted.append(sides[k])
        var computed = plan_execute_inputs(self, wanted, streaming, batch_size)
        var frames = List[DataFrame](capacity=2)
        var next = 0
        for k in range(2):
            if ready[k]:
                frames.append(ready[k].take())
            else:
                frames.append(computed[next].copy())
                next += 1
        return (frames[0].copy(), frames[1].copy())
    var left = self._execute(node.left, empty, streaming, batch_size)
    var right = self._execute(node.right, empty, streaming, batch_size)
    return (left^, right^)


def plan_concat(
    self: QueryContext,
    index: Int,
    empty: Bool,
    streaming: Bool,
    batch_size: Int,
) raises -> DataFrame:
    """A union: its children stacked in order (`plan_union`). The
    empty-schema run computes each on this plan."""
    if not empty:
        return plan_union(self, index, streaming, batch_size)
    var children = plan_union_children(self, index)
    var frames = List[DataFrame](capacity=len(children))
    for child in children:
        frames.append(self._execute(child, True, streaming, batch_size))
    return _stack_union(frames)


def _execute_dataset_scan(
    plan: QueryContext,
    node: PlanNode,
    empty: Bool,
    batch_size: Int,
    predicate: Optional[Expr] = None,
) raises -> DataFrame:
    var columns = Optional[List[String]]()
    if node.dataset_projected:
        columns = node.scan_projection().copy()
    var scan = _CsvScanOptions.defaults()
    var schema = Optional[CsvSchema]()
    if node.kind == SCAN_CSV:
        scan = _scan_options(node)
        schema = plan._schemas[node.source_slot()].copy()
    if empty:
        return dataset_schema_frame(
            node.dataset_spec(),
            node.kind == SCAN_PARQUET,
            schema=schema,
            scan=scan,
            columns=columns,
            batch_size=batch_size,
        )
    node._record_execution()
    return read_dataset(
        node.dataset_spec(),
        node.kind == SCAN_PARQUET,
        schema=schema,
        scan=scan,
        columns=columns,
        limit=node.scan_row_limit(),
        batch_size=batch_size,
        predicate=predicate,
    )


comptime _PlanExecuteNodeEntry = def(
    QueryContext, Int, Bool, Bool, Int
) raises thin -> DataFrame
