"""Global reductions with one partial state per worker.

Evaluate each reduction's input expressions in chunks and fold them into
the worker's state. Filtered reductions observe only selected rows. Merge
partial states after the workers finish, then finalize one output row.

Distinct counts keep per-worker sets of observed values. Finalization
unions those sets before counting, so a value seen by multiple workers is
counted only once. Empty and null results follow each reduction's contract.
"""
from dataframe.storage.address import optional_pointer
from std.math import isnan
from std.sys import size_of
from std.memory import ArcPointer, Pointer, bitcast

from dataframe.aggregation.function import (
    AggregateFunction,
    _BATCH,
    _Finalizer,
    _Groups,
    _HeldBuffers,
    _K_COMOMENT,
    _K_COUNT,
    _K_DECIMAL_SUM,
    _K_FLOAT_SUM,
    _K_LEN,
    _K_MAX,
    _K_MIN,
    _K_NARROW_SUM,
    _K_NULLS,
    _K_INT_SUM,
    _K_DISTINCT,
    _K_ORDERED,
    _OrderedBuffer,
    ReducerSpec,
    _ValueArena,
    _update_states,
    combine as combine_states,
    reducer_input,
    table_reduction,
    table_states_supported,
)
from dataframe.aggregation.hash_table import (
    AggregateFinish,
    AggregateLayout,
    AggregateResult,
    AggregateSink,
    KeyVector,
    aggregate_finish,
    aggregate_layout,
)
from dataframe.aggregation.table_sink import (
    _sink_jobs,
    input_vector,
    nested_vector,
)
from dataframe.parallel import (
    Rounds,
    configured_workers,
    morsel_ranges,
    run_rounds,
    source_tasks,
)
from dataframe.aggregation.expressions import _stream_reductions
from dataframe.aggregation.reducer import Reducer
from dataframe.aggregation.selected_rows import _canonical_int
from dataframe.aggregation.state import (
    _StreamReduction,
    table_specs,
)
from dataframe.decimal import add_total, precision_limit
from dataframe.expr import (
    APPROX_N_UNIQUE,
    COL,
    CORR,
    COUNT,
    COV,
    EXPR_MAX_BY,
    EXPR_MIN_BY,
    Expr,
    LEN,
    MAX,
    MEAN,
    MIN,
    N_UNIQUE,
    SUM,
    WHEN,
    is_reduction,
    subtree,
    VALUE_COUNTS,
)
from dataframe.dtype import DataType, is_wide
from dataframe.kernels.canonical_labels import label_map
from dataframe.execution import _empty
from dataframe.execution_observation import DeviceObservation, IntegralCombine
from dataframe.frame import DataFrame
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.vector.data_chunk import (
    ColumnArena,
    DataChunk,
    _NUMERIC_STORAGE,
    storage_physical,
    to_series,
)
from dataframe.vector.expression import VectorExpression, select_true
from dataframe.vector.sink import Sink
from dataframe.vector.types import (
    PHYSICAL_UINT128,
    PHYSICAL_VARCHAR,
    SelectionVector,
    UnifiedVectorFormat,
    Vector,
    physical_of,
)


struct UngroupedLayout(Copyable, Movable):
    """What every worker's sink shares: the states' layout, each state's
    input expression compiled for the sink's input columns (none for a
    row count), the inputs' types, and the reductions."""

    var layout: AggregateLayout
    var integral_combine: Optional[IntegralCombine]
    var device_memory_limit: Int
    var combine_observation: Optional[ArcPointer[DeviceObservation]]
    var expressions: List[Optional[VectorExpression]]
    # Per input, an aggregate filter: an
    # input `when(c).then(x)` with no otherwise, into a reduction that
    # skips nulls, is `x` over the rows where `c` holds, so `expressions`
    # computes `x` and the filter selects the rows.
    var filters: List[Optional[VectorExpression]]
    # Per input and per filter, the sink input column it is when it is a
    # bare column (read in place, nothing compiled), else -1.
    var columns: List[Int]
    var filter_columns: List[Int]
    var types: List[Series]
    var reductions: List[Expr]
    var schema: DataFrame
    # The template's result names, types and output expressions.
    var names: List[String]
    var dtypes: List[DataType]
    var outputs: List[Expr]

    def __init__(out self, *, copy: Self):
        self.integral_combine = copy.integral_combine
        self.device_memory_limit = copy.device_memory_limit
        self.combine_observation = copy.combine_observation
        self.layout = copy.layout.copy()
        self.expressions = copy.expressions.copy()
        self.filters = copy.filters.copy()
        self.columns = copy.columns.copy()
        self.filter_columns = copy.filter_columns.copy()
        self.types = copy.types.copy()
        self.reductions = copy.reductions.copy()
        self.schema = copy.schema.copy()
        self.names = copy.names.copy()
        self.dtypes = copy.dtypes.copy()
        self.outputs = copy.outputs.copy()

    def __init__(
        out self,
        var layout: AggregateLayout,
        var expressions: List[Optional[VectorExpression]],
        var filters: List[Optional[VectorExpression]],
        var columns: List[Int],
        var filter_columns: List[Int],
        var types: List[Series],
        reductions: List[Expr],
        var schema: DataFrame,
        template: _StreamReduction,
    ):
        self.integral_combine = None
        self.device_memory_limit = -1
        self.combine_observation = None
        self.layout = layout^
        self.expressions = expressions^
        self.filters = filters^
        self.columns = columns^
        self.filter_columns = filter_columns^
        self.types = types^
        self.reductions = reductions.copy()
        self.schema = schema^
        self.names = template.names.copy()
        self.dtypes = template.dtypes.copy()
        self.outputs = template.outputs.copy()

    def template(self) raises -> _StreamReduction:
        """The reductions over no rows: names, result types, outputs."""
        return _StreamReduction(self.schema, self.reductions, List[String]())


def _counts_labels(specs: List[ReducerSpec], typed: List[Series]) -> Bool:
    """Whether a distinct count reads a categorical whose dictionary holds
    one label under several codes: it counts labels, and the distinct
    table would count codes."""
    for i in range(min(len(specs), len(typed))):
        if specs[i].op == N_UNIQUE and label_map(typed[i]):
            return True
    return False


def ungrouped_layout(
    empty: DataFrame, expressions: List[Expr]
) raises -> Optional[UngroupedLayout]:
    """The ungrouped aggregate over a sink whose input is typed as `empty`
    (no rows), or None when some reduction has no state here, inline or
    by address (`table_kind`). A distinct count's state is the count its
    distinct table finishes with."""
    if len(expressions) == 0 or not _stream_reductions(expressions, True, True):
        return None
    var inputs = List[Optional[Expr]]()
    var seconds = List[Optional[Expr]]()
    var ops = List[Int]()
    for expression in expressions:
        for node in expression._nodes:
            if not is_reduction(node.op):
                continue
            if not table_reduction(node.op) or node.op in [
                EXPR_MAX_BY,
                EXPR_MIN_BY,
                VALUE_COUNTS,
                APPROX_N_UNIQUE,
            ]:
                # A max_by's or min_by's buffered rows have no ungrouped
                # finish here, and a value count selected alone is a row per
                # value: the reduction rounds compute these.
                return None
            ops.append(node.op)
            if node.left < 0:
                if node.op != LEN:
                    return None
                inputs.append(None)
            else:
                inputs.append(subtree(expression, node.left))
            if node.op == CORR or node.op == COV:
                seconds.append(subtree(expression, node.right))
    for second in seconds:
        inputs.append(second.copy())
    var template = _StreamReduction(empty, expressions, List[String]())
    var specs = table_specs(template)
    # Each input as a bare column of the sink's input, or compiled; an
    # aggregate filter's condition likewise. Its type is the column's, or
    # what the compiled expression computes.
    var compiled = List[Optional[VectorExpression]](capacity=len(inputs))
    var filters = List[Optional[VectorExpression]](capacity=len(inputs))
    var columns = List[Int](capacity=len(inputs))
    var filter_columns = List[Int](capacity=len(inputs))
    var typed = List[Series](capacity=len(inputs))
    # The input's columns, shared by every compiled expression.
    var schema = ArcPointer(empty._columns.copy())
    for i in range(len(inputs)):
        compiled.append(None)
        filters.append(None)
        columns.append(-1)
        filter_columns.append(-1)
        if not inputs[i]:
            # A row count reads no input; an Int64 column stands in.
            typed.append(Series("__rows", Column[Int64](List[Int64]())))
            continue
        var value = inputs[i].value().copy()
        ref root = value._nodes[len(value._nodes) - 1]
        if (
            i < len(ops)
            and root.op == WHEN
            and root.extra < 0
            and ops[i] in [SUM, MEAN, COUNT, MIN, MAX]
        ):
            var condition = subtree(value, root.left)
            var at = _bare_column(condition, empty)
            if at >= 0:
                filter_columns[i] = at
            else:
                filters[i] = VectorExpression(condition, schema)
            value = subtree(value, root.right)
        var at = _bare_column(value, empty)
        if at >= 0:
            columns[i] = at
            typed.append(empty._columns[at].copy())
        else:
            var one = VectorExpression(value, schema)
            typed.append(_empty(one.root_dtype()))
            compiled[i] = one^
    if not table_states_supported(specs, typed) or _counts_labels(specs, typed):
        return None
    var layout = aggregate_layout(List[Series](), typed, specs)
    var simple: List[Int] = [
        _K_COUNT,
        _K_INT_SUM,
        _K_NARROW_SUM,
        _K_FLOAT_SUM,
        _K_DECIMAL_SUM,
        _K_MIN,
        _K_MAX,
    ]
    for i in range(len(inputs)):
        var filtered = filter_columns[i] >= 0 or Bool(filters[i])
        if filtered and layout.slots[i].kind not in simple:
            # Only the simple updates take a filter's selection: this
            # input is computed whole.
            return _unfiltered(empty, expressions, inputs, ops)
    return UngroupedLayout(
        layout^,
        compiled^,
        filters^,
        columns^,
        filter_columns^,
        typed^,
        expressions,
        empty.copy(),
        template,
    )


def _bare_column(expression: Expr, empty: DataFrame) -> Int:
    """The input column a bare column expression reads, else -1."""
    if len(expression._nodes) != 1 or expression._nodes[0].op != COL:
        return -1
    var name = expression._nodes[0].text
    for c in range(len(empty._columns)):
        if empty._columns[c].name() == name:
            return c
    return -1


def _unfiltered(
    empty: DataFrame,
    expressions: List[Expr],
    inputs: List[Optional[Expr]],
    ops: List[Int],
) raises -> Optional[UngroupedLayout]:
    """The layout with every input computed whole, no aggregate filters."""
    var template = _StreamReduction(empty, expressions, List[String]())
    var specs = table_specs(template)
    var compiled = List[Optional[VectorExpression]](capacity=len(inputs))
    var filters = List[Optional[VectorExpression]](capacity=len(inputs))
    var columns = List[Int](capacity=len(inputs))
    var filter_columns = List[Int](capacity=len(inputs))
    var typed = List[Series](capacity=len(inputs))
    # The input's columns, shared by every compiled expression.
    var schema = ArcPointer(empty._columns.copy())
    for i in range(len(inputs)):
        compiled.append(None)
        filters.append(None)
        columns.append(-1)
        filter_columns.append(-1)
        if not inputs[i]:
            typed.append(Series("__rows", Column[Int64](List[Int64]())))
            continue
        var at = _bare_column(inputs[i].value(), empty)
        if at >= 0:
            columns[i] = at
            typed.append(empty._columns[at].copy())
        else:
            var one = VectorExpression(inputs[i].value(), schema)
            typed.append(_empty(one.root_dtype()))
            compiled[i] = one^
    if not table_states_supported(specs, typed) or _counts_labels(specs, typed):
        return None
    var layout = aggregate_layout(List[Series](), typed, specs)
    return UngroupedLayout(
        layout^,
        compiled^,
        filters^,
        columns^,
        filter_columns^,
        typed^,
        expressions,
        empty.copy(),
        template,
    )


@always_inline
def _words(address: Int) -> Pointer[UInt64, MutAnyOrigin]:
    return Pointer[UInt64, MutAnyOrigin](unsafe_from_address=address)


struct UngroupedSink(Sink):
    """One worker's states of an ungrouped aggregate, and its own copy of
    the compiled input expressions; the global state is the first
    worker's, which every other one combines into."""

    var slots: List[AggregateFunction]
    var groups: _Groups
    var expressions: List[Optional[VectorExpression]]
    var filters: List[Optional[VectorExpression]]
    var columns: List[Int]
    var filter_columns: List[Int]
    var types: List[Series]
    var output: DataChunk
    # A list or struct input's key bytes over the last chunk's rows.
    var encoded: DataChunk
    # A filter's kept rows, and those rows through the input's selection.
    var kept: List[UInt32]
    var through: List[UInt32]
    # Per chunk, the kept rows of each Boolean filter column read so far
    # (its column, how many, the rows), so states filtered by the same
    # column select once.
    var selected_columns: List[Int]
    var selected_counts: List[Int]
    var selected_rows: List[List[UInt32]]
    var arena: _ValueArena
    # Every row of a batch updates the one state row.
    var rows: List[Int]
    var scratch: List[UInt64]
    var discard: List[UInt64]
    # String inputs a value state points into, held until the finish, and
    # the arena columns of this morsel held already.
    var held: List[Series]
    var held_handles: List[Int]
    # Rows sunk, and the next row's number (from the morsel's, `begin`).
    var count: Int
    var sequence: Int
    # Per distinct count, this worker's table of its input's distinct
    # values, in
    # `AggregateLayout.distinct` order; the global state holds every
    # worker's after it, worker by worker (`combine`). Per state, its
    # distinct count's index there, or -1.
    var distinct: List[AggregateSink]
    var distinct_of: List[Int]
    # Per state, the `Reducer` (`_K_STATE`) or the buffer of input rows
    # (`_K_ORDERED`) a state by address points at: the state row holds
    # the owner's address, never the state, so any reduction's state fits.
    var owned: List[Reducer]
    var buffered: List[_OrderedBuffer]
    # Per state by address, whether its owner takes its input straight from
    # the chunk's vectors (`Reducer.update_vector`,
    # `_OrderedBuffer.add_vector`) rather than as a column.
    var vectors: List[Bool]
    # The global state's: every other worker's state row and owners once
    # combined, kept, since the combined row's chains of states by address
    # point into them until the finish reads them.
    var kept_groups: List[_Groups]
    var kept_owned: List[List[Reducer]]
    var kept_buffered: List[List[_OrderedBuffer]]

    def __init__(out self, shared: UngroupedLayout):
        self.slots = shared.layout.slots.copy()
        self.groups = _Groups(0, List[Bool](), shared.layout.state_words, 1)
        var at = _words(self.groups.at(0))
        for w in range(self.groups.stride):
            at[unsafe_offset=w] = 0
        self.groups.n = 1
        self.expressions = shared.expressions.copy()
        self.filters = shared.filters.copy()
        self.columns = shared.columns.copy()
        self.filter_columns = shared.filter_columns.copy()
        self.types = shared.types.copy()
        self.kept = List[UInt32](length=_BATCH, fill=0)
        self.through = List[UInt32](length=_BATCH, fill=0)
        self.selected_columns = List[Int]()
        self.selected_counts = List[Int]()
        self.selected_rows = List[List[UInt32]]()
        self.output = DataChunk(len(shared.expressions))
        self.encoded = DataChunk(1)
        self.arena = _ValueArena()
        self.rows = List[Int](length=_BATCH, fill=self.groups.at(0))
        # Made by the first table update that needs it.
        self.scratch = List[UInt64]()
        self.discard = List[UInt64](length=self.groups.stride + 8, fill=0)
        self.held = List[Series]()
        self.held_handles = List[Int]()
        self.count = 0
        self.sequence = 0
        self.distinct = List[AggregateSink]()
        self.distinct_of = List[Int](length=len(self.slots), fill=-1)
        self.owned = List[Reducer](capacity=len(self.slots))
        self.buffered = List[_OrderedBuffer](capacity=len(self.slots))
        self.vectors = shared.layout.vectors.copy()
        for s in range(len(self.slots)):
            self.owned.append(shared.layout.templates[s].make(0))
            self.buffered.append(_OrderedBuffer())
        self.kept_groups = List[_Groups]()
        self.kept_owned = List[List[Reducer]]()
        self.kept_buffered = List[List[_OrderedBuffer]]()
        var workers = configured_workers()
        for d in range(len(shared.layout.distinct)):
            self.distinct_of[shared.layout.distinct[d]] = d
            self.distinct.append(
                AggregateSink(shared.layout.distinct_layout(d), workers)
            )

    def counts_only(self) -> Bool:
        """Whether every state is a row count, which reads no column."""
        for slot in self.slots:
            if slot.kind != _K_LEN:
                return False
        return True

    def sink_rows(mut self, rows: Int):
        """`rows` rows into row counts only (`counts_only`)."""
        var state = self.groups.at(0) + 8 * self.groups.states_at
        for slot in self.slots:
            _words(state + 8 * slot.offset)[] += UInt64(rows)
        self.count += rows
        self.sequence += rows

    def begin(mut self, morsel: Int):
        """Rows from here on are the morsel's: numbered from `morsel << 32`
        in its output order, so first and last are the source's whichever
        worker took which morsel."""
        self.sequence = morsel << 32
        self.held_handles.clear()

    def sink(mut self, mut chunk: DataChunk, mut arena: ColumnArena) raises:
        """A chunk of the sink's input into the states:
        each input computed over the chunk's rows, then each state updated
        from its vector."""
        var n = chunk.count
        if n == 0:
            return
        self.output.reset()
        self.output.count = n
        self.selected_columns.clear()
        self.selected_counts.clear()
        for i in range(len(self.expressions)):
            if self.expressions[i] and not self._after_filter(i):
                self.expressions[i].value().write(chunk, arena, self.output, i)
        var state = self.groups.at(0) + 8 * self.groups.states_at
        for s in range(len(self.slots)):
            var kind = self.slots[s].kind
            var offset = self.slots[s].offset
            if kind == _K_LEN:
                _words(state + 8 * offset)[] += UInt64(n)
                continue
            if self.slots[s].by_address():
                self._by_address(s, chunk, arena, state + 8 * offset)
                continue
            if self.filter_columns[s] >= 0 or self.filters[s]:
                self._filtered(s, chunk, arena, state + 8 * offset)
                continue
            var format = self._format(s, chunk, arena)
            if kind == _K_DISTINCT:
                # The input's vector, as a group key, into the distinct table;
                # its strings are held with this sink's (`_format`).
                self.distinct[self.distinct_of[s]].sink_vectors(
                    [KeyVector.of(format)],
                    List[UnifiedVectorFormat](),
                    List[Series](),
                    self.sequence,
                    n,
                )
                continue
            if _simple_update(
                self.slots[s], format, n, state + 8 * offset, self.sequence
            ):
                continue
            self._update(s, chunk, arena, format)
        self.count += n
        self.sequence += n

    def _format(
        mut self, i: Int, mut chunk: DataChunk, mut arena: ColumnArena
    ) raises -> UnifiedVectorFormat:
        """Input i's vector: the chunk's column, or what its expression
        wrote (`input_vector`). The column a string value state points
        into is held until the finish."""
        var physical = storage_physical(self.types[i])
        var dtype = self.types[i].dtype()
        var c = self.columns[i]
        if dtype.is_nested():
            # A distinct count of lists or structs counts their key bytes
            # (`encode_nested_keys`), held as a string input's are.
            var handle: Int
            if c >= 0:
                handle = nested_vector(chunk, c, arena, dtype, self.encoded, 0)
            else:
                handle = nested_vector(
                    self.output, i, arena, dtype, self.encoded, 0
                )
            self.held.append(arena.columns[handle].copy())
            return self.encoded.unified(0, arena)
        var v: Vector
        if c >= 0:
            v = input_vector(chunk, c, arena, physical, dtype)
        else:
            v = input_vector(self.output, i, arena, physical, dtype)
        if i < len(self.slots) and (
            self.slots[i].holds_strings()
            or (
                self.slots[i].kind == _K_DISTINCT
                and v.physical == PHYSICAL_VARCHAR
            )
        ):
            var known = False
            for h in self.held_handles:
                known = known or h == v.source
            if not known:
                self.held_handles.append(v.source)
                self.held.append(arena.columns[v.source].copy())
        if c >= 0:
            return chunk.unified(c, arena)
        return self.output.unified(i, arena)

    def _column(
        mut self, i: Int, mut chunk: DataChunk, mut arena: ColumnArena
    ) raises -> Series:
        """Input i over the chunk's rows as a column, the way a `Reducer`
        reads its input: the chunk's column, or what its expression
        wrote."""
        var dtype = self.types[i].dtype()
        if self.columns[i] >= 0:
            return to_series(chunk, self.columns[i], arena, "", dtype)
        return to_series(self.output, i, arena, "", dtype)

    def _by_address(
        mut self,
        s: Int,
        mut chunk: DataChunk,
        mut arena: ColumnArena,
        state: Int,
    ) raises:
        """State s, held by address: its owner (this sink's `Reducer`, or
        its buffer of input rows for an order-sensitive reduction) written
        into the state row once, as the one group's first ordinal; then
        the owner takes the chunk's rows, a buffer with their sequence
        numbers, so the finish replays every worker's rows in input
        order."""
        var slot = self.slots[s].copy()
        var ordered = slot.kind == _K_ORDERED
        var at = _words(state)
        if at[] == 0:
            at[] = UInt64(
                Int(Pointer(to=self.buffered[s])) if ordered else Int(
                    Pointer(to=self.owned[s])
                )
            )
            at[unsafe_offset=1] = 1
            at[unsafe_offset=2] = 0
        var n = chunk.count
        var dtype = self.types[s].dtype()
        if ordered:
            if self.vectors[s]:
                var format = self._format(s, chunk, arena)
                var storage = storage_physical(self.types[s])
                if self.buffered[s].add_vector(
                    format, n, dtype, storage, self.sequence
                ):
                    return
            var column = self._column(s, chunk, arena)
            self.buffered[s].add(
                column, List[Int](length=n, fill=0), self.sequence, 1
            )
            return
        self.owned[s].grow(1)
        var pair = self.owned[s].op == CORR or self.owned[s].op == COV
        if self.vectors[s]:
            # The state reads the input's vector in place: no column of the
            # chunk's rows is made.
            var format = self._format(s, chunk, arena)
            if pair:
                var second = self._format(slot.k, chunk, arena)
                var second_type = self.types[slot.k].dtype()
                self.owned[s].update_pair_vector(
                    format, second, n, dtype, second_type
                )
            else:
                self.owned[s].update_vector(format, n, dtype)
            return
        var ordinals = List[Int](length=n, fill=0)
        var column = self._column(s, chunk, arena)
        if pair:
            var second = self._column(slot.k, chunk, arena)
            self.owned[s].update_pair(column, second, 0, True, ordinals)
        else:
            self.owned[s].update(
                reducer_input(self.owned[s], column), 0, True, ordinals
            )

    def _scratch(mut self) -> Int:
        """The address of the table update's scratch vectors (values,
        validity and a second input's, `_update_states`)."""
        if len(self.scratch) == 0:
            self.scratch = List[UInt64](length=18 * _BATCH, fill=0)
        return Int(self.scratch.unsafe_ptr())

    def _after_filter(self, i: Int) -> Bool:
        """Whether input i is computed only at the rows its filter keeps
        (`_filtered`) rather than over the whole chunk: a filtered input
        computed in lanes."""
        return (
            i < len(self.slots)
            and (self.filter_columns[i] >= 0 or Bool(self.filters[i]))
            and Bool(self.expressions[i])
            and self.expressions[i].value().computes_rows()
        )

    def _column_rows(
        mut self, c: Int, mut chunk: DataChunk, mut arena: ColumnArena
    ) raises -> Tuple[Int, Int]:
        """The chunk rows a Boolean filter column keeps, true and valid:
        how many, and where they are. Selected once a chunk however many
        states the column filters."""
        for j in range(len(self.selected_columns)):
            if self.selected_columns[j] == c:
                return (
                    self.selected_counts[j],
                    Int(self.selected_rows[j].unsafe_ptr()),
                )
        var j = len(self.selected_columns)
        if len(self.selected_rows) <= j:
            self.selected_rows.append(List[UInt32](length=_BATCH, fill=0))
        var rows = Int(self.selected_rows[j].unsafe_ptr())
        var kept = select_true(chunk.unified(c, arena), chunk.count, rows)
        self.selected_columns.append(c)
        self.selected_counts.append(kept)
        return (kept, rows)

    def _filtered(
        mut self,
        s: Int,
        mut chunk: DataChunk,
        mut arena: ColumnArena,
        state: Int,
    ) raises:
        """State s updated from its input at the rows its filter keeps.
        The filter selects first; then the input is read at those rows, or,
        when computed, computed at only those rows, so it never sees (or
        raises for) a row the filter drops."""
        var n = chunk.count
        var after = self._after_filter(s)
        var format = UnifiedVectorFormat()
        if not after:
            format = self._format(s, chunk, arena)
        var kept: Int
        var rows: Int
        if self.filter_columns[s] >= 0:
            var c = self.filter_columns[s]
            if not after:
                var condition = chunk.unified(c, arena)
                if (
                    not condition.sel.is_set()
                    and condition.validity.all_valid()
                    and _flat_update(
                        self.slots[s], format, condition.data, n, state
                    )
                ):
                    return
            var found = self._column_rows(c, chunk, arena)
            kept = found[0]
            rows = found[1]
        else:
            rows = Int(self.kept.unsafe_ptr())
            kept = (
                self.filters[s]
                .value()
                .select(
                    chunk,
                    arena,
                    SelectionVector(),
                    n,
                    SelectionVector(rows),
                )
            )
        if kept == 0:
            return
        var selected: UnifiedVectorFormat
        if after:
            # The input computed at the kept rows only, as the first
            # `kept` values of its output column.
            self.output.count = kept
            self.expressions[s].value().write_rows(
                chunk, arena, self.output, s, SelectionVector(rows), kept
            )
            selected = self._format(s, chunk, arena)
            self.output.count = n
        else:
            var through = self.through.unsafe_ptr()
            var at = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=rows)
            for k in range(kept):
                through[unsafe_offset=k] = UInt32(
                    format.sel.get_index(Int(at[unsafe_offset=k]))
                )
            selected = UnifiedVectorFormat(
                SelectionVector(Int(through)),
                format.data,
                format.validity,
                format.physical,
            )
        if _simple_update(
            self.slots[s], selected, kept, state, self.sequence, rows
        ):
            return
        # A state the simple updates do not keep: the kept rows' vector
        # through the table's update.
        var one = List[AggregateFunction]()
        one.append(self.slots[s].copy())
        var lone = List[UnifiedVectorFormat]()
        lone.append(selected)
        _update_states(
            one,
            lone,
            0,
            kept,
            Pointer[Int, MutAnyOrigin](
                unsafe_from_address=Int(self.rows.unsafe_ptr())
            ),
            self.groups.states_at,
            self.sequence,
            Pointer[_ValueArena, MutAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self.arena))
            ),
            Int(self.discard.unsafe_ptr()),
            self._scratch(),
        )

    def _update(
        mut self,
        s: Int,
        mut chunk: DataChunk,
        mut arena: ColumnArena,
        format: UnifiedVectorFormat,
    ) raises:
        """State s through the aggregate table's update from its input's
        vector `format` (and a two-input reduction's second), every row to
        the one state row."""
        var n = chunk.count
        var slot = self.slots[s].copy()
        # The slot alone, its input first and a pair's second after it.
        var lone = List[UnifiedVectorFormat]()
        lone.append(format)
        if slot.kind == _K_COMOMENT:
            lone.append(self._format(slot.k, chunk, arena))
            slot.k = 1
        var one = List[AggregateFunction]()
        one.append(slot^)
        for lo in range(0, n, _BATCH):
            _update_states(
                one,
                lone,
                lo,
                min(_BATCH, n - lo),
                Pointer[Int, MutAnyOrigin](
                    unsafe_from_address=Int(self.rows.unsafe_ptr())
                ),
                self.groups.states_at,
                self.sequence,
                Pointer[_ValueArena, MutAnyOrigin](
                    unsafe_from_address=Int(Pointer(to=self.arena))
                ),
                Int(self.discard.unsafe_ptr()),
                self._scratch(),
            )

    def release(mut self) raises:
        """Free everything but the states and the inputs they point into,
        on the worker's own thread when its run ends; buffered input rows
        are made ready for the finish to read."""
        for s in range(len(self.slots)):
            if self.slots[s].kind == _K_ORDERED:
                self.buffered[s].prepare()
        self.expressions = List[Optional[VectorExpression]]()
        self.filters = List[Optional[VectorExpression]]()
        self.columns = List[Int]()
        self.filter_columns = List[Int]()
        self.output = DataChunk()
        self.scratch = List[UInt64]()
        self.kept = List[UInt32]()
        self.through = List[UInt32]()
        self.selected_rows = List[List[UInt32]]()
        self.rows = List[Int]()

    def combine_into(self, mut other: UngroupedSink) raises:
        """These states folded into `other`'s."""
        combine_states(
            self.slots,
            other.groups.at(0) + 8 * other.groups.states_at,
            self.groups.at(0) + 8 * self.groups.states_at,
        )
        other.count += self.count
        for column in self.held:
            other.held.append(column.copy())

    def combine(var self, mut combined: List[UngroupedSink]) raises:
        """These states into the global ones: the
        first worker's states are the global states, which take this
        worker's distinct tables too."""
        if len(combined) == 0:
            combined.append(self^)
            return
        self.combine_into(combined[0])
        while len(self.distinct) > 0:
            combined[0].distinct.append(self.distinct.pop(0))
        for slot in self.slots:
            if slot.by_address():
                var groups = _Groups(0, List[Bool](), 0, 1)
                var owned = List[Reducer]()
                var buffered = List[_OrderedBuffer]()
                swap(groups, self.groups)
                swap(owned, self.owned)
                swap(buffered, self.buffered)
                combined[0].kept_groups.append(groups^)
                combined[0].kept_owned.append(owned^)
                combined[0].kept_buffered.append(buffered^)
                return

    def distinct_tables(
        mut self, d: Int, count: Int
    ) raises -> List[AggregateSink]:
        """Distinct count `d`'s tables, every worker's, taken out of the
        global distinct state, which holds `count - d` tables per worker
        (the earlier counts' already taken): this count's is each
        worker's first. The first holds the sink's long strings too."""
        var tables = List[AggregateSink]()
        var rest = List[AggregateSink]()
        var i = 0
        while len(self.distinct) > 0:
            if i % (count - d) == 0:
                tables.append(self.distinct.pop(0))
            else:
                rest.append(self.distinct.pop(0))
            i += 1
        swap(self.distinct, rest)
        if len(tables) > 0:
            for column in self.held:
                tables[0].held.append(column.copy())
        return tables^

    def set_distinct(mut self, slot: Int, values: Int):
        """Write a distinct count's number of values into its state."""
        var state = self.groups.at(0) + 8 * self.groups.states_at
        _words(state + 8 * self.slots[slot].offset)[] = UInt64(values)


def distinct_values(
    mut tables: List[AggregateSink],
    layout: AggregateLayout,
    ignore_nulls: Bool,
) raises -> Int:
    """The distinct values every worker's distinct table (`layout`, the
    value its one key) holds together: their groups merged, a null value
    left out when `ignore_nulls`."""
    var groups = aggregate_finish(tables, layout, rows_only=True, ordered=False)
    return _counted_values(groups, ignore_nulls)


def _counted_values(groups: AggregateResult, ignore_nulls: Bool) -> Int:
    """The groups of a distinct table's finish, a null value left out when
    `ignore_nulls`."""
    var values = 0
    for p in range(len(groups.rows)):
        ref part = groups.rows[p]
        values += part.count()
        if ignore_nulls:
            for g in range(part.count()):
                if part.null(g) != 0:
                    values -= 1
    return values


def _chunk_morsels(values: Series) -> List[Int]:
    """(offset, length) pairs for a column's morsels (`morsel_ranges`)."""
    var ends = List[Int]()
    var end = 0
    for part in values.chunks():
        end += len(part)
        ends.append(end)
    return morsel_ranges(ends, configured_workers())


def distinct_count(values: Series, ignore_nulls: Bool) raises -> Int:
    """The distinct values of a column (`n_unique` over no groups): every
    row sunk, a morsel per worker at a time, into the worker's aggregate
    table of the values (the ungrouped aggregate's distinct table), whose
    groups are then merged (`distinct_values`). Every NaN is one value and
    -0.0 equals 0.0, as the table's key words make them; a null is one
    value unless `ignore_nulls`. The column's type must be one the table
    groups by (`key_supported`)."""
    var keys: List[Series] = [values.copy()]
    var layout = aggregate_layout(keys, List[Series](), List[ReducerSpec]())
    var ranges = _chunk_morsels(values)
    var workers = source_tasks(len(ranges) // 2, configured_workers())
    var tables = _sink_jobs(keys, List[Series](), layout, ranges, workers)
    return distinct_values(tables, layout, ignore_nulls)


def distinct_counts(
    values: Series, groups: List[Int], group_count: Int, ignore_nulls: Bool
) raises -> List[Int64]:
    """The distinct values of a column in each of `group_count` groups
    (`n_unique` by group; row r is in group `groups[r]`), counted in
    radix-partitioned tables: every row's (group, value) sunk, a
    morsel per worker at a time, into the worker's aggregate table of those
    pairs, whose merged groups are then counted into their group. Values
    compare as `distinct_count`'s do; a null is one value unless
    `ignore_nulls`."""
    if len(groups) != len(values):
        raise Error("distinct counts: one group per row")
    var ids = List[Int64](capacity=len(groups))
    for g in groups:
        ids.append(Int64(g))
    var keys: List[Series] = [Series("", Column[Int64](ids^)), values.copy()]
    var layout = aggregate_layout(keys, List[Series](), List[ReducerSpec]())
    var ranges = _chunk_morsels(values)
    var workers = source_tasks(len(ranges) // 2, configured_workers())
    var tables = _sink_jobs(keys, List[Series](), layout, ranges, workers)
    var pairs = aggregate_finish(tables, layout, rows_only=True, ordered=False)
    var counts = List[Int64](length=group_count, fill=0)
    for p in range(len(pairs.rows)):
        ref part = pairs.rows[p]
        for g in range(part.count()):
            # Key 1, the value, is null.
            if ignore_nulls and (part.null(g) >> 1) & 1 != 0:
                continue
            counts[Int(part.word(g, 0))] += 1
    return counts^


def _combine_integrals(
    layout: UngroupedLayout, mut sinks: List[UngroupedSink]
) raises -> Bool:
    ref slots = layout.layout.slots
    for slot in slots:
        if (
            slot.kind != _K_INT_SUM
            and slot.kind != _K_NARROW_SUM
            and slot.kind != _K_COUNT
        ):
            return False
    var rows = 0
    var packed = List[UInt64](capacity=3 * len(slots) * len(sinks))
    for i in range(len(sinks)):
        ref sink = sinks[i]
        rows += sink.count
        var words = _words(sink.groups.at(0) + 8 * sink.groups.states_at)
        for slot in slots:
            var at = words.unsafe_offset(slot.offset)
            packed.append(at[])
            packed.append(
                at[unsafe_offset=1] if slot.kind == _K_INT_SUM else UInt64(0)
            )
            packed.append(
                at[unsafe_offset=2] if slot.kind
                == _K_INT_SUM else at[unsafe_offset=1] if slot.kind
                == _K_NARROW_SUM else UInt64(0)
            )
    if not rows:
        return False
    var combine = layout.integral_combine.value()
    var merged = combine(
        packed,
        len(slots),
        layout.combine_observation,
        layout.device_memory_limit,
    )
    if len(merged) != 3 * len(slots):
        raise Error("Invalid number of combined integer aggregate states")
    var out_words = _words(
        sinks[0].groups.at(0) + 8 * sinks[0].groups.states_at
    )
    for i in range(len(slots)):
        ref slot = slots[i]
        var at = out_words.unsafe_offset(slot.offset)
        at[] = merged[3 * i]
        if slot.kind == _K_INT_SUM:
            at[unsafe_offset=1] = merged[3 * i + 1]
            at[unsafe_offset=2] = merged[3 * i + 2]
        elif slot.kind == _K_NARROW_SUM:
            at[unsafe_offset=1] = merged[3 * i + 2]
    sinks[0].count = rows
    return True


struct UngroupedFinish(Movable, Rounds):
    """The ungrouped reductions' finish as rounds of tasks (`next_round`,
    `round_task`): every worker's states combined into the global ones,
    then each distinct count's tables (every worker's) finished into the
    input's distinct values, one count after another, each an aggregate
    table's finish (`AggregateFinish`) whose groups are the values, and
    the one row made from the states once `next_round` returns 0
    (`frame`)."""

    var shared: ArcPointer[UngroupedLayout]
    var sinks: List[UngroupedSink]
    # The distinct count whose table finishes (`table`), and how many.
    var at: Int
    var count: Int
    var table: List[AggregateFinish]
    var frame: DataFrame

    def __init__(
        out self,
        shared: ArcPointer[UngroupedLayout],
        var sinks: List[UngroupedSink],
    ) raises:
        self.shared = shared
        self.sinks = List[UngroupedSink]()
        if (
            shared[].integral_combine
            and sinks
            and _combine_integrals(shared[], sinks)
        ):
            self.sinks.append(sinks.pop(0))
        else:
            while len(sinks) > 0:
                sinks.pop(0).combine(self.sinks)
        self.at = 0
        self.count = len(shared[].layout.distinct)
        self.table = List[AggregateFinish]()
        self.frame = DataFrame(List[Series](), height=0)

    def next_round(mut self) raises -> Int:
        ref layout = self.shared[].layout
        while len(self.sinks) > 0 and self.at < self.count:
            if len(self.table) == 0:
                self.table.append(
                    AggregateFinish(
                        self.sinks[0].distinct_tables(self.at, self.count),
                        layout.distinct_layout(self.at),
                        rows_only=True,
                        ordered=False,
                    )
                )
            var tasks = self.table[0].next_round()
            if tasks > 0:
                return tasks
            var done = self.table.pop()
            var slot = layout.distinct[self.at]
            self.sinks[0].set_distinct(
                slot,
                _counted_values(
                    done.result, layout.templates[slot].integer != 0
                ),
            )
            _ = done^
            self.at += 1
        self.frame = _ungrouped_row(self.shared[], self.sinks)
        self.sinks = List[UngroupedSink]()
        return 0

    def round_task(mut self, task: Int) raises:
        self.table[0].round_task(task)


def ungrouped_finish(
    shared: ArcPointer[UngroupedLayout], var sinks: List[UngroupedSink]
) raises -> DataFrame:
    """Every worker's states combined and finalized into one row, the
    finish's rounds run here (`UngroupedFinish`)."""
    var finish = UngroupedFinish(shared, sinks^)
    run_rounds(finish)
    return finish.frame.copy()


def _ungrouped_row(
    shared: UngroupedLayout, mut sinks: List[UngroupedSink]
) raises -> DataFrame:
    """The one row of the combined states, their distinct counts written."""
    if len(sinks) == 0:
        return shared.template().finish()
    if sinks[0].count == 0:
        # No row survived: the reductions of an empty frame.
        return shared.template().finish()
    var all_held = List[List[Series]]()
    all_held.append(sinks[0].held.copy())
    var held = _HeldBuffers(all_held)
    var states = List[Reducer](capacity=len(sinks[0].slots))
    for s in range(len(sinks[0].slots)):
        var one = _Finalizer(
            sinks[0].slots[s], shared.layout.templates[s], 1, held
        )
        one.scan(sinks[0].groups, 0, 1, held)
        states.append(one^.reducer())
    var reduction = _StreamReduction(
        keys=DataFrame(List[Series](), height=1),
        states=states^,
        names=shared.names,
        dtypes=shared.dtypes,
        outputs=shared.outputs,
        grouped=False,
        firsts=[0],
        rows=sinks[0].count,
    )
    var result = reduction.finish()
    _ = held^
    return result^


def _flat_update(
    slot: AggregateFunction,
    format: UnifiedVectorFormat,
    flags: Int,
    count: Int,
    state: Int,
) -> Bool:
    """A flat vector with every row valid folded into a count or sum
    state a SIMD block at a time, each row kept where its byte at `flags`
    is set (an aggregate filter's flat Boolean vector; 0 keeps every row).
    False for any other vector or state. Integer sums take inputs of at
    most 32 bits, whose 2048-row totals fit 64-bit lanes."""
    if format.sel.is_set() or not format.validity.all_valid():
        return False
    var kind = slot.kind
    var at = _words(state)
    if kind == _K_COUNT:
        if flags == 0:
            at[] += UInt64(count)
        else:
            at[] += UInt64(_kept_rows(flags, count))
        return True
    if kind != _K_FLOAT_SUM and kind != _K_INT_SUM and kind != _K_NARROW_SUM:
        return False
    comptime for k in range(len(_NUMERIC_STORAGE)):
        comptime D = _NUMERIC_STORAGE[k]
        comptime if D.is_floating_point() or (
            D.is_integral() and size_of[Scalar[D]]() <= 4
        ):
            if format.physical == physical_of[D]():
                var seen = count if flags == 0 else _kept_rows(flags, count)
                comptime if D.is_floating_point():
                    var total = _block_sum[D, DType.float64](
                        format.data, flags, count
                    )
                    at[] = bitcast[DType.uint64](
                        bitcast[DType.float64](at[]) + total
                    )
                    at[unsafe_offset=1] += UInt64(seen)
                else:
                    var total = _block_sum[D, DType.int64](
                        format.data, flags, count
                    )
                    if kind == _K_NARROW_SUM:
                        at[] += bitcast[DType.uint64](total)
                        at[unsafe_offset=1] += UInt64(seen)
                    elif kind == _K_INT_SUM:
                        var sum = (
                            UInt128(at[unsafe_offset=1]) << 64
                        ) | UInt128(at[])
                        sum += bitcast[DType.uint128](
                            total.cast[DType.int128]()
                        )
                        at[] = UInt64(sum)
                        at[unsafe_offset=1] = UInt64(sum >> 64)
                        at[unsafe_offset=2] += UInt64(seen)
                    else:
                        return False
                return True
    return False


def _kept_rows(flags: Int, count: Int) -> Int:
    """How many of `count` bytes at `flags` are set."""
    comptime W = 32
    var bytes = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=flags)
    var total = SIMD[DType.uint32, W](0)
    var k = 0
    while k + W <= count:
        total += (
            bytes.unsafe_offset(k)
            .unsafe_load[width=W]()
            .ne(0)
            .cast[DType.uint32]()
        )
        k += W
    var kept = Int(total.reduce_add())
    while k < count:
        kept += Int(bytes[unsafe_offset=k] != 0)
        k += 1
    return kept


def _block_sum[
    D: DType, A: DType
](data: Int, flags: Int, count: Int) -> Scalar[A]:
    """The sum, in type A, of `count` values at `data`, only those whose
    byte at `flags` is set when `flags` is not 0."""
    comptime W = 8
    var values = Pointer[Scalar[D], MutAnyOrigin](unsafe_from_address=data)
    var bytes = optional_pointer[UInt8](flags)
    var total = SIMD[A, W](0)
    var k = 0
    if flags == 0:
        while k + W <= count:
            total += values.unsafe_offset(k).unsafe_load[width=W]().cast[A]()
            k += W
    else:
        while k + W <= count:
            var x = values.unsafe_offset(k).unsafe_load[width=W]().cast[A]()
            var keep = (
                bytes.unsafe_value()
                .unsafe_offset(k)
                .unsafe_load[width=W]()
                .ne(0)
            )
            total += keep.select(x, SIMD[A, W](0))
            k += W
    var result = total.reduce_add()
    while k < count:
        if flags == 0 or bytes.unsafe_value()[unsafe_offset=k] != 0:
            result += values[unsafe_offset=k].cast[A]()
        k += 1
    return result


def _simple_update(
    slot: AggregateFunction,
    format: UnifiedVectorFormat,
    count: Int,
    state: Int,
    first: Int,
    selected_rows: Int = 0,
) raises -> Bool:
    """A vector's `count` rows folded into one state: counts, sums, decimal sums and numeric extremes,
    accumulated in registers and stored once. False for any other state
    or input, which the caller updates through the table's update."""
    if _flat_update(slot, format, 0, count, state):
        return True
    var kind = slot.kind
    var at = _words(state)
    var sel = format.sel
    var validity = format.validity
    if kind == _K_COUNT or kind == _K_NULLS:
        var valid = count
        if not validity.all_valid():
            valid = 0
            for i in range(count):
                if validity.row_is_valid_unsafe(sel.get_index(i)):
                    valid += 1
        at[] += UInt64(valid if kind == _K_COUNT else count - valid)
        return True
    if kind == _K_DECIMAL_SUM and format.physical == PHYSICAL_UINT128:
        # By their bits (`add_total`).
        _decimal_update[DType.int128](slot, format, count, at)
        return True
    if kind == _K_DECIMAL_SUM:
        comptime for k in range(len(_NUMERIC_STORAGE)):
            comptime D = _NUMERIC_STORAGE[k]
            comptime if D.is_integral() and D.is_signed():
                if format.physical == physical_of[D]():
                    _decimal_update[D](slot, format, count, at)
                    return True
        return False
    if (
        kind == _K_INT_SUM
        or kind == _K_NARROW_SUM
        or kind == _K_FLOAT_SUM
        or kind == _K_MIN
        or kind == _K_MAX
    ):
        comptime for k in range(len(_NUMERIC_STORAGE)):
            comptime D = _NUMERIC_STORAGE[k]
            comptime if not is_wide(D):
                if format.physical == physical_of[D]():
                    _numeric_update[D](
                        slot, format, count, at, first, selected_rows
                    )
                    return True
    return False


def _decimal_update[
    D: DType
](
    slot: AggregateFunction,
    format: UnifiedVectorFormat,
    count: Int,
    at: Pointer[UInt64, MutAnyOrigin],
) raises:
    """Unscaled decimal values into a 128-bit total and count, the total
    held to the result's precision on every add (as `_update_decimal`)."""
    var values = format.values[D]()
    var sel = format.sel
    var validity = format.validity
    var all_valid = validity.all_valid()
    var limit = precision_limit(slot.dtype.precision())
    var total = bitcast[DType.int128](
        (UInt128(at[unsafe_offset=1]) << 64) | UInt128(at[])
    )
    var seen = 0
    for i in range(count):
        var r = sel.get_index(i)
        if not all_valid and not validity.row_is_valid_unsafe(r):
            continue
        total = add_total(
            total,
            values[unsafe_offset=r].cast[DType.int128](),
            limit,
            slot.dtype,
        )
        seen += 1
    var word = bitcast[DType.uint128](total)
    at[] = UInt64(word)
    at[unsafe_offset=1] = UInt64(word >> 64)
    at[unsafe_offset=2] += UInt64(seen)


def _numeric_update[
    D: DType
](
    slot: AggregateFunction,
    format: UnifiedVectorFormat,
    count: Int,
    at: Pointer[UInt64, MutAnyOrigin],
    first: Int,
    selected_rows: Int,
):
    """Numeric values into a sum (128-bit, narrow or float) or an extreme
    (best, flags, and for a floating zero winner its source position).
    When a filter compacts values, `selected_rows` provides their positions
    before compaction."""
    var values = format.values[D]()
    var sel = format.sel
    var validity = format.validity
    var all_valid = validity.all_valid()
    var kind = slot.kind
    if kind == _K_MIN or kind == _K_MAX:
        var is_max = kind == _K_MAX
        var flags = at[unsafe_offset=1]
        comptime if D.is_floating_point():
            var best = bitcast[DType.float64](at[])
            var zero_row = at[unsafe_offset=2]
            var rows = optional_pointer[UInt32](selected_rows)
            for i in range(count):
                var r = sel.get_index(i)
                if not all_valid and not validity.row_is_valid_unsafe(r):
                    continue
                var x = Float64(values[unsafe_offset=r])
                if isnan(x):
                    flags |= 2
                    continue
                var position = UInt64(
                    rows.unsafe_value()[unsafe_offset=i]
                ) if selected_rows else UInt64(i)
                var row = UInt64(first) + position
                if (
                    flags & 1 == 0
                    or (is_max and x > best)
                    or (not is_max and x < best)
                    or (x == 0 and best == 0 and row < zero_row)
                ):
                    best = x
                    flags |= 1
                    if x == 0:
                        zero_row = row
            at[] = bitcast[DType.uint64](best)
            at[unsafe_offset=2] = zero_row
        else:
            var best = bitcast[DType.int64](at[])
            for i in range(count):
                var r = sel.get_index(i)
                if not all_valid and not validity.row_is_valid_unsafe(r):
                    continue
                var x = _canonical_int[D](values[unsafe_offset=r])
                if (
                    flags & 1 == 0
                    or (is_max and x > best)
                    or (not is_max and x < best)
                ):
                    best = x
                    flags |= 1
            at[] = bitcast[DType.uint64](best)
        at[unsafe_offset=1] = flags
        return
    var seen = 0
    if kind == _K_FLOAT_SUM:
        var total = bitcast[DType.float64](at[])
        for i in range(count):
            var r = sel.get_index(i)
            if not all_valid and not validity.row_is_valid_unsafe(r):
                continue
            total += Float64(values[unsafe_offset=r])
            seen += 1
        at[] = bitcast[DType.uint64](total)
        at[unsafe_offset=1] += UInt64(seen)
        return
    if kind == _K_NARROW_SUM:
        var total = Int64(0)
        for i in range(count):
            var r = sel.get_index(i)
            if not all_valid and not validity.row_is_valid_unsafe(r):
                continue
            total += values[unsafe_offset=r].cast[DType.int64]()
            seen += 1
        at[] += bitcast[DType.uint64](total)
        at[unsafe_offset=1] += UInt64(seen)
        return
    var total = Int128(0)
    for i in range(count):
        var r = sel.get_index(i)
        if not all_valid and not validity.row_is_valid_unsafe(r):
            continue
        total += values[unsafe_offset=r].cast[DType.int128]()
        seen += 1
    var sum = (UInt128(at[unsafe_offset=1]) << 64) | UInt128(at[])
    sum += bitcast[DType.uint128](total)
    at[] = UInt64(sum)
    at[unsafe_offset=1] = UInt64(sum >> 64)
    at[unsafe_offset=2] += UInt64(seen)
