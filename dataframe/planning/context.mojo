"""Shared query state and runtime ports supplied by the public API."""
from dataframe.planning.node_builders import (
    _frame_scan_node,
)
from dataframe.execution_report import (
    ExecutionReport,
)
from dataframe.execution_observation import DeviceObservation, IntegralCombine
from dataframe.execution_settings import (
    ExecutionSettings,
    DefaultDeviceMemoryLimit,
)
from dataframe.frame import (
    DataFrame,
)
from dataframe.vector.selection_batches import SelectionBatches
from dataframe.io.csv import (
    CsvSchema,
)
from dataframe.joins.hash_table import (
    JoinHashTable,
)
from dataframe.joins.join_filter import (
    PushedJoinFilters,
)
from dataframe.planning.model import (
    HANDOFF_OFF,
    PlanNode,
    SCAN_FRAME,
)
from std.collections import (
    Dict,
    Optional,
)
from std.atomic import Atomic
from std.memory import (
    ArcPointer,
)


@fieldwise_init
struct RetainedReduction(Movable):
    var key: String
    # Probe frame slot when the ordinary collect already chose streaming CPU.
    # A negative value requests the complete comparison, including diagnostics.
    var streaming_probe_slot: Int


struct FrameSlots(Copyable, Movable, Sized):
    """Share source frames across plan and job copies. Copying a reference
    avoids cloning every table's column metadata for every worker. The
    frames remain alive for the plan's lifetime."""

    var _shared: ArcPointer[List[DataFrame]]

    def __init__(out self, var frames: List[DataFrame]):
        self._shared = ArcPointer(frames^)

    def __len__(self) -> Int:
        return len(self._shared[])

    def __getitem__(self, slot: Int) -> ref[MutAnyOrigin] DataFrame:
        """The table in `slot`, to read: no plan changes a table in place."""
        debug_assert(0 <= slot < len(self._shared[]), "frame slot out of range")
        return Pointer[DataFrame, MutAnyOrigin](
            unsafe_from_address=Int(
                self._shared[].unsafe_ptr().unsafe_offset(slot)
            )
        )[]

    def replace(mut self, slot: Int, var frame: DataFrame):
        """Replace a plan input without modifying any other plan's sources."""
        if self._shared.count() > 1:
            self._shared = ArcPointer(self._shared[].copy())
        self._shared[][slot] = frame^

    def append(mut self, var frame: DataFrame):
        """Add a slot, copying the list first if another plan shares it."""
        if self._shared.count() > 1:
            self._shared = ArcPointer(self._shared[].copy())
        self._shared[].append(frame^)


struct _ResidentLayout(Movable):
    """The provider's immutable keys for one complete resident pipeline."""

    var source: FrameSlots
    var eligibility: Atomic[Int64]
    var state: Atomic[Int64]
    var keys: Tuple[String, String]

    def __init__(out self, source: FrameSlots):
        self.source = source.copy()
        self.eligibility = Atomic[Int64](0)
        self.state = Atomic[Int64](0)
        self.keys = (String(), String())

    def stable(self, frame: DataFrame) -> Bool:
        var known = self.eligibility.load()
        if known:
            return known == 1
        var allowed = True
        for column in frame._columns:
            if not column._stable_placement_values():
                allowed = False
                break
        Pointer(to=self.eligibility).unsafe_mut_cast[True]()[].store(
            Int64(1 if allowed else 2)
        )
        return allowed

    def accepts_input(self, frames: FrameSlots) -> Bool:
        """A cut may reorder or project the input columns. Every column
        retained must still be the exact source view, including saved codes.
        A new source or an intermediate result gets a fresh analysis."""
        if len(frames) != 1:
            return False
        if frames._shared.ptr() == self.source._shared.ptr():
            return True
        ref original = self.source[0]
        ref effective = frames[0]
        if (
            original.height() != effective.height()
            or effective.width() > original.width()
        ):
            return False
        for i in range(effective.width()):
            ref current = effective._columns[i]
            var k = i
            if original._columns[k]._name != current._name:
                try:
                    k = original._index(current._name)
                except:
                    return False
            if not original._columns[k]._same_placement_view(current):
                return False
        return True

    def lookup(self) -> Optional[Tuple[String, String]]:
        if self.state.load() == 2:
            return self.keys.copy()
        return None

    def publish(self, keys: Tuple[String, String]):
        # Concurrent callers may independently derive the same keys. Publish
        # once, after all fallible work, without serializing their analysis.
        var state = Pointer(to=self.state).unsafe_mut_cast[True]()
        var empty = Int64(0)
        if state[].compare_exchange(empty, 1):
            Pointer(to=self.keys).unsafe_mut_cast[True]()[] = keys.copy()
            state[].store(2)


struct _PlanNodeStorage(Movable):
    """The graph owns a placement cell only after a backend asks to use it."""

    var nodes: List[PlanNode]
    var logical: Bool
    var initialized: Atomic[Int64]
    var layout: Optional[ArcPointer[_ResidentLayout]]

    def __init__(out self, var nodes: List[PlanNode]):
        self.nodes = nodes^
        self.logical = False
        self.initialized = Atomic[Int64](0)
        self.layout = None

    def _single_resident_source(self) -> Bool:
        if len(self.nodes) < 2:
            return False
        ref scan = self.nodes[0]
        if scan.kind != SCAN_FRAME or scan.source_slot() != 0:
            return False
        for i in range(1, len(self.nodes)):
            if self.nodes[i].right >= 0 or self.nodes[i].left != i - 1:
                return False
        return True

    def resident_layout(
        self, frames: FrameSlots
    ) -> Optional[ArcPointer[_ResidentLayout]]:
        if not self.logical or len(frames) != 1:
            return None
        var state = Pointer(to=self.initialized).unsafe_mut_cast[True]()
        if state[].load() != 2:
            var empty = Int64(0)
            if state[].compare_exchange(empty, 1):
                # A final unary operator can follow a join or a file scan.
                # Check the complete logical spine once, on provider demand.
                if self._single_resident_source():
                    Pointer(to=self.layout).unsafe_mut_cast[
                        True
                    ]()[] = ArcPointer(_ResidentLayout(frames))
                state[].store(2)
            else:
                while state[].load() != 2:
                    pass
        if (
            self.layout
            and self.layout.value()[].source._shared.ptr()
            == frames._shared.ptr()
        ):
            return self.layout.copy()
        return None


struct PlanNodes(Copyable, Movable, Sized):
    """A plan's nodes, shared by its copies until one changes them.

    Scheduling and running a query copies its plan many times, once per
    pipeline that keeps its own memo or filters, while almost none of the
    copies change a node. Copying every node (its expressions and names)
    for each made those copies cost more than the planning they serve.
    A copy shares the nodes instead; the first change made through a copy
    whose nodes are still shared copies them for that copy alone. Any
    access through a mutable plan counts as a change, so a read through a
    `var` or `mut` plan may copy once; reads through a read-only plan never
    do."""

    var _shared: ArcPointer[_PlanNodeStorage]

    @implicit
    def __init__(out self, var nodes: List[PlanNode]):
        self._shared = ArcPointer(_PlanNodeStorage(nodes^))

    def __init__(out self):
        self._shared = ArcPointer(_PlanNodeStorage(List[PlanNode]()))

    def __len__(self) -> Int:
        return len(self._shared[].nodes)

    def _own(mut self):
        """Make the nodes this plan's alone before a change."""
        if self._shared.count() > 1:
            self._shared = ArcPointer(
                _PlanNodeStorage(self._shared[].nodes.copy())
            )
        elif self._shared[].logical:
            # A graph edited through a unique handle also loses its binding.
            self._shared[].logical = False
            self._shared[].layout = None
            self._shared[].initialized.store(0)

    def __getitem__(ref self, index: Int) -> ref[self] PlanNode:
        comptime if origin_of(self).mut:
            Pointer[Self, MutAnyOrigin](
                unsafe_from_address=Int(Pointer(to=self))
            )[]._own()
        debug_assert(
            0 <= index < len(self._shared[].nodes), "plan node out of range"
        )
        return Pointer[PlanNode, origin_of(self)](
            unsafe_from_address=Int(
                self._shared[].nodes.unsafe_ptr().unsafe_offset(index)
            )
        )[]

    def list(self) -> ref[ImmAnyOrigin] List[PlanNode]:
        """Every node, to read."""
        return Pointer[List[PlanNode], ImmAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self._shared[].nodes))
        )[]

    def __iter__(self) -> type_of(self.list().__iter__()):
        """The nodes in order, to read."""
        return self.list().__iter__()

    def append(mut self, var node: PlanNode, logical: Bool = False):
        self._own()
        self._shared[].nodes.append(node^)
        self._shared[].logical = logical

    def pop(mut self) -> PlanNode:
        self._own()
        return self._shared[].nodes.pop()

    def swap_elements(mut self, i: Int, j: Int):
        self._own()
        self._shared[].nodes.swap_elements(i, j)


struct FinishAbove(Movable):
    """Row-local nodes over an aggregate, for its finish to run: `above`
    in plan order from the node reading the aggregate at `node` (grouped
    by `keys`) up. `applied` is set once the aggregate's pipeline has run
    them, and its result is then theirs."""

    var node: Int
    var keys: List[String]
    var above: List[Int]
    var applied: Bool

    def __init__(
        out self, node: Int, var keys: List[String], var above: List[Int]
    ):
        self.node = node
        self.keys = keys^
        self.above = above^
        self.applied = False


struct _ReadyIndex(Copyable, Movable):
    """A prefetched build side's hash table, the keys it hashes and the
    join type it was finished for (`finish_build`), and whether the build's
    rows are only in the table (`rows_only`: its pipeline sank them there,
    and its prefetched result is the build's columns, empty)."""

    var keys: List[String]
    var how: Int
    var index: JoinHashTable
    var rows_only: Bool

    def __init__(
        out self,
        keys: List[String],
        how: Int,
        var index: JoinHashTable,
        rows_only: Bool = False,
    ):
        self.keys = keys.copy()
        self.how = how
        self.index = index^
        self.rows_only = rows_only


struct SharedResults(Movable):
    """The results of a query's shared subplans, by id. A shared
    subplan's pipeline writes its result once, and every pipeline that
    scans it depends on that pipeline, so no scan reads one early.
    Planning never reads a result: only the rows estimated for it."""

    var frames: List[DataFrame]
    var rows: List[Int]
    var ready: List[Bool]

    def __init__(out self):
        self.frames = List[DataFrame]()
        self.rows = List[Int]()
        self.ready = List[Bool]()


struct QueryContext(Copyable, Deinitable, Movable):
    """Plan storage and per-run state, with explicit runtime ports."""

    var _nodes: PlanNodes
    var _frames: FrameSlots
    var _schemas: List[Optional[CsvSchema]]
    # Observed execution counters (#439), attached by `profile` and shared
    # by every copy of the plan made while it runs; None otherwise.
    var _report: Optional[ArcPointer[ExecutionReport]]
    var _report_node_base: Int
    # None leaves configuration to the provider; an explicit -1 is unlimited.
    var _device_memory_limit: Optional[Int]
    var _default_device_memory_limit: Optional[
        ArcPointer[DefaultDeviceMemoryLimit]
    ]
    var _device_observation: Optional[ArcPointer[DeviceObservation]]
    var _reported_materializations: List[Int]
    # For a frame slot holding a shared subplan's result: the rows of the
    # table that subplan narrowed, so the join order still sees how
    # selective it is (`_spine_rows`, `_selectivity`).
    var _origin_rows: Dict[Int, Int]
    # Estimated distinct counts by column for a frame slot holding a
    # materialized subplan. Preserve these estimates so consumers can plan
    # without scanning the retained result.
    var _materialized_distinct: Dict[Int, Dict[String, Int]]
    # The query's shared subplan results, shared by every copy of the
    # plan made while it runs; None when nothing is shared.
    var _shared: Optional[ArcPointer[SharedResults]]
    # For a frame slot standing for a shared subplan's result: its id in
    # `_shared`. The slot itself holds the result's columns with no rows.
    var _shared_slots: Dict[Int, Int]
    # Frame slots holding a result this run computed: an input pipeline's
    # output that a stream then reads as its source. Such a frame is read
    # once, by that stream, so it carries no vector statistics: a pass to
    # compute them would cost as much as the reading it might skip.
    var _computed_slots: List[Int]
    # Provider-neutral envelope on dispatch copies; user plans stay unchanged.
    var _accelerator_settings: Optional[ExecutionSettings]
    # Memoize empty schemas while optimizer passes inspect names and types.
    # Clear the memo whenever a rewrite changes the graph, preventing stale
    # schema answers.
    var _schema_memo: Optional[ArcPointer[Dict[Int, DataFrame]]]
    # Results computed ahead of the node that reads them, by node: a
    # stream's breaker inputs run at once before its joins build
    # (`_prefetch_breakers`), and `_execute` takes each result out once.
    # Shared by the copies a run makes; None outside `collect`.
    var _prefetched: Optional[ArcPointer[Dict[Int, DataFrame]]]
    # The hash indexes made with prefetched build sides, by node, beside
    # the frames in `_prefetched`; the stream takes one with its frame.
    var _prefetched_indexes: Optional[ArcPointer[Dict[Int, _ReadyIndex]]]
    # How `_execute` offers nodes to the accelerator provider, which may run
    # them on the columns the CPU computed below (`_handoff_region`):
    # HANDOFF_OFF, HANDOFF_FORCED (every node the provider supports, for
    # engine="accel"), or HANDOFF_AUTO (where measured costs favor it).
    var _handoff: Int
    # Price the CPU producer and its retained-input reducer as one physical unit.
    # Its provider can carry the layout priced by this collect into execution.
    var _retained_reduction: Optional[ArcPointer[RetainedReduction]]
    # Mark an already-optimized plan so collecting an extracted shared subtree
    # does not optimize it a second time outside its original context.
    var _optimized: Bool
    # Nodes over an aggregate this run's stream of it may run in the
    # aggregate's finish (`_row_steps_above`); None otherwise.
    var _finish_above: Optional[ArcPointer[FinishAbove]]
    # Join build keys pushed through an aggregate's group keys into its
    # input (`plan_push_filters_through_aggregate`); None otherwise.
    var _pushed_filters: Optional[ArcPointer[PushedJoinFilters]]
    # A node whose stream was scheduled and declined to run it
    # (`_StreamProbe.finalize`): `_execute` runs its operator directly.
    var _declined: Int

    var _executor: def(
        QueryContext, Int, Bool, Bool, Int
    ) raises thin -> DataFrame
    var _collector: def(QueryContext, Bool, Bool, Int) raises thin -> DataFrame
    var _supports: def(QueryContext) thin -> Bool
    var _estimate: def(QueryContext, Int) thin -> Tuple[String, Float64]
    var _handoff_execute: def(QueryContext) raises thin -> DataFrame
    # Optional runtime ports for an owned batch handoff. A runtime installs
    # these on its dispatch copy; other providers keep the column ports.
    var _selection_supports: def(QueryContext) thin -> Bool
    var _selection_execute: def(
        QueryContext, SelectionBatches
    ) raises thin -> Optional[DataFrame]
    var _integral_combine: Optional[IntegralCombine]
    var _integral_node: Int
    var _selection_node: Int
    var _selection_output: Optional[ArcPointer[SelectionBatches]]

    def __init__(
        out self,
        var nodes: List[PlanNode],
        var frames: List[DataFrame],
        var schemas: List[Optional[CsvSchema]],
        executor: def(
            QueryContext, Int, Bool, Bool, Int
        ) raises thin -> DataFrame,
        collector: def(QueryContext, Bool, Bool, Int) raises thin -> DataFrame,
        supports: def(QueryContext) thin -> Bool,
        estimate: def(QueryContext, Int) thin -> Tuple[String, Float64],
        handoff_execute: def(QueryContext) raises thin -> DataFrame,
    ):
        self._nodes = PlanNodes(nodes^)
        self._frames = FrameSlots(frames^)
        self._schemas = schemas^
        self._report = None
        self._report_node_base = 0
        self._device_memory_limit = None
        self._default_device_memory_limit = None
        self._device_observation = None
        self._reported_materializations = List[Int]()
        self._origin_rows = Dict[Int, Int]()
        self._materialized_distinct = Dict[Int, Dict[String, Int]]()
        self._shared = None
        self._shared_slots = Dict[Int, Int]()
        self._computed_slots = List[Int]()
        self._accelerator_settings = None
        self._schema_memo = None
        self._prefetched = None
        self._prefetched_indexes = None
        self._retained_reduction = None
        self._handoff = HANDOFF_OFF
        self._optimized = False
        self._finish_above = None
        self._pushed_filters = None
        self._declined = -1
        self._executor = executor
        self._collector = collector
        self._supports = supports
        self._estimate = estimate
        self._handoff_execute = handoff_execute
        self._selection_supports = _no_selection_supports
        self._selection_execute = _no_selection_execute
        self._integral_combine = None
        self._integral_node = -1
        self._selection_node = -1
        self._selection_output = None

    def prepare_default_device_memory_limit(mut self):
        if (
            not self._device_memory_limit
            and not self._default_device_memory_limit
        ):
            self._default_device_memory_limit = ArcPointer(
                DefaultDeviceMemoryLimit()
            )

    def device_memory_limit(self) -> Int:
        return (
            self._device_memory_limit.value() if self._device_memory_limit else -1
        )

    def with_input(self, frame: DataFrame) -> Self:
        var result = Self(
            [_frame_scan_node(slot=0)],
            [frame.copy()],
            [Optional[CsvSchema]()],
            self._executor,
            self._collector,
            self._supports,
            self._estimate,
            self._handoff_execute,
        )
        result._integral_combine = self._integral_combine
        result._selection_supports = self._selection_supports
        result._selection_execute = self._selection_execute
        result._device_memory_limit = self._device_memory_limit
        result._default_device_memory_limit = self._default_device_memory_limit
        result._device_observation = self._device_observation
        return result^

    def push(self, var node: PlanNode) -> Self:
        var result = self.copy()
        node.left = len(result._nodes) - 1
        result._nodes.append(node^)
        return result^

    def _execute(
        self,
        index: Int,
        empty: Bool,
        streaming: Bool = False,
        batch_size: Int = 65536,
    ) raises -> DataFrame:
        return self._executor(self, index, empty, streaming, batch_size)

    def _collect(
        self,
        *,
        optimize: Bool,
        streaming: Bool,
        batch_size: Int,
    ) raises -> DataFrame:
        return self._collector(self, optimize, streaming, batch_size)


def _no_selection_supports(plan: QueryContext) -> Bool:
    _ = plan
    return False


def _no_selection_execute(
    plan: QueryContext, batches: SelectionBatches
) raises -> Optional[DataFrame]:
    _ = plan
    _ = batches
    return None


def plan_shared_id(self: QueryContext, slot: Int) -> Int:
    """The shared subplan whose result frame slot `slot` stands for; -1
    for a slot holding a table."""
    if len(self._shared_slots) == 0:
        return -1
    return self._shared_slots.get(slot, -1)


def plan_computed_slot(self: QueryContext, slot: Int) -> Bool:
    """Whether frame slot `slot` holds a result the query computes rather
    than a table it reads: a shared subplan's, or an input pipeline's
    (`_computed_slots`)."""
    return plan_shared_id(self, slot) >= 0 or slot in self._computed_slots


def plan_slot_rows(self: QueryContext, slot: Int) -> Int:
    """Rows of the table in `slot` as planning knows them: a table's
    height, or the rows estimated for a shared subplan's result (-1
    when there is no estimate), which is not computed while planning."""
    var id = plan_shared_id(self, slot)
    if id >= 0:
        return self._shared.value()[].rows[id]
    return self._frames[slot].height()


def plan_slot_table(self: QueryContext, slot: Int) raises -> DataFrame:
    """The table a scan of `slot` reads when it runs: a shared subplan's
    result once its pipeline has written it."""
    var id = plan_shared_id(self, slot)
    if id < 0:
        return self._frames[slot].copy()
    ref results = self._shared.value()[]
    if not results.ready[id]:
        raise Error("a shared subplan's result was read before it was made")
    return results.frames[id].copy()


def _context_supports(plan: QueryContext) -> Bool:
    return plan._supports(plan)


def _context_estimate(plan: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return plan._estimate(plan, rows)


def _context_handoff(plan: QueryContext) raises -> DataFrame:
    return plan._handoff_execute(plan)
