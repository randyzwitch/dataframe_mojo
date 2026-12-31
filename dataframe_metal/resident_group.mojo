"""Group snapshot columns without materializing the input frame."""
from std.utils import Variant
from dataframe import DataFrame, DataType, Expr, LazyFrame, Series
from dataframe.frame import concat
from dataframe.execution_settings import DEVICE_MEMORY_BUDGET_ERROR
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .group_finish import append_group_values
from .group_general_reduce import dispatch_general
from .group_layout import GENERAL_TABLE_LIMIT, GROUP_CAPACITY_RETRY
from .group_output import group_order
from .group_partials import GroupedPartials
from .group_plan import GroupedComposition, plan_grouped
from .resident_payload import read_selected
from .moment_plan import plan_moments, MomentPlan
from max.gpu.host import DeviceBuffer
from std.memory import ArcPointer
from .resident_text import ResidentText
from .accelerator.gpu.target import METAL_SIMD32
from .accelerator.gpu.erased_input import NumericView, resident_group_view
from .group_key_format import TEXT_KEY_TAG
from .resident_plan import resident_region, masked_region
from .resident_predicate import (
    ResidentPredicate,
    resident_predicate,
    SummarySelection,
)
from .moment_reduce import moment_masks
from .moment_group_reduce import finish_bound_grouped_moments


# Release selection buffers before gathering keys in the ordinary case.
# Partitioned scans finish each table before allocating the next.
comptime _GroupResult = Variant[GroupedPartials, DataFrame]


@fieldwise_init
struct ResidentGroupBy(Movable):
    """A grouped query retaining the snapshot and any mapped input owners."""

    var _scope: Scope
    var _schema: DataFrame
    var _columns: Dict[String, NativeColumnAny]
    var _backing: List[Series]
    var _rows: Int
    var _text: Dict[String, ArcPointer[ResidentText]]
    var _filters: List[Expr]
    var _keys: List[String]
    var _maintain_order: Bool
    var _drop_null_keys: Bool

    def agg(self, expression: Expr) raises -> DataFrame:
        return self.agg([expression.copy()])

    def _bind(
        self, region: LazyFrame, expressions: List[Expr]
    ) raises -> Tuple[Optional[MomentPlan], Optional[GroupedComposition]]:
        var query = region.group_by(
            self._keys,
            maintain_order=self._maintain_order,
        ).agg(expressions)
        var moments = plan_moments(query, resident_keys=True)
        var matched = (
            moments.value().grouped.copy() if moments else plan_grouped(
                query, resident_keys=True
            )
        )
        return (moments^, matched^)

    def agg(self, expressions: List[Expr]) raises -> DataFrame:
        """Execute a bounded grouped scan and return the aggregate rows."""
        var region = resident_region(self._schema)
        for condition in self._filters:
            region = region.filter(condition)
        var moments, matched = self._bind(region, expressions)
        var selection = Optional[ResidentPredicate]()
        # Keep simple numeric predicates inside the hash scan. If the filter
        # needs the snapshot predicate engine, bind against a private column.
        if not matched and self._filters:
            selection = resident_predicate(self._schema, self._filters)
            if selection:
                moments, matched = self._bind(
                    masked_region(
                        self._schema,
                        expressions,
                        self._keys,
                        packed=METAL_SIMD32,
                    ),
                    expressions,
                )
        if not matched:
            raise Error("Unsupported resident grouped summary")
        ref plan = matched.value()
        if self._rows >= Int(Int32.max):
            raise Error("Resident grouped input exceeds the row limit")
        var result: _GroupResult
        if not self._rows:
            result = _GroupResult(
                GroupedPartials(
                    List[UInt32](),
                    List[UInt32](),
                    List[UInt32](),
                    List[Int64](),
                    1,
                )
            )
        elif moments:
            result = self._scan[True](
                plan, selection, moments, moment_masks(moments.value())[0]
            )
        else:
            result = self._scan[False](plan, selection, moments)
        if result.isa[DataFrame]():
            return result[DataFrame].copy()
        ref parts = result[GroupedPartials]
        return self._finish(plan, moments, parts, group_order(parts.first))

    def _finish(
        self,
        plan: GroupedComposition,
        moments: Optional[MomentPlan],
        parts: GroupedPartials,
        order: List[Int],
    ) raises -> DataFrame:
        var answer = self._keys_for_groups(plan, parts.first, order)
        if moments:
            return finish_bound_grouped_moments(
                moments.value(), parts, order, answer^, cpu_compatible=True
            )
        append_group_values(
            answer,
            plan,
            Span(order),
            parts.blocks,
            Span(parts.rows),
            Span(parts.states),
            parts.extrema,
        )
        return DataFrame(answer^)

    def _scan[
        moments: Bool
    ](
        self,
        plan: GroupedComposition,
        selection: Optional[ResidentPredicate],
        stats: Optional[MomentPlan],
        mask: UInt32 = 0,
    ) raises -> _GroupResult:
        if not selection:
            return self._retry[moments](plan, stats, mask, None)
        # Keep all predicate inputs and uploads alive across retries and
        # drain the queue if a subsequent reservation or binding fails.
        ref predicate = selection.value()
        var selected = SummarySelection[METAL_SIMD32](
            self._scope, predicate, self._columns, self._text, self._rows
        )
        var result: _GroupResult
        try:
            result = self._retry[moments](
                plan, stats, mask, Optional(selected.mask.flags.copy())
            )
        except error:
            selected.drain(self._scope)
            _ = selected^
            raise error^
        _ = selected^
        return result^

    def _views(
        self,
        plan: GroupedComposition,
        selection: Optional[DeviceBuffer[DType.uint32]],
    ) raises -> Dict[String, NumericView]:
        # Bind only referenced columns. Every retry can reuse the same
        # immutable views and the same optional predicate mask.
        ref bundle = plan.selected.bundle
        ref predicate = bundle.predicate
        var names = bundle.inputs.copy()
        names.append(predicate.filter_column.copy())
        names.extend(plan.keys.names.copy())
        var views = Dict[String, NumericView]()
        var empty = self._scope.context().enqueue_create_buffer[DType.uint8](1)
        for name in names:
            if name in views:
                continue
            if selection and name == predicate.filter_column:
                # Each SIMD vote produces a little-endian Boolean bitmap
                # word. The existing Bool predicate reader ignores tail bits.
                var words = (
                    self._rows + 31
                ) // 32 if METAL_SIMD32 else self._rows
                var dtype = DataType.BOOL if METAL_SIMD32 else DataType.INT32
                if (
                    name in self._columns
                    or name in self._text
                    or predicate.filter_dtype != dtype
                    or len(selection.value()) != words
                ):
                    raise Error("Invalid resident group selection")
                var flags = selection.value().create_sub_buffer[DType.uint8](
                    0, 4 * words
                )
                views[name] = NumericView(
                    flags^,
                    empty.copy(),
                    0,
                    self._rows,
                    3 if METAL_SIMD32 else 0,
                    False,
                )
            elif name in self._text:
                if name not in plan.keys.names:
                    raise Error("Expected a resident byte group key")
                ref source = self._text[name][]
                var offsets = source.directory.create_sub_buffer[DType.uint8](
                    0, 4 * (self._rows + 1)
                )
                views[name] = NumericView(
                    source.payload.copy(),
                    offsets^,
                    0,
                    self._rows,
                    TEXT_KEY_TAG,
                    True,
                )
            elif name in self._columns:
                views[name] = resident_group_view(self._columns[name], empty)
            else:
                raise Error("Missing resident group input")
        return views^

    def _retry[
        moments: Bool
    ](
        self,
        plan: GroupedComposition,
        stats: Optional[MomentPlan],
        mask: UInt32,
        selection: Optional[DeviceBuffer[DType.uint32]],
    ) raises -> _GroupResult:
        var capacity = 512
        var ceiling = GENERAL_TABLE_LIMIT
        var timings = HandoffTimings()
        var dummy = _NativeReservation(self._scope, 1, owned=1)
        var views = self._views(plan, selection)
        var positions = List[UInt32]()
        var pieces = List[DataFrame]()
        var pending: List[UInt16] = [0]
        while pending:
            var partition = pending.pop()
            var parts: GroupedPartials
            try:
                parts = dispatch_general[True, moments](
                    plan,
                    self._schema,
                    self._scope,
                    False,
                    timings,
                    capacity,
                    moment_mask=mask,
                    resident=views,
                    drop_null_keys=self._drop_null_keys,
                    partition=partition,
                )
            except error:
                if String(error) == GROUP_CAPACITY_RETRY:
                    if capacity < ceiling:
                        capacity *= 2
                        pending.append(partition)
                        continue
                elif (
                    String(error) == DEVICE_MEMORY_BUDGET_ERROR
                    and capacity > 512
                ):
                    # The preceding table fit but filled up. Keep that size
                    # and divide the key space instead of the input rows.
                    capacity //= 2
                    ceiling = capacity
                else:
                    raise error^
                var used = partition >> 8
                if used == 255:
                    raise Error(
                        "Resident group partition exceeds table capacity"
                    )
                var bit = used + 1
                var child = ((used | bit) << 8) | (partition & 255)
                pending.append(child | bit)
                pending.append(child)
                continue
            if not partition:
                _ = dummy^
                return _GroupResult(parts^)
            var order = group_order(parts.first)
            if not order:
                continue
            for slot in order:
                positions.append(parts.first[slot])
            pieces.append(self._finish(plan, stats, parts, order))
        _ = dummy^
        # A split follows a full table, so there must be at least one key.
        if not pieces:
            raise Error("Resident group partitions returned no keys")
        var joined = concat(pieces)
        var order = group_order(positions)
        if len(order) != joined.height():
            raise Error("Incomplete resident group order")
        return _GroupResult(joined.take(order))

    def _keys_for_groups(
        self, plan: GroupedComposition, first: List[UInt32], order: List[Int]
    ) raises -> List[Series]:
        var answer = List[Series]()
        if not order:
            for name in plan.keys.names:
                answer.append(self._schema.column(name))
            return answer^
        # Gather only the first key tuple for each occupied slot. Reuse the
        # ordered tickets across all key columns, including packed booleans.
        var size = len(order) * 4
        var hold = _NativeReservation(
            self._scope, 2 * size, owned=size, staging=size
        )
        var tickets = List[UInt32](capacity=len(order))
        for slot in order:
            if Int(first[slot]) >= self._rows:
                raise Error("Invalid resident group ticket")
            tickets.append(first[slot])
        var ctx = self._scope.context()
        var ids = ctx.enqueue_create_buffer[DType.uint32](len(order))
        try:
            self._scope.enqueue_upload(ctx, ids, tickets.unsafe_ptr())
            for name in plan.keys.names:
                if name in self._text:
                    answer.append(
                        self._text[name][].read(
                            self._scope,
                            self._schema.column(name),
                            0,
                            self._rows,
                            len(order),
                            Optional(ids.copy()),
                        )
                    )
                    continue
                answer.append(
                    read_selected(
                        self._scope,
                        self._columns[name],
                        self._schema.column(name),
                        ids,
                        len(order),
                        group_key=True,
                    )
                )
        except error:
            try:
                self._scope.synchronize()
            except:
                pass
            _ = (ids^, tickets^, hold^)
            raise error^
        _ = (ids^, tickets^, hold^)
        return answer^
