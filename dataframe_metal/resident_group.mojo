"""Group numeric snapshot columns without materializing the input frame."""
from dataframe import DataFrame, DataType, Expr, LazyFrame, Series
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .composition_plan import needs_general_values
from .group_finish import append_group_values
from .group_general_reduce import scan_general_groups
from .group_layout import GENERAL_TABLE_LIMIT, GROUP_CAPACITY_RETRY
from .group_output import group_order
from .group_partials import GroupedPartials
from .group_plan import GroupedComposition, plan_grouped
from .resident_payload import read_selected
from .moment_plan import plan_moments
from .moment_reduce import moment_masks
from .moment_group_reduce import finish_bound_grouped_moments


@fieldwise_init
struct ResidentGroupBy(Movable):
    """A grouped query retaining the snapshot and any mapped input owners."""

    var _scope: Scope
    var _schema: DataFrame
    var _columns: Dict[String, NativeColumnAny]
    var _backing: List[Series]
    var _rows: Int
    var _region: LazyFrame
    var _keys: List[String]
    var _maintain_order: Bool
    var _drop_null_keys: Bool

    def agg(self, expression: Expr) raises -> DataFrame:
        return self.agg([expression.copy()])

    def agg(self, expressions: List[Expr]) raises -> DataFrame:
        """Execute a bounded grouped scan and return the aggregate rows."""
        var query = self._region.group_by(
            self._keys,
            maintain_order=self._maintain_order,
        ).agg(expressions)
        var moments = plan_moments(query, resident_keys=True)
        var matched = (
            moments.value().grouped.copy() if moments else plan_grouped(
                query, resident_keys=True
            )
        )
        if not matched or needs_general_values(matched.value().selected.bundle):
            raise Error("Unsupported resident grouped summary")
        ref plan = matched.value()
        if self._rows >= Int(Int32.max):
            raise Error("Resident grouped input exceeds the row limit")
        var parts: GroupedPartials
        if not self._rows:
            parts = GroupedPartials(
                List[UInt32](), List[UInt32](), List[UInt32](), List[Int64](), 1
            )
        elif moments:
            parts = self._scan[True](plan, moment_masks(moments.value())[0])
        else:
            parts = self._scan[False](plan)
        var order = group_order(parts.first)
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
        self, plan: GroupedComposition, mask: UInt32 = 0
    ) raises -> GroupedPartials:
        # Do not sample keys on the host. Start with the smallest global
        # table and retry the complete scan only on capacity exhaustion.
        var capacity = 512
        var timings = HandoffTimings()
        var dummy = _NativeReservation(self._scope, 1, owned=1)
        while True:
            try:
                var result = scan_general_groups[moments=moments](
                    plan,
                    self._schema,
                    self._scope,
                    False,
                    timings,
                    capacity,
                    moment_mask=mask,
                    resident=self._columns,
                    drop_null_keys=self._drop_null_keys,
                )
                _ = dummy^
                return result^
            except error:
                if String(error) != GROUP_CAPACITY_RETRY:
                    raise error^
                if capacity == GENERAL_TABLE_LIMIT:
                    raise Error(
                        "Resident grouped reduction exceeded 65536 groups"
                    )
                capacity *= 2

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
