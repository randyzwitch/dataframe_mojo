"""Opt-in snapshots for repeated queries over the same numeric columns."""
from dataframe import Column, DataFrame, DataType, Expr, Series
from dataframe.expr import COUNT, NULL_COUNT
from .composition_reduce import _scan, finish_composition, ComposedScan
from .composition_plan import needs_general_values
from .moment_plan import plan_moments
from .moment_reduce import moment_masks, finish_global_moments_math
from .predicate_plan import plan_predicates, PredicateComposition
from .accelerator.gpu.query_scope import Scope, ScopeMemory
from .accelerator.gpu.reduction_inputs import HandoffTimings, _partials
from .accelerator.gpu.typed_storage import (
    NativeColumn,
    NativeColumnAny,
    _NativeReservation,
    upload_native,
)
from .filter_plan import plan_sum, supported_dtype, _predicate
from .handoff import _resident_float32_sum, _resident_integer_sum, _sum_frame
from .metal import configured_device_memory_limit
from .resident_rank import RankBuffers
from .resident_plan import resident_region
from .accelerator.gpu.topk import TOPK_LANES, CLASS_BIT, NO_TICKET


def _new_scope(limit: Int) raises -> Scope:
    var configured = configured_device_memory_limit()
    if limit < -1:
        raise Error("Invalid Metal memory limit")
    if configured >= 0 and (limit == -1 or configured < limit):
        return Scope(budget=configured)
    return Scope(budget=limit)


struct ResidentFrame(Movable):
    """An immutable snapshot with private device storage and a bounded scope.

    Selecting a projection before construction limits retained memory. The
    schema has no host rows. Destruction releases the buffers and context.
    """

    var _scope: Scope
    var _schema: DataFrame
    var _columns: Dict[String, NativeColumnAny]

    def __init__(
        out self, frame: DataFrame, *, memory_limit_bytes: Int = -1
    ) raises:
        if frame.height() >= Int(Int32.max):
            raise Error("Resident frame exceeds Metal row limit")
        var scope = _new_scope(memory_limit_bytes)
        var schema = List[Series]()
        var owners = Dict[String, NativeColumnAny]()
        for name in frame.columns():
            var source = frame.column(name)
            var dtype = source.dtype()
            if not supported_dtype(dtype):
                raise Error(
                    "ResidentFrame requires Int32, Int64 or Float32: " + name
                )
            schema.append(Series.full_null(name, dtype, 0))
            if dtype == DataType.INT32:
                owners[name] = NativeColumnAny(
                    upload_native[DType.int32](scope, source)
                )
            elif dtype == DataType.INT64:
                owners[name] = NativeColumnAny(
                    upload_native[DType.int64](scope, source)
                )
            else:
                owners[name] = NativeColumnAny(
                    upload_native[DType.float32](scope, source)
                )
        self._schema = DataFrame(schema^)
        self._columns = owners^
        self._scope = scope^

    def memory_info(self) -> ScopeMemory:
        return self._scope.memory_info()

    def transfers(self) -> Tuple[Int, Int, Int, Int]:
        """Cumulative upload and download bytes, launches and waits."""
        return self._scope.transfers()

    def _summary_scan[
        moments: Bool
    ](
        self,
        binding: PredicateComposition,
        mask: UInt32 = 0,
        proof: UInt32 = UInt32.max,
    ) raises -> ComposedScan:
        ref bundle = binding.bundle
        if needs_general_values(bundle):
            raise Error(
                "Resident summaries do not support conditional expressions"
            )
        var floats = 0
        var int32s = 0
        for field in bundle.fields:
            floats += Int(field.dtype == DataType.FLOAT32)
            int32s += Int(field.dtype == DataType.INT32)
        # The field grid handles mixed types with one workgroup per field
        # and partition. Use wide bins from the start for exact Float32 sums.
        var timings = HandoffTimings()
        return _scan[
            True,
            True,
            1,
            0,
            False,
            mixed=True,
            compound=True,
            trees=True,
            moments=moments,
        ](
            bundle,
            self._schema,
            self._scope,
            False,
            timings,
            Optional(binding.program.copy()),
            mask,
            proof,
            floats,
            int32s,
            resident=self._columns,
        )

    def select(
        mut self, expressions: List[Expr], *, predicate: Optional[Expr] = None
    ) raises -> DataFrame:
        """Compute one row of numeric summaries sharing up to four value fields."""
        var requested = expressions.copy()
        var nulls = List[String]()
        for idx in range(len(requested)):
            ref expr = requested[idx]
            if not expr._nodes:
                raise Error("Empty resident expression")
            ref root = expr._nodes[len(expr._nodes) - 1]
            if root.op == NULL_COUNT:
                if predicate:
                    raise Error(
                        "Resident null_count requires an unfiltered table"
                    )
                root.op = COUNT
                nulls.append(expr._name.copy())
        var region = resident_region(self._schema)
        if predicate:
            region = region.filter(predicate.value())
        region = region.select_exprs(requested)
        var moments = plan_moments(region)
        var result: DataFrame
        if moments:
            ref plan = moments.value()
            var masks = moment_masks(plan)
            var scan = self._summary_scan[True](
                plan.selected, masks[0], masks[1]
            )
            result = finish_global_moments_math(plan, scan, cpu_compatible=True)
        else:
            var matched = plan_predicates(region, allow_simple=True)
            if not matched:
                raise Error("Unsupported resident summary")
            ref plan = matched.value()
            var scan = self._summary_scan[False](plan)
            result = finish_composition(
                plan.bundle,
                (
                    scan.integers.copy(),
                    scan.floating.copy(),
                    scan.counts.copy(),
                ),
                scan.extrema,
            )
        if not nulls:
            return result^
        var rows = self._columns[self._schema.columns()[0]].length
        var columns = List[Series]()
        for name in result.columns():
            var column = result.column(name)
            if name in nulls:
                column = Series(
                    name, Column[Int64]([Int64(rows) - column.int64().value(0)])
                )
            columns.append(column^)
        return DataFrame(columns^)

    def select(
        mut self, expression: Expr, *, predicate: Optional[Expr] = None
    ) raises -> DataFrame:
        """Run a summary, keeping the specialized single-sum path."""
        var accepted = plan_sum(expression, self._schema)
        if not accepted:
            return self.select([expression.copy()], predicate=predicate)
        var plan = accepted.take()
        if predicate:
            ref condition = predicate.value()
            if not len(condition._nodes) or not _predicate(
                plan, condition, len(condition._nodes) - 1
            ):
                raise Error("Expected a same-column range filter")
        ref owner = self._columns[plan.column]
        if not owner.length:
            return _sum_frame(plan, 0, 0, 0)
        # Launchers use two partial arrays, one count array and a dummy bitmap.
        # Keep both device and host copies charged until the final wait.
        var parts = _partials(owner.length)
        var bytes = parts * (12 if plan.dtype == DataType.FLOAT32 else 20)
        var scratch = _NativeReservation(
            self._scope, 2 * bytes + 1, staging=bytes
        )
        var timings = HandoffTimings()
        var total = Int128(0)
        var floating = Float64(0)
        var count: Int
        if plan.dtype == DataType.FLOAT32:
            var result = _resident_float32_sum(
                plan,
                [owner._storage[NativeColumn[DType.float32]].copy()],
                self._scope,
                timings,
            )
            floating = result[0]
            count = result[1]
        else:
            var result: Tuple[Int128, Int]
            if plan.dtype == DataType.INT32:
                result = _resident_integer_sum[DType.int32](
                    plan,
                    [owner._storage[NativeColumn[DType.int32]].copy()],
                    self._scope,
                    timings,
                )
            else:
                result = _resident_integer_sum[DType.int64](
                    plan,
                    [owner._storage[NativeColumn[DType.int64]].copy()],
                    self._scope,
                    timings,
                )
            total = result[0]
            count = result[1]
        self._scope.record_download(bytes)
        _ = scratch^
        return _sum_frame(plan, total, floating, count)

    def topk_indices(
        mut self,
        name: String,
        k: Int,
        *,
        descending: Bool = True,
        nulls_last: Bool = False,
    ) raises -> List[Int]:
        """Stable original positions for a signed integer key, suitable for take()."""
        if k < 1 or k > TOPK_LANES:
            raise Error("Resident Top-K requires k in [1, 128]")
        if name not in self._columns:
            raise Error("Unknown resident column: " + name)
        ref owner = self._columns[name]
        if owner.logical == DataType.INT32:
            return self._rank[DType.int32](
                owner._storage[NativeColumn[DType.int32]],
                k,
                descending,
                nulls_last,
            )
        if owner.logical == DataType.INT64:
            return self._rank[DType.int64](
                owner._storage[NativeColumn[DType.int64]],
                k,
                descending,
                nulls_last,
            )
        raise Error("Resident Top-K requires Int32 or Int64")

    def _rank[
        D: DType
    ](
        self,
        column: NativeColumn[D],
        limit: Int,
        descending: Bool,
        nulls_last: Bool,
    ) raises -> List[Int]:
        var k = min(limit, column.length)
        var result = List[Int](capacity=k)
        if not k:
            return result^
        var rank = RankBuffers(self._scope, column.length, k)
        var validity = column.validity()
        var dummy = 0 if validity else 1
        var staging = _NativeReservation(
            self._scope, k * 4 + dummy, staging=k * 4
        )
        var ctx = self._scope.context()
        var bits = validity.take() if validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
        var ids = List[UInt32](length=k, fill=NO_TICKET)
        try:
            rank.enqueue[D](
                column.values(),
                bits,
                descending,
                bit_offset=column.validity_bit_offset,
                nullable=column.has_validity(),
                nulls_last=nulls_last,
            )
            self._scope.enqueue_download(
                ctx,
                rank.ids.create_sub_buffer[DType.uint32](0, k),
                ids.unsafe_ptr(),
            )
            self._scope.synchronize()
        except error:
            self._scope.synchronize()
            _ = (bits^, rank^, staging^, ids^)
            raise error^
        _ = (bits^, rank^, staging^)
        for ticket in ids:
            var row = Int(ticket & ~CLASS_BIT)
            if row >= column.length:
                raise Error("Invalid Metal Top-K row")
            result.append(row)
        return result^
