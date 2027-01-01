"""Opt-in snapshots for repeated queries over the same device columns."""
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    LazyFrame,
    col,
    lit,
)
from max.gpu.host import DeviceBuffer
from .accelerator.gpu.target import METAL_SIMD32
from std.memory import ArcPointer
from .resident_text import ResidentText
from .resident_double import resident_double_plan, ResidentDoubleScan
from .resident_counts import (
    direct_count,
    separate_counts,
    resident_counts,
    accumulate_counts,
    COUNT_MIN_BYTES,
)
from .accelerator.gpu.erased_input import resident_view, NumericView
from .accelerator.gpu.packed_bool_input import upload_resident_bitmap
from .row_selection import compact_row_flags
from .accelerator.gpu.row_selection import (
    TICKET_BLOCK,
    row_flag_counts,
    scan_ticket_counts,
    scatter_row_flags,
)
from .resident_predicate import (
    ResidentPredicate,
    ResidentMask,
    resident_predicate,
    enqueue_resident_mask,
)
from dataframe.expr import COL, COUNT, NULL_COUNT, COV, CORR
from .resident_pairs import (
    resident_pairs,
    group_pairs,
    checked_pair,
    accumulate_pair,
    finish_pair,
    PAIR_MIN_BYTES,
)
from .accelerator.gpu.paired import PAIR_WORDS
from .composition_reduce import (
    _scan,
    finish_composition,
    ComposedScan,
    resident_scan_bytes,
)
from .composition_plan import needs_general_values
from .moment_plan import plan_moments, MomentPlan
from .moment_reduce import moment_masks, finish_global_moments_math
from .predicate_plan import plan_predicates, PredicateComposition
from .accelerator.gpu.query_scope import Scope, ScopeMemory
from .accelerator.gpu.reduction_inputs import HandoffTimings, _partials
from .accelerator.gpu.filter_sum import BLOCK_SIZE
from .accelerator.gpu.typed_storage import (
    NativeColumn,
    NativeColumnAny,
    _NativeReservation,
    _upload_native_unpacked,
    wrap_native,
)
from .filter_plan import plan_sum, supported_dtype, _predicate
from .handoff import _resident_float32_sum, _resident_integer_sum, _sum_frame
from .metal import configured_device_memory_limit
from .resident_rank import RankBuffers
from .topk_plan import MAX_TOPK, TOPK_TYPES, ranking_type
from .resident_payload import read_selected
from .resident_plan import resident_region
from .resident_group import ResidentGroupBy
from .accelerator.gpu.topk import CLASS_BIT, NO_TICKET


def _new_scope(limit: Int) raises -> Scope:
    var configured = configured_device_memory_limit()
    if limit < -1:
        raise Error("Invalid Metal memory limit")
    if configured >= 0 and (limit == -1 or configured < limit):
        return Scope(budget=configured)
    return Scope(budget=limit)


def _store[
    D: DType
](
    scope: Scope, source: Series, map_input: Bool, mut backing: List[Series]
) raises -> NativeColumnAny:
    if map_input and len(source) and not source.is_chunked():
        ref physical = source._data[Column[Scalar[D]]]
        if not (
            physical._data.is_borrowed()
            or physical._bits.is_borrowed()
            or physical._data.repeats()
            or physical._bits.repeats()
        ):
            # Page alignment can cost more than uploading a small slice.
            var mapped = Optional[NativeColumn[D]]()
            try:
                mapped = wrap_native[D](scope, source, wrap_validity=True)
            except:
                mapped = None
            if mapped:
                backing.append(source.copy())
                return NativeColumnAny(mapped.take(), resident_payload=True)
    return NativeColumnAny(
        _upload_native_unpacked[D](scope, source, resident_payload=True),
        resident_payload=True,
    )


struct ResidentFrame(Movable):
    """An immutable snapshot with copied or mapped device storage and a bounded scope.

    Selecting a projection before construction limits retained memory. The
    packed Boolean buffers and variable-width payloads are copied even when
    map_input is requested. The schema has no host rows. Destruction releases the buffers and context.
    """

    var _scope: Scope
    var _rows: Int
    var _schema: DataFrame
    var _backing: List[Series]
    var _columns: Dict[String, NativeColumnAny]
    var _text: Dict[String, ArcPointer[ResidentText]]
    var _filters: List[Expr]

    def __init__(
        out self,
        frame: DataFrame,
        *,
        memory_limit_bytes: Int = -1,
        map_input: Bool = False,
    ) raises:
        if frame.height() >= Int(Int32.max):
            raise Error("Resident frame exceeds Metal row limit")
        var scope = _new_scope(memory_limit_bytes)
        var schema = List[Series]()
        var backing = List[Series]()
        var owners = Dict[String, NativeColumnAny]()
        var text = Dict[String, ArcPointer[ResidentText]]()
        for name in frame.columns():
            var source = frame.column(name)
            var dtype = source.dtype()
            # Selection and readback can preserve wider payloads than
            # the individual arithmetic and ranking kernels accept.
            comptime types: Array[DType, 11] = [
                DType.int8,
                DType.int16,
                DType.int32,
                DType.int64,
                DType.uint8,
                DType.uint16,
                DType.uint32,
                DType.uint64,
                DType.float16,
                DType.float32,
                DType.float64,
            ]
            # Preserve the logical tag in both the typed owner and schema.
            # Arithmetic must never infer that dictionary codes or decimal
            # coefficients are plain numeric operands.
            if dtype.is_categorical() and not dtype.has_dictionary():
                raise Error(
                    "Resident categorical requires a dictionary for " + name
                )
            var physical = dtype.physical() if (
                dtype.is_temporal()
                or dtype.is_categorical()
                or dtype.is_decimal()
            ) else dtype
            comptime for i in range(len(types)):
                comptime D = types[i]
                if physical == DataType.of(D):
                    owners[name] = _store[D](scope, source, map_input, backing)
            if dtype == DataType.BOOL:
                owners[name] = upload_resident_bitmap(scope, source)
            if dtype == DataType.STRING or dtype == DataType.BINARY:
                if len(source):
                    text[name] = ArcPointer(ResidentText(scope, source))
            elif name not in owners:
                raise Error("Unsupported resident column type for " + name)
            var field = Series.full_null(name, dtype, 0)
            field._field_metadata = source._field_metadata.copy()
            schema.append(field^)
        self._rows = frame.height()
        self._schema = DataFrame(schema^)
        self._columns = owners^
        self._text = text^
        self._scope = scope^
        self._filters = List[Expr]()
        self._backing = backing^

    def __init__(out self, *, _source: Self, _predicate: Expr):
        self._scope = _source._scope.copy()
        self._rows = _source._rows
        self._schema = _source._schema.copy()
        self._columns = _source._columns.copy()
        self._text = _source._text.copy()
        self._filters = _source._filters.copy()
        self._filters.append(_predicate.copy())
        self._backing = _source._backing.copy()

    def filter(self, predicate: Expr) -> Self:
        """Defer selection until a summary or ranking uses this view."""
        return Self(_source=self, _predicate=predicate)

    def _region(self) -> LazyFrame:
        var region = resident_region(self._schema)
        for predicate in self._filters:
            region = region.filter(predicate)
        return region^

    def group_by(
        self,
        keys: List[String],
        *,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) -> ResidentGroupBy:
        """Group retained columns and apply summaries with agg()."""
        return ResidentGroupBy(
            self._scope.copy(),
            self._schema.copy(),
            self._columns.copy(),
            self._backing.copy(),
            self._rows,
            self._region(),
            keys.copy(),
            maintain_order,
            drop_null_keys,
        )

    def group_by(
        self,
        key: String,
        *,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) -> ResidentGroupBy:
        return self.group_by(
            [key], maintain_order=maintain_order, drop_null_keys=drop_null_keys
        )

    def selected_indices(self) raises -> List[Int]:
        """Return original positions in input order, for use with DataFrame.take.

        A filtered view evaluates its predicates against the snapshot without
        uploading input columns again. The result can contain every row.
        """
        var result = List[Int]()
        if not self._filters:
            result.reserve(self._rows)
            for i in range(self._rows):
                result.append(i)
            return result^
        var plan = resident_predicate(self._schema, self._filters)
        if not plan:
            raise Error("Unsupported resident filter")
        if not self._rows:
            return result^
        # Keep the single-launch sequence for small selections, and let
        # full windows use the device prefix scan at 16,384 blocks.
        var window = self._selection_window(plan, 4194304)
        if window == self._rows:
            return self._selected_window(plan.value(), 0, self._rows)
        for start in range(0, self._rows, window):
            var count = min(window, self._rows - start)
            var local = self._selected_window(plan.value(), start, count)
            for row in local:
                result.append(start + row)
        return result^

    def _selection_window(
        self, plan: Optional[ResidentPredicate], maximum: Int
    ) -> Int:
        var window = min(self._rows, maximum)
        var memory = self._scope.info()
        if memory[2] >= 0:
            var overhead = 0
            var masks = 1
            if plan:
                masks = plan.value().masks
                overhead = 1 + plan.value().metadata()
            # One flag per live mask plus one ticket and at most one block count per row.
            # Payload reads occur separately and need at most eight value
            # bytes, two source bitmap bytes and a repack per row.
            var available = memory[2] - memory[0] - overhead
            window = min(window, max(1, available // (8 + 4 * masks)))
        return window

    def _selected_window(
        self, plan: ResidentPredicate, start: Int, length: Int
    ) raises -> List[Int]:
        var result = List[Int]()
        var dummy = _NativeReservation(self._scope, 1)
        var ctx = self._scope.context()
        var bits = ctx.enqueue_create_buffer[DType.uint8](1)
        var inputs = List[NumericView]()
        for name in plan.inputs:
            inputs.append(
                resident_view(self._columns[name].view(start, length), bits)
            )
        var mask = Optional[ResidentMask]()
        var tickets: List[UInt32]
        try:
            mask = enqueue_resident_mask(
                ctx,
                self._scope,
                plan,
                inputs,
                bits,
                self._columns,
                self._text,
                start,
                length,
            )
            tickets = compact_row_flags(
                ctx, self._scope, mask.value().flags, length
            )
        except error:
            try:
                self._scope.synchronize()
            except:
                pass
            _ = (dummy^, bits^, inputs^, mask^)
            raise error^
        _ = (dummy^, bits^, inputs^, mask^)
        result.reserve(len(tickets))
        var previous = -1
        for ticket in tickets:
            var row = Int(ticket)
            if row <= previous or row >= length:
                raise Error("Invalid resident selection position")
            result.append(row)
            previous = row
        return result^

    def _page_fits(
        self, plan: ResidentPredicate, rows: Int, limit: Int, variable: Bool
    ) -> Bool:
        # A single unselected text row can be larger than the rest of the
        # page. Retain tickets even for short tails when collecting text.
        if (rows < TICKET_BLOCK and not variable) or not METAL_SIMD32:
            return False
        var live, _, budget = self._scope.info()
        if budget < 0:
            return True
        var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
        var words = (rows + 31) // 32
        var metadata = plan.metadata()
        # Dummy bitmap, packed flags, prefix directory and two host words.
        # Charge one ticket and both copies of the widest field plus
        # validity for each requested row. Fields are read one at a time.
        var fixed = 1 + metadata + 4 * (words * plan.masks + blocks + 2) + 8
        return fixed + 22 * min(rows, limit) <= budget - live

    def _page_tickets(
        self,
        plan: ResidentPredicate,
        start: Int,
        rows: Int,
        skip: Int,
        limit: Int,
    ) raises -> Tuple[DeviceBuffer[DType.uint32], _NativeReservation, Int]:
        """Return stable device positions and the untrimmed match count.

        A zero limit only counts. It binds a one-word placeholder instead
        of allocating or scattering a position for every matching row.
        """
        var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
        var capacity = max(1, min(rows, limit))
        var size = 1 + 4 * (blocks + 2 + capacity)
        var reservation = _NativeReservation(
            self._scope, size + 8, owned=size, staging=8
        )
        var ctx = self._scope.context()
        var bits = ctx.enqueue_create_buffer[DType.uint8](1)
        var counts = ctx.enqueue_create_buffer[DType.uint32](blocks + 2)
        var tickets = ctx.enqueue_create_buffer[DType.uint32](capacity)
        var inputs = List[NumericView]()
        for name in plan.inputs:
            inputs.append(
                resident_view(self._columns[name].view(start, rows), bits)
            )
        var mask = Optional[ResidentMask]()
        var status = List[UInt32](length=2, fill=UInt32.max)
        try:
            mask = enqueue_resident_mask[METAL_SIMD32](
                ctx,
                self._scope,
                plan,
                inputs,
                bits,
                self._columns,
                self._text,
                start,
                rows,
            )
            ctx.enqueue_function[row_flag_counts[METAL_SIMD32]](
                mask.value().flags,
                counts,
                UInt32(rows),
                grid_dim=blocks,
                block_dim=TICKET_BLOCK,
            )
            self._scope.record_launches()
            ctx.enqueue_function[scan_ticket_counts](
                counts,
                UInt32(rows),
                grid_dim=1,
                block_dim=TICKET_BLOCK,
            )
            self._scope.record_launches()
            if limit:
                ctx.enqueue_memset(tickets, NO_TICKET)
                ctx.enqueue_function[scatter_row_flags[METAL_SIMD32]](
                    mask.value().flags,
                    counts,
                    tickets,
                    UInt32(rows),
                    UInt32(skip),
                    UInt32(capacity),
                    grid_dim=blocks,
                    block_dim=TICKET_BLOCK,
                )
                self._scope.record_launches()
            self._scope.enqueue_download(
                ctx,
                counts.create_sub_buffer[DType.uint32](blocks, 2),
                status.unsafe_ptr(),
            )
            self._scope.synchronize()
        except error:
            try:
                self._scope.synchronize()
            except:
                pass
            _ = (
                inputs^,
                mask^,
                bits^,
                counts^,
                tickets^,
                status^,
                reservation^,
            )
            raise error^
        _ = (inputs^, mask^, bits^, counts^)
        var total = Int(status[0])
        if status[1] or total > rows:
            raise Error("Invalid resident page count")
        return (tickets^, reservation^, total)

    def _filtered_page(
        self,
        plan: ResidentPredicate,
        start: Int,
        rows: Int,
        skip: Int,
        limit: Int,
        schema: DataFrame,
        mut pieces: List[List[Series]],
    ) raises -> Int:
        """Keep stable positions on the device. Return the entire match count."""
        var tickets, reservation, total = self._page_tickets(
            plan, start, rows, skip, limit
        )
        var capacity = min(rows, limit)
        var take = min(total - skip, capacity)
        if take > 0:
            for i in range(schema.width()):
                ref field = schema._columns[i]
                if field.name() in self._text:
                    pieces[i].append(
                        self._text[field.name()][].read(
                            self._scope,
                            field,
                            start,
                            rows,
                            take,
                            tickets.copy(),
                        )
                    )
                    continue
                var view = self._columns[field.name()].view(start, rows)
                pieces[i].append(
                    read_selected(self._scope, view, field, tickets, take)
                )
        _ = (tickets^, reservation^)
        return total

    def _projected_schema(self, columns: List[String]) raises -> DataFrame:
        var schema = self._schema.copy()
        if columns:
            var fields = List[Series]()
            var seen = List[String]()
            for name in columns:
                if name in seen:
                    raise Error("Duplicate resident column " + name)
                fields.append(self._schema.column(name))
                seen.append(name.copy())
            schema = DataFrame(fields^)
        return schema^

    def collect(
        self,
        *,
        columns: List[String] = List[String](),
        offset: Int = 0,
        limit: Int = -1,
    ) raises -> DataFrame:
        """Read a page in input order, counting the offset after filtering.

        Empty columns select all fields. A limit of -1 reads the remainder.
        Filter fields can be omitted from the result. Gather the requested
        payload with device positions when the window budget permits.
        """
        if offset < 0 or limit < -1:
            raise Error("Resident collect requires offset >= 0 and limit >= -1")
        var schema = self._projected_schema(columns)
        var plan = Optional[ResidentPredicate]()
        if self._filters:
            plan = resident_predicate(self._schema, self._filters)
            if not plan:
                raise Error("Unsupported resident filter")
        if offset >= self._rows or limit == 0:
            return schema^
        var window = self._selection_window(plan, 65536)
        var variable = False
        for field in schema._columns:
            if field.name() in self._text:
                variable = True
                break
        var pieces = List[List[Series]]()
        for _ in range(schema.width()):
            pieces.append(List[Series]())
        var height = 0
        var skip = offset if plan else 0
        var first = 0 if plan else offset
        var end = self._rows
        if not plan and limit >= 0:
            end = first + min(limit, end - first)
        for start in range(first, end, window):
            var count = min(window, end - start)
            var remaining = limit - height if limit >= 0 else count
            if plan and self._page_fits(
                plan.value(), count, remaining, variable
            ):
                var matches = self._filtered_page(
                    plan.value(), start, count, skip, remaining, schema, pieces
                )
                height += min(max(0, matches - skip), remaining)
                skip = max(0, skip - matches)
                if limit >= 0 and height == limit:
                    break
                continue
            var selected = List[Int]()
            var left = 0
            var span = count
            var taken = count
            if plan:
                var matches = self._selected_window(plan.value(), start, count)
                if skip >= len(matches):
                    skip -= len(matches)
                    continue
                taken = len(matches) - skip
                if limit >= 0:
                    taken = min(taken, limit - height)
                left = matches[skip]
                span = matches[skip + taken - 1] + 1 - left
                if taken != span:
                    selected.reserve(taken)
                    for j in range(skip, skip + taken):
                        selected.append(matches[j] - left)
                skip = 0
            height += taken
            # Bound the number of queued copies per column. Fragmented and
            # dense selections keep the bulk readback and host take.
            var sparse = span >= 256 and taken <= span // 4 and Bool(selected)
            if sparse:
                var runs = 1
                for j in range(1, len(selected)):
                    if selected[j] != selected[j - 1] + 1:
                        runs += 1
                        if runs > 16:
                            sparse = False
                            break
            for i in range(schema.width()):
                ref field = schema._columns[i]
                if field.name() in self._text:
                    ref text = self._text[field.name()][]
                    if selected:
                        # Ticket readback was necessary. Copy contiguous
                        # runs without bringing skipped byte ranges home.
                        var begin = 0
                        while begin < taken:
                            var stop = begin + 1
                            while (
                                stop < taken
                                and selected[stop] == selected[stop - 1] + 1
                            ):
                                stop += 1
                            var size = stop - begin
                            pieces[i].append(
                                text.read(
                                    self._scope,
                                    field,
                                    start + left + selected[begin],
                                    size,
                                    size,
                                )
                            )
                            begin = stop
                    else:
                        pieces[i].append(
                            text.read(
                                self._scope, field, start + left, span, span
                            )
                        )
                    continue
                var view = self._columns[field.name()].view(start + left, span)
                if sparse and not view.is_packed_bool():
                    pieces[i].append(view.readback_series(field, selected))
                    continue
                var part = view.readback_series(field)
                if selected:
                    part = part.take(selected)
                pieces[i].append(part^)
            if limit >= 0 and height == limit:
                break
        if height == 0:
            return schema^
        var output = List[Series]()
        for chunks in pieces:
            output.append(Series._from_chunks(chunks))
        return DataFrame(output^, height=height)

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
        selection: Optional[DeviceBuffer[DType.uint32]] = None,
        *,
        start: Int = 0,
        rows: Int = -1,
        var carry: Optional[ComposedScan] = None,
    ) raises -> ComposedScan:
        ref bundle = binding.bundle
        if needs_general_values(bundle):
            raise Error(
                "Resident summaries do not support conditional expressions"
            )
        var floats = 0
        var int32s = 0
        for field in bundle.fields:
            if not supported_dtype(field.dtype):
                raise Error("Unsupported resident summary type")
            floats += Int(field.dtype == DataType.FLOAT32)
            int32s += Int(field.dtype == DataType.INT32)
        # The field grid handles mixed types with one workgroup per field
        # and partition. Use wide bins from the start for exact Float32 sums.
        var timings = HandoffTimings()
        var views = Dict[String, NativeColumnAny]()
        if rows >= 0:
            for name in bundle.inputs:
                if name in self._columns:
                    views[name] = self._columns[name].view(start, rows)
            # A predicate on a different column can be the only user of
            # that input. It must move to the same slice as the measures.
            ref key = bundle.predicate.filter_column
            if not selection and key not in views and key in self._columns:
                views[key] = self._columns[key].view(start, rows)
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
            resident=views if rows >= 0 else self._columns,
            selection=selection,
            carry=carry^,
            last_window=rows < 0 or start + rows == self._rows,
        )

    def select(
        self, expressions: List[Expr], *, predicate: Optional[Expr] = None
    ) raises -> DataFrame:
        """Compute one row of ordinary summaries and grouped pairs of measures."""
        var filtered = Bool(self._filters) or Bool(predicate)
        var doubles = resident_double_plan(self._schema, expressions)
        if doubles:
            var scan = ResidentDoubleScan(doubles.take())
            var other = List[Expr]()
            var packed = METAL_SIMD32
            for expr in expressions:
                if scan.owns(expr._name):
                    continue
                other.append(expr.copy())
                if not direct_count(expr) and (
                    not expr._nodes
                    or expr._nodes[len(expr._nodes) - 1].op not in [CORR, COV]
                ):
                    packed = False
            if filtered:
                var filters = self._filters.copy()
                if predicate:
                    filters.append(predicate.value().copy())
                var selection = resident_predicate(self._schema, filters)
                if not selection:
                    raise Error("Unsupported resident Float64 filter")
                if self._rows:
                    # Validate unrelated count inputs before the first launch.
                    _ = separate_counts(self._schema, other, True)
                    if packed:
                        return self._selection_windows[True](
                            selection.value(), expressions, Optional(scan^)
                        )
                    return self._selection_windows[False](
                        selection.value(), expressions, Optional(scan^)
                    )
            if not other:
                return scan.unfiltered(self._scope, self._columns, self._rows)
            # Keep direct counts within their own scratch budget even when
            # they are the only outputs outside the Float64 scan.
            var remaining = self._summaries(
                resident_region(self._schema),
                other,
                filtered,
                None,
                separate_direct=True,
            )
            var wide = scan.unfiltered(self._scope, self._columns, self._rows)
            var columns = List[Series]()
            for expr in expressions:
                if scan.owns(expr._name):
                    columns.append(wide.column(expr._name))
                else:
                    columns.append(remaining.column(expr._name))
            return DataFrame(columns^)
        var counts = separate_counts(self._schema, expressions, filtered)
        if filtered:
            var predicates = self._filters.copy()
            if predicate:
                predicates.append(predicate.value().copy())
            var plan = resident_predicate(self._schema, predicates)
            if not plan and counts:
                raise Error("Unsupported resident count filter")
            if plan:
                var packed = METAL_SIMD32 and Bool(expressions)
                var pairs = False
                for expr in expressions:
                    if direct_count(expr):
                        continue
                    if expr._nodes and expr._nodes[len(expr._nodes) - 1].op in [
                        CORR,
                        COV,
                    ]:
                        pairs = True
                    else:
                        packed = False
                        break
                var masked = (
                    counts
                    or Bool(plan.value().text)
                    or Bool(plan.value().validity)
                    or Bool(plan.value().pairs)
                )
                if masked or (packed and pairs):
                    if not self._rows:
                        return self._summaries(
                            resident_region(self._schema),
                            expressions,
                            True,
                            None,
                        )
                    if packed:
                        return self._selection_windows[True](
                            plan.value(), expressions
                        )
                    if self._scope.info()[2] >= 0:
                        return self._selection_windows[False](
                            plan.value(), expressions
                        )
                    return self._masked_summaries(plan.value(), expressions)
        var region = self._region()
        if predicate:
            region = region.filter(predicate.value())
        return self._summaries(region^, expressions, filtered, None)

    def _selection_windows[
        packed: Bool
    ](
        self,
        plan: ResidentPredicate,
        expressions: List[Expr],
        var doubles: Optional[ResidentDoubleScan] = None,
    ) raises -> DataFrame:
        # Reuse one mask across every reduction in the window. Counts
        # and pairs can consume packed flags. The numeric field grid reads
        # one Int32 per row, so mixed queries use ordinary flags.
        var groups, fields = group_pairs(expressions)
        var counts = List[Expr]()
        var ordinary = List[Expr]()
        var computed_nulls = List[String]()
        var selected = 0
        for field in fields:
            if doubles and doubles.value().owns(field._name):
                continue
            if direct_count(field):
                counts.append(field.copy())
            else:
                var value = field.copy()
                ref root = value._nodes[len(value._nodes) - 1]
                if root.op == NULL_COUNT:
                    # Subtract the valid count from the same selection as
                    # the other measures, without a synthetic value field.
                    root.op = COUNT
                    computed_nulls.append(value._name.copy())
                ordinary.append(value^)
        var moments = Optional[MomentPlan]()
        var binding = Optional[PredicateComposition]()
        var carry = Optional[ComposedScan]()
        if ordinary:
            if packed:
                raise Error("Numeric summaries need unpacked resident flags")
            var query = self._masked_region(ordinary).select_exprs(ordinary)
            moments = plan_moments(query)
            if moments:
                binding = moments.value().selected.copy()
            else:
                binding = plan_predicates(query, allow_simple=True)
            if not binding:
                raise Error("Unsupported resident summary")
        var pairs = List[List[String]]()
        var states = List[List[Int128]]()
        for group in groups:
            pairs.append(checked_pair(self._columns, group))
            states.append(List[Int128](length=PAIR_WORDS, fill=0))
        var region = resident_region(self._schema)
        var totals = Dict[String, Int]()
        var scratch = PAIR_MIN_BYTES if groups else COUNT_MIN_BYTES
        var live, _, budget = self._scope.info()
        var window = min(self._rows, 4194304)
        if budget >= 0:
            var fixed = 1 + plan.metadata()
            var per_word = 4 * plan.masks
            var lanes = 32 if packed else 1
            # One selection stays live. Only the largest sequential
            # consumer needs to fit beside it. Float64 output size steps
            # up every 128 rows, independently of the other field grid.
            var low = 0
            var high = window
            while low < high:
                var mid = low + (high - low + 1) // 2
                var needed = scratch
                if binding:
                    ref grid = binding.value()
                    needed = max(
                        needed,
                        resident_scan_bytes(
                            grid.bundle, grid.program, Bool(moments), mid
                        ),
                    )
                if doubles:
                    needed = max(needed, doubles.value().scratch(mid))
                var masks = ((mid + lanes - 1) // lanes) * per_word
                if fixed + masks + needed <= budget - live:
                    low = mid
                else:
                    high = mid - 1
            if not low:
                # A single row and its partial state must fit before
                # submitting any predicate or aggregate.
                if binding:
                    ref grid = binding.value()
                    scratch = max(
                        scratch,
                        resident_scan_bytes(
                            grid.bundle, grid.program, Bool(moments), 1
                        ),
                    )
                if doubles:
                    scratch = max(scratch, doubles.value().scratch(1))
                _ = self._scope.check(fixed + per_word + scratch)
            window = low
        var dummy = _NativeReservation(self._scope, 1, owned=1)
        var ctx = self._scope.context()
        var bits = ctx.enqueue_create_buffer[DType.uint8](1)
        for start in range(0, self._rows, window):
            var rows = min(window, self._rows - start)
            var inputs = List[NumericView]()
            for name in plan.inputs:
                inputs.append(
                    resident_view(self._columns[name].view(start, rows), bits)
                )
            var mask = enqueue_resident_mask[packed](
                ctx,
                self._scope,
                plan,
                inputs,
                bits,
                self._columns,
                self._text,
                start,
                rows,
            )
            try:
                if binding:
                    var flags = Optional(mask.flags.copy())
                    if moments:
                        var masks = moment_masks(moments.value())
                        var part = self._summary_scan[True](
                            binding.value(),
                            masks[0],
                            masks[1],
                            flags,
                            start=start,
                            rows=rows,
                            carry=carry^,
                        )
                        carry = part^
                    else:
                        var part = self._summary_scan[False](
                            binding.value(),
                            selection=flags,
                            start=start,
                            rows=rows,
                            carry=carry^,
                        )
                        carry = part^
                if doubles:
                    doubles.value().accumulate(
                        self._scope,
                        self._columns,
                        bits,
                        start,
                        rows,
                        Optional(mask.flags.copy()),
                        packed=packed,
                    )
                if counts or computed_nulls:
                    selected += accumulate_counts(
                        self._scope,
                        rows,
                        self._columns,
                        self._text,
                        counts,
                        Optional(mask.flags.copy()),
                        totals,
                        start=start,
                        packed=packed,
                    )
                for i in range(len(groups)):
                    accumulate_pair(
                        self._scope,
                        self._columns,
                        region,
                        pairs[i],
                        Optional(mask.flags.copy()),
                        states[i],
                        start=start,
                        length=rows,
                        packed=packed,
                    )
            except error:
                try:
                    self._scope.synchronize()
                except:
                    pass
                _ = (mask^, inputs^, dummy^, bits^)
                raise error^
            _ = (mask^, inputs^)
        _ = (dummy^, bits^)
        var outputs = Dict[String, Series]()
        if doubles:
            var wide = doubles.value().finish()
            for field in wide._columns:
                outputs[field.name()] = field.copy()
        if binding:
            var scan = carry.take()
            var result: DataFrame
            if moments:
                result = finish_global_moments_math(
                    moments.value(), scan, cpu_compatible=True
                )
            else:
                result = finish_composition(
                    binding.value().bundle,
                    (
                        scan.integers.copy(),
                        scan.floating.copy(),
                        scan.counts.copy(),
                    ),
                    scan.extrema,
                )
            for field in result._columns:
                outputs[field.name()] = field.copy()
        for i in range(len(groups)):
            var result = finish_pair(states[i], groups[i])
            for field in result._columns:
                outputs[field.name()] = field.copy()
        var columns = List[Series]()
        for expr in expressions:
            if direct_count(expr) and expr._name not in outputs:
                columns.append(
                    Series(
                        expr._name, Column[Int64]([Int64(totals[expr._name])])
                    )
                )
            elif expr._name in computed_nulls:
                var valid = outputs[expr._name].int64().value(0)
                columns.append(
                    Series(expr._name, Column[Int64]([Int64(selected) - valid]))
                )
            else:
                columns.append(outputs[expr._name].copy())
        return DataFrame(columns^)

    def _masked_region(self, requested: List[Expr]) raises -> LazyFrame:
        # Bind a private schema-only predicate. Never let a missing
        # user input accidentally bind to the internal mask.
        var names = self._schema.columns()
        for expr in requested:
            for node in expr._nodes:
                if node.op == COL and node.text not in names:
                    raise Error("Unknown resident summary input")
        var name = String("__resident_mask")
        while name in names:
            name += "_"
        var schema = self._schema.with_column(
            Series.full_null(name, DataType.INT32, 0)
        )
        return resident_region(schema).filter(col(name) == 1)

    def _masked_summaries(
        self, plan: ResidentPredicate, expressions: List[Expr]
    ) raises -> DataFrame:
        # One selection feeds every ordinary field and every ordered pair.
        # Retain uploads through the first queue drain even on binding errors.
        var dummy = _NativeReservation(self._scope, 1, owned=1)
        var ctx = self._scope.context()
        var bits = ctx.enqueue_create_buffer[DType.uint8](1)
        var inputs = List[NumericView]()
        for name in plan.inputs:
            inputs.append(resident_view(self._columns[name], bits))
        var mask = enqueue_resident_mask(
            ctx,
            self._scope,
            plan,
            inputs,
            bits,
            self._columns,
            self._text,
            0,
            self._rows,
        )
        var result: DataFrame
        try:
            result = self._summaries(
                resident_region(self._schema),
                expressions,
                True,
                Optional(mask.flags.copy()),
            )
        except error:
            try:
                self._scope.synchronize()
            except:
                pass
            _ = (mask^, inputs^, bits^, dummy^)
            raise error^
        _ = (mask^, inputs^, bits^, dummy^)
        return result^

    def _summaries(
        self,
        var region: LazyFrame,
        expressions: List[Expr],
        filtered: Bool,
        selection: Optional[DeviceBuffer[DType.uint32]],
        *,
        separate_direct: Bool = False,
    ) raises -> DataFrame:
        if (
            separate_counts(self._schema, expressions, filtered)
            or separate_direct
        ):
            var names = List[String]()
            var ordinary = List[Expr]()
            for expr in expressions:
                if expr._name in names:
                    raise Error("Duplicate resident output name")
                names.append(expr._name.copy())
                if not direct_count(expr):
                    ordinary.append(expr.copy())
            var outputs = Dict[String, Series]()
            if ordinary:
                var result = self._numeric_summaries(
                    region^, ordinary, filtered, selection
                )
                for field in result._columns:
                    outputs[field.name()] = field.copy()
            resident_counts(
                self._scope,
                self._rows,
                self._columns,
                self._text,
                expressions,
                selection,
                outputs,
            )
            var columns = List[Series]()
            for name in names:
                columns.append(outputs[name].copy())
            return DataFrame(columns^)
        return self._numeric_summaries(
            region^, expressions, filtered, selection
        )

    def _numeric_summaries(
        self,
        var region: LazyFrame,
        expressions: List[Expr],
        filtered: Bool,
        selection: Optional[DeviceBuffer[DType.uint32]],
    ) raises -> DataFrame:
        for expression in expressions:
            if expression._nodes and expression._nodes[
                len(expression._nodes) - 1
            ].op in [CORR, COV]:
                return self._mixed_summaries(
                    region, expressions, filtered, selection
                )
        return self._ordinary_summaries(
            region^, expressions, filtered, selection
        )

    def _mixed_summaries(
        self,
        region: LazyFrame,
        expressions: List[Expr],
        filtered: Bool,
        selection: Optional[DeviceBuffer[DType.uint32]],
    ) raises -> DataFrame:
        # Preserve the requested output order while sharing a scan for each
        # ordered pair. All groups use the same snapshot and predicate chain.
        var groups, ordinary = group_pairs(expressions)
        if not ordinary and len(groups) == 1:
            return resident_pairs(
                self._scope, self._columns, region, expressions, selection
            )
        var outputs = Dict[String, Series]()
        if ordinary:
            var result = self._ordinary_summaries(
                region.copy(), ordinary, filtered, selection
            )
            for field in result._columns:
                outputs[field.name()] = field.copy()
        for group in groups:
            var result = resident_pairs(
                self._scope, self._columns, region, group, selection
            )
            for field in result._columns:
                outputs[field.name()] = field.copy()
        var columns = List[Series](capacity=len(expressions))
        for expression in expressions:
            columns.append(outputs[expression._name].copy())
        return DataFrame(columns^)

    def _ordinary_scan[
        moments: Bool
    ](
        self,
        binding: PredicateComposition,
        mask: UInt32 = 0,
        proof: UInt32 = UInt32.max,
        selection: Optional[DeviceBuffer[DType.uint32]] = None,
    ) raises -> ComposedScan:
        # A numeric predicate can execute inside the field grid. Keep it
        # fused when the full grid would exceed the remaining reservation.
        var live, _, budget = self._scope.info()
        if (
            not self._rows
            or selection
            or budget < 0
            or resident_scan_bytes(
                binding.bundle, binding.program, moments, self._rows
            )
            <= budget - live
        ):
            return self._summary_scan[moments](binding, mask, proof, selection)
        var low = 1
        var high = self._rows
        _ = self._scope.check(
            resident_scan_bytes(binding.bundle, binding.program, moments, 1)
        )
        while low < high:
            var mid = low + (high - low + 1) // 2
            if (
                resident_scan_bytes(
                    binding.bundle, binding.program, moments, mid
                )
                <= budget - live
            ):
                low = mid
            else:
                high = mid - 1
        var carry = Optional[ComposedScan]()
        for start in range(0, self._rows, low):
            var part = self._summary_scan[moments](
                binding,
                mask,
                proof,
                start=start,
                rows=min(low, self._rows - start),
                carry=carry^,
            )
            carry = part^
        return carry.take()

    def _ordinary_summaries(
        self,
        var region: LazyFrame,
        expressions: List[Expr],
        filtered: Bool,
        selection: Optional[DeviceBuffer[DType.uint32]],
    ) raises -> DataFrame:
        var requested = expressions.copy()
        var nulls = List[String]()
        for idx in range(len(requested)):
            ref expr = requested[idx]
            if not expr._nodes:
                raise Error("Empty resident expression")
            ref root = expr._nodes[len(expr._nodes) - 1]
            if root.op == NULL_COUNT:
                root.op = COUNT
                nulls.append(expr._name.copy())
        var selected = String("__resident_selected")
        if nulls and filtered:
            # A non-null field counts every matching row. Keep the auxiliary
            # output private even when users choose the same alias.
            var outputs = List[String]()
            for expr in requested:
                outputs.append(expr._name.copy())
            while selected in outputs:
                selected += "_"
            if not self._columns:
                raise Error("Expected a resident column")
            var name = self._schema.columns()[0].copy()
            for candidate in self._schema.columns():
                if candidate in self._columns and supported_dtype(
                    self._columns[candidate].logical
                ):
                    name = candidate.copy()
                    break
            if name not in self._columns or not supported_dtype(
                self._columns[name].logical
            ):
                raise Error("Unsupported resident summary type")
            var zero = lit(Int64(0))
            if self._columns[name].logical == DataType.FLOAT32:
                zero = lit(Float32(0))
            elif self._columns[name].logical == DataType.INT32:
                zero = lit(Int32(0))
            requested.append(col(name).fill_null(zero).count().alias(selected))
        if selection:
            region = self._masked_region(requested)
        region = region.select_exprs(requested)
        var moments = plan_moments(region)
        var result: DataFrame
        if moments:
            ref plan = moments.value()
            var masks = moment_masks(plan)
            var scan = self._ordinary_scan[True](
                plan.selected, masks[0], masks[1], selection
            )
            result = finish_global_moments_math(plan, scan, cpu_compatible=True)
        else:
            var matched = plan_predicates(region, allow_simple=True)
            if not matched:
                raise Error("Unsupported resident summary")
            ref plan = matched.value()
            var scan = self._ordinary_scan[False](plan, selection=selection)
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
        var rows = self._rows
        if filtered:
            rows = Int(result.column(selected).int64().value(0))
        var columns = List[Series]()
        for name in result.columns():
            if filtered and name == selected:
                continue
            var column = result.column(name)
            if name in nulls:
                column = Series(
                    name, Column[Int64]([Int64(rows) - column.int64().value(0)])
                )
            columns.append(column^)
        return DataFrame(columns^)

    def select(
        self, expression: Expr, *, predicate: Optional[Expr] = None
    ) raises -> DataFrame:
        """Run a summary, keeping the specialized single-sum path."""
        var accepted = plan_sum(expression, self._schema)
        if self._filters or not accepted:
            return self.select([expression.copy()], predicate=predicate)
        var plan = accepted.take()
        if predicate:
            ref condition = predicate.value()
            if not len(condition._nodes) or not _predicate(
                plan, condition, len(condition._nodes) - 1
            ):
                return self.select([expression.copy()], predicate=predicate)
        ref owner = self._columns[plan.column]
        if not owner.length:
            return _sum_frame(plan, 0, 0, 0)
        # Launchers use two partial arrays, one count array and a dummy bitmap.
        # Keep both device and host copies charged until the final wait.
        var width = 12 if plan.dtype == DataType.FLOAT32 else 20
        var live, _, budget = self._scope.info()
        var window = owner.length
        if (
            budget >= 0
            and 2 * width * _partials(owner.length) + 1 > budget - live
        ):
            _ = self._scope.check(2 * width + 1)
            window = ((budget - live - 1) // (2 * width)) * BLOCK_SIZE
        # Merge in the accumulator type. Only the final total is subject
        # to min_count and the Int64 result range check.
        var total = Int128(0)
        var floating = Float64(0)
        var count = 0
        for start in range(0, owner.length, window):
            var rows = min(window, owner.length - start)
            var bytes = _partials(rows) * width
            var scratch = _NativeReservation(
                self._scope, 2 * bytes + 1, staging=bytes
            )
            var timings = HandoffTimings()
            if plan.dtype == DataType.FLOAT32:
                var result = _resident_float32_sum(
                    plan,
                    [
                        owner._storage[NativeColumn[DType.float32]].view(
                            start, rows
                        )
                    ],
                    self._scope,
                    timings,
                )
                floating += result[0]
                count += result[1]
            else:
                var result: Tuple[Int128, Int]
                if plan.dtype == DataType.INT32:
                    result = _resident_integer_sum[DType.int32](
                        plan,
                        [
                            owner._storage[NativeColumn[DType.int32]].view(
                                start, rows
                            )
                        ],
                        self._scope,
                        timings,
                    )
                else:
                    result = _resident_integer_sum[DType.int64](
                        plan,
                        [
                            owner._storage[NativeColumn[DType.int64]].view(
                                start, rows
                            )
                        ],
                        self._scope,
                        timings,
                    )
                total += result[0]
                count += result[1]
            self._scope.record_download(bytes)
            _ = scratch^
        return _sum_frame(plan, total, floating, count)

    def topk_indices(
        self,
        name: String,
        k: Int,
        *,
        descending: Bool = True,
        nulls_last: Bool = False,
    ) raises -> List[Int]:
        """Stable original positions for a resident numeric or temporal key, suitable for take()."""
        var fields = List[Series]()
        return self._ranked(name, k, descending, nulls_last, fields)

    def topk(
        self,
        name: String,
        k: Int,
        *,
        columns: List[String] = List[String](),
        descending: Bool = True,
        nulls_last: Bool = False,
    ) raises -> DataFrame:
        """Gather up to 1,024 winning rows in stable rank order.

        The sort key and predicate columns may be omitted from the result.
        An empty projection requests all snapshot columns.
        """
        var schema = self._projected_schema(columns)
        var fields = schema._columns.copy()
        var rows = self._ranked(name, k, descending, nulls_last, fields)
        return DataFrame(fields^, height=len(rows))

    def _ranked(
        self,
        name: String,
        k: Int,
        descending: Bool,
        nulls_last: Bool,
        mut fields: List[Series],
    ) raises -> List[Int]:
        if k < 1 or k > MAX_TOPK:
            raise Error("Resident Top-K requires k in [1, 1024]")
        if name not in self._columns:
            raise Error("Unknown resident column: " + name)
        ref owner = self._columns[name]
        var encoding = ranking_type(owner.logical)
        comptime for i in range(len(TOPK_TYPES)):
            comptime D = TOPK_TYPES[i]
            if encoding == DataType.of(D):
                return self._rank[D](
                    owner._storage[NativeColumn[D]],
                    k,
                    descending,
                    nulls_last,
                    fields,
                )
        raise Error(
            "Resident Top-K requires a numeric or temporal key through 64 bits"
        )

    def _rank[
        D: DType
    ](
        self,
        column: NativeColumn[D],
        limit: Int,
        descending: Bool,
        nulls_last: Bool,
        mut fields: List[Series],
    ) raises -> List[Int]:
        var plan = Optional[ResidentPredicate]()
        if self._filters:
            plan = resident_predicate(self._schema, self._filters)
            if not plan:
                raise Error("Unsupported resident filter")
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
        var mask = Optional[ResidentMask]()
        var selected = Optional[DeviceBuffer[DType.uint32]]()
        var inputs = List[NumericView]()
        try:
            if plan:
                for name in plan.value().inputs:
                    inputs.append(resident_view(self._columns[name], bits))
                mask = enqueue_resident_mask(
                    ctx,
                    self._scope,
                    plan.value(),
                    inputs,
                    bits,
                    self._columns,
                    self._text,
                    0,
                    column.length,
                )
                selected = mask.value().flags.copy()
            rank.enqueue[D](
                column.values().create_sub_buffer[D](
                    column.value_offset, column.length
                ),
                bits,
                descending,
                bit_offset=column.validity_bit_offset,
                nullable=column.has_validity(),
                nulls_last=nulls_last,
                selected=selected,
            )
            self._scope.enqueue_download(
                ctx,
                rank.ids.create_sub_buffer[DType.uint32](0, k),
                ids.unsafe_ptr(),
            )
            self._scope.synchronize()
        except error:
            self._scope.synchronize()
            _ = (inputs^, mask^, bits^, rank^, staging^, ids^)
            raise error^
        _ = (inputs^, mask^, bits^, staging^)
        for ticket in ids:
            if ticket == NO_TICKET:
                continue
            var row = Int(ticket & ~CLASS_BIT)
            if row >= column.length:
                raise Error("Invalid Metal Top-K row")
            result.append(row)
        # The merge places unused tickets last. Keep rank buffers live
        # while projected columns gather in the same device order.
        for i in range(len(fields)):
            var field = fields[i].copy()
            if field.name() in self._text:
                fields[i] = self._text[field.name()][].read(
                    self._scope,
                    field,
                    0,
                    self._rows,
                    len(result),
                    rank.ids.copy(),
                )
                continue
            fields[i] = read_selected(
                self._scope,
                self._columns[field.name()],
                field,
                rank.ids,
                len(result),
            )
        _ = rank^
        return result^
