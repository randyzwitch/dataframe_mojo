"""Encode native key spans on Metal, sort row tickets, and gather the requested rows."""
from max.gpu.host import DeviceBuffer
from std.sys import size_of
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.boolean import BoolColumn
from dataframe.series import Storage
from dataframe.kernels.search_sorted import _less
from .accelerator.gpu.packed_bool_input import place_packed_bool
from .accelerator.gpu.lexicographic_sort import SORT_TILE
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.sort_encode import encode_sort_span
from .accelerator.gpu.target import METAL_TARGET, MetalContext
from .accelerator.gpu.typed_storage import (
    NativeColumn,
    NativeColumnAny,
    _NativeReservation,
)
from .general_sort_plan import (
    GeneralSort,
    SORT_DTYPES,
    SortField,
    plan_general_sort,
)
from .row_selection import gather_row_tickets
from .row_selection_layout import row_scan_frame
from .ticket_file import TicketFile, TicketReader, TICKET_PAGE
from .ticket_sort import sort_tickets, ticket_capacity


struct _SortInputs(Movable):
    var columns: List[NativeColumnAny]
    var signed_wide: List[NativeColumn[DType.int128]]
    var unsigned_wide: List[NativeColumn[DType.uint128]]
    var constants: List[Series]

    def __init__(out self):
        self.columns = List[NativeColumnAny]()
        self.signed_wide = List[NativeColumn[DType.int128]]()
        self.unsigned_wide = List[NativeColumn[DType.uint128]]()
        self.constants = List[Series]()

    def keep[D: DType](mut self, column: NativeColumn[D]) raises:
        comptime if D == DType.int128:
            self.signed_wide.append(
                rebind[NativeColumn[DType.int128]](column).copy()
            )
        elif D == DType.uint128:
            self.unsigned_wide.append(
                rebind[NativeColumn[DType.uint128]](column).copy()
            )
        else:
            self.columns.append(NativeColumnAny(column))


def _enqueue_span[
    width: Int, signed_key: Bool, floating: Bool, C: DType
](
    ctx: MetalContext,
    scope: Scope,
    field: SortField,
    codes: DeviceBuffer[C],
    raw: DeviceBuffer[DType.uint8],
    bits: DeviceBuffer[DType.uint8],
    rows: Int,
    count: Int,
    base: Int,
    bit_offset: Int,
    value_bit_offset: Int,
    nullable: Bool,
    broadcast: Bool,
    mut times: HandoffTimings,
) raises:
    comptime if METAL_TARGET:
        var flags = (
            UInt32(field.descending)
            | (UInt32(field.nulls_last) << 1)
            | (UInt32(nullable) << 2)
            | (UInt32(broadcast) << 3)
            | (UInt32(field.class_plane) << 4)
            | (UInt32(value_bit_offset) << 5)
        )
        var started = Int(perf_counter_ns())
        ctx.enqueue_function[encode_sort_span[width, signed_key, floating, C]](
            raw,
            bits,
            codes,
            UInt32(rows),
            UInt32(count),
            UInt32(base),
            UInt32(field.plane),
            UInt64(bit_offset),
            flags,
            grid_dim=(count + SORT_TILE - 1) // SORT_TILE,
            block_dim=SORT_TILE,
        )
        scope.record_launches(1)
        times.kernel_ns += Int(perf_counter_ns()) - started


def _encode_packed_field[
    C: DType
](
    ctx: MetalContext,
    scope: Scope,
    source: Series,
    field: SortField,
    mut owners: _SortInputs,
    codes: DeviceBuffer[C],
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises:
    var base = 0
    for chunk in source.chunks():
        if not len(chunk):
            continue
        var started = Int(perf_counter_ns())
        ref physical = chunk._data[BoolColumn]
        var broadcast = physical.is_constant()
        var mapped = chunk.copy()
        if broadcast:
            owners.constants.append(Series(chunk.name(), physical._resized(1)))
            mapped = owners.constants[len(owners.constants) - 1].copy()
        var views = place_packed_bool(
            mapped, scope, zero_copy, owners.columns, True
        )
        ref key = views[0]
        times.upload_ns += Int(perf_counter_ns()) - started
        _enqueue_span[1, False, False, C](
            ctx,
            scope,
            field,
            codes,
            key.values,
            key.bits,
            len(source),
            len(chunk),
            base,
            key.bit_offset,
            key.value_bit_offset,
            key.nullable,
            broadcast,
            times,
        )
        base += len(chunk)
    if base != len(source):
        raise Error("Metal sort inputs do not cover the declared row count")


def _encode_field[
    D: DType, C: DType
](
    scope: Scope,
    ctx: MetalContext,
    source: Series,
    field: SortField,
    mut owners: _SortInputs,
    codes: DeviceBuffer[C],
    empty: DeviceBuffer[DType.uint8],
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises:
    comptime if not METAL_TARGET:
        raise Error("Metal sort requires an Apple compilation target")
    else:
        var base = 0
        for chunk in source.chunks():
            if not len(chunk):
                continue
            var started = Int(perf_counter_ns())
            ref physical = chunk._data[Column[Scalar[D]]]
            var broadcast = physical.is_constant()
            var key: NativeColumn[D]
            if broadcast:
                owners.constants.append(
                    Series(chunk.name(), physical._resized(1))
                )
                key = _place[D](
                    scope,
                    owners.constants[len(owners.constants) - 1],
                    zero_copy,
                )
            else:
                key = _place[D](scope, chunk, zero_copy)
            owners.keep(key)
            comptime bytes = size_of[Scalar[D]]()
            var raw = key.values().create_sub_buffer[DType.uint8](
                checked_mul(key.value_offset, bytes),
                checked_mul(key.length, bytes),
            )
            var validity = key.validity()
            var bits = validity.take() if validity else empty.copy()
            times.upload_ns += Int(perf_counter_ns()) - started
            _enqueue_span[8 * bytes, D.is_signed(), D.is_floating_point(), C](
                ctx,
                scope,
                field,
                codes,
                raw,
                bits,
                len(source),
                len(chunk),
                base,
                key.validity_bit_offset,
                0,
                key.has_validity(),
                broadcast,
                times,
            )
            base += len(chunk)
        if base != len(source):
            raise Error("Metal sort inputs do not cover the declared row count")


def _sort_window[
    C: DType
](
    scope: Scope,
    frame: DataFrame,
    plan: GeneralSort,
    limit: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
    *,
    ranks: List[Int] = List[Int](),
) raises -> List[UInt32]:
    var n = frame.height()
    var count = checked_mul(n, plan.planes)
    var capacity = ticket_capacity(n, limit)
    var scratch = checked_add(
        1,
        checked_add(
            checked_mul(count, size_of[Scalar[C]]()), checked_mul(capacity, 8)
        ),
    )
    var reservation = _NativeReservation(scope, scratch)
    var ctx = scope.context()
    var codes = ctx.enqueue_create_buffer[C](count)
    var first = ctx.enqueue_create_buffer[DType.uint32](capacity)
    var second = ctx.enqueue_create_buffer[DType.uint32](capacity)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var owners = _SortInputs()
    var tickets = List[UInt32](
        length=len(ranks) if ranks else limit, fill=UInt32.max
    )
    try:
        for field in plan.fields:
            if field.dtype == DataType.BOOL:
                _encode_packed_field[C](
                    ctx,
                    scope,
                    frame.column(field.name),
                    field,
                    owners,
                    codes,
                    zero_copy,
                    times,
                )
                continue
            var encoding = (
                field.dtype.physical() if field.dtype.is_temporal() else field.dtype
            )
            comptime for t in range(len(SORT_DTYPES)):
                comptime D = SORT_DTYPES[t]
                comptime if C == DType.uint64 or size_of[Scalar[D]]() <= 4:
                    if encoding == DataType.of(D):
                        _encode_field[D, C](
                            scope,
                            ctx,
                            frame.column(field.name),
                            field,
                            owners,
                            codes,
                            empty,
                            zero_copy,
                            times,
                        )
        var started = Int(perf_counter_ns())
        var result = sort_tickets[C](
            ctx, scope, codes, n, plan.planes, limit, first, second
        )
        if ranks:
            # Coalesce consecutive ranks but never transfer an unrequested gap.
            var i = 0
            while i < len(ranks):
                var end = i + 1
                while end < len(ranks) and ranks[end] == ranks[end - 1] + 1:
                    end += 1
                ctx.enqueue_copy(
                    tickets.unsafe_ptr().unsafe_offset(i),
                    result.create_sub_buffer[DType.uint32](ranks[i], end - i),
                )
                i = end
        else:
            ctx.enqueue_copy(
                tickets.unsafe_ptr(),
                result.create_sub_buffer[DType.uint32](0, limit),
            )
        scope.synchronize()
        scope.record_download(4 * len(tickets))
        times.kernel_ns += Int(perf_counter_ns()) - started
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (owners^, codes^, first^, second^, empty^, reservation^, tickets^)
        raise error^
    _ = (owners^, codes^, first^, second^, empty^, reservation^)
    return tickets^


def _merge_runs[
    D: DType
](
    keys: Column[Scalar[D]],
    field: SortField,
    left: List[UInt32],
    right: List[UInt32],
    limit: Int,
) -> List[UInt32]:
    # The earlier source run wins ties. Null placement is independent
    # of direction, and _less orders NaNs after all other valid values.
    var constant = keys.is_constant()
    var count = min(limit, len(left) + len(right))
    var output = List[UInt32](capacity=count)
    var i = 0
    var j = 0
    while len(output) < count:
        var take_right = i == len(left)
        if not constant and not take_right and j < len(right):
            var a = Int(left[i])
            var b = Int(right[j])
            var va = keys._valid(a)
            var vb = keys._valid(b)
            if va != vb:
                take_right = vb == field.nulls_last
            elif va:
                take_right = _less[D](
                    keys._get(a), keys._get(b)
                ) if field.descending else _less[D](keys._get(b), keys._get(a))
        if take_right:
            output.append(right[j])
            j += 1
        else:
            output.append(left[i])
            i += 1
    return output^


def _chunk_index(ends: List[Int], row: Int) -> Int:
    var lo = 0
    var hi = len(ends)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if row < ends[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _compare_storage(
    a: Storage, i: Int, b: Storage, j: Int, field: SortField
) raises -> Int:
    # Negative means the older (left) row precedes the right row.
    # A tie must leave the next key in control, including NaNs and zeros.
    if a.isa[BoolColumn]():
        ref x = a[BoolColumn]
        ref y = b[BoolColumn]
        var vx = x.constant_valid() if x.is_constant() else x._valid(i)
        var vy = y.constant_valid() if y.is_constant() else y._valid(j)
        if vx != vy:
            return -1 if vx == field.nulls_last else 1
        if not vx:
            return 0
        var lhs = x.constant_value() if x.is_constant() else x._get(i)
        var rhs = y.constant_value() if y.is_constant() else y._get(j)
        if lhs == rhs:
            return 0
        return -1 if lhs == field.descending else 1
    comptime for t in range(len(SORT_DTYPES)):
        comptime D = SORT_DTYPES[t]
        if a.isa[Column[Scalar[D]]]():
            ref x = a[Column[Scalar[D]]]
            ref y = b[Column[Scalar[D]]]
            var vx = x.constant_valid() if x.is_constant() else x._valid(i)
            var vy = y.constant_valid() if y.is_constant() else y._valid(j)
            if vx != vy:
                return -1 if vx == field.nulls_last else 1
            if not vx:
                return 0
            var lhs = x.constant_value() if x.is_constant() else x._get(i)
            var rhs = y.constant_value() if y.is_constant() else y._get(j)
            var order = Int(_less[D](rhs, lhs)) - Int(_less[D](lhs, rhs))
            return -order if field.descending else order
    raise Error("Unsupported physical storage in Metal sort merge")


def _compare_rows(key: Series, a: Int, b: Int, field: SortField) raises -> Int:
    if not key.is_chunked():
        return _compare_storage(key._data, a, key._data, b, field)
    # Use the existing cumulative offsets and borrow each chunk's buffers.
    # Fields may have unrelated boundaries and nonzero bit offsets.
    ref chunks = key._chunked.value()[]
    var i = _chunk_index(chunks.ends, a)
    var j = _chunk_index(chunks.ends, b)
    var left = a - (chunks.ends[i - 1] if i else 0)
    var right = b - (chunks.ends[j - 1] if j else 0)
    return _compare_storage(
        chunks.arrays[i], left, chunks.arrays[j], right, field
    )


def _right_first(
    keys: List[Series],
    plan: GeneralSort,
    left: UInt32,
    right: UInt32,
) raises -> Bool:
    # Every left run precedes its right sibling in source order.
    for k in range(len(keys)):
        var order = _compare_rows(
            keys[k], Int(left), Int(right), plan.fields[k]
        )
        if order:
            return order > 0
    return False


def _spill_needed(rows: Int, window: Int, limit: Int, budget: Int) -> Bool:
    # A binary carry holds at most one K-prefix per level. Small top-K
    # queries therefore need no disk even on very large inputs.
    var levels = 1
    var span = window
    while span < rows:
        levels += 1
        span *= 2
    var retained = min(rows, levels * limit)
    var threshold = max(3 * TICKET_PAGE * 4, min(budget, 64 * 1024 * 1024))
    return 4 * retained > threshold


def _merge_spilled(
    keys: List[Series],
    plan: GeneralSort,
    var source: TicketFile,
    rows: Int,
    var width: Int,
    limit: Int,
    ranks: List[Int],
    mut times: HandoffTimings,
) raises -> List[UInt32]:
    # Each run covers width input rows (except the last) and holds
    # min(width, K) tickets. Reconstruct boundaries without an in-memory
    # run directory. Only two streams coexist regardless of run count.
    source.finish()
    times.sort_spill_bytes += source.length * 4
    while width < rows:
        var output = TicketFile()
        var start = 0
        var page = List[UInt32](capacity=TICKET_PAGE)
        for base in range(0, rows, 2 * width):
            var left_count = min(limit, min(width, rows - base))
            var right_count = min(
                limit, max(0, min(width, rows - base - width))
            )
            var left = TicketReader(start, left_count)
            var right = TicketReader(start + left_count, right_count)
            start += left_count + right_count
            for _ in range(min(limit, left_count + right_count)):
                var take_right = left.remaining == 0
                if not take_right and right.remaining:
                    take_right = _right_first(
                        keys, plan, left.front(source), right.front(source)
                    )
                if take_right:
                    page.append(right.front(source))
                    right.advance()
                else:
                    page.append(left.front(source))
                    left.advance()
                if len(page) == TICKET_PAGE:
                    output.append(page)
                    page.clear()
        if start != source.length:
            raise Error("Unexpected temporary Metal sort run length")
        output.append(page)
        output.finish()
        times.sort_spill_bytes += output.length * 4
        source = output^
        width *= 2
    if source.length != limit:
        raise Error("Incomplete temporary Metal sort prefix")
    if ranks:
        # Quantiles need only the requested global positions. Preserve
        # arbitrary order and repeated ranks without materializing K.
        var selected = List[UInt32](capacity=len(ranks))
        var one = List[UInt32](length=1, fill=0)
        for rank in ranks:
            source.read(rank, one, 1)
            selected.append(one[0])
        return selected^
    var result = List[UInt32](length=limit, fill=0)
    source.read(0, result, limit)
    return result^


def _merge_key_runs(
    keys: List[Series],
    plan: GeneralSort,
    left: List[UInt32],
    right: List[UInt32],
    limit: Int,
) raises -> List[UInt32]:
    # Keep the typed loop for a single contiguous numeric key.
    if len(keys) == 1 and not keys[0].is_chunked():
        ref source = keys[0]
        comptime for t in range(len(SORT_DTYPES)):
            comptime D = SORT_DTYPES[t]
            if source._data.isa[Column[Scalar[D]]]():
                return _merge_runs[D](
                    source._data[Column[Scalar[D]]],
                    plan.fields[0],
                    left,
                    right,
                    limit,
                )
    var count = min(limit, len(left) + len(right))
    var output = List[UInt32](capacity=count)
    var i = 0
    var j = 0
    while len(output) < count:
        var take_right = i == len(left)
        if not take_right and j < len(right):
            take_right = _right_first(keys, plan, left[i], right[j])
        if take_right:
            output.append(right[j])
            j += 1
        else:
            output.append(left[i])
            i += 1
    return output^


def _sorted_rows[
    C: DType
](
    scope: Scope,
    frame: DataFrame,
    plan: GeneralSort,
    limit: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
    *,
    ranks: List[Int] = List[Int](),
) raises -> List[UInt32]:
    """Stable prefix or requested global ranks, under the query's device limit."""
    for rank in ranks:
        if rank < 0 or rank >= limit:
            raise Error("Metal sort rank outside selected prefix")
    var info = scope.info()
    if info[2] < 0:
        return _sort_window[C](
            scope, frame, plan, limit, zero_copy, times, ranks=ranks
        )
    var sources = List[Series]()
    var names = List[String]()
    var keys = List[Series]()
    # Every input row can occupy all planes, two ticket buffers and one
    # readback slot. Budget for a separate validity span per source chunk.
    var row_bytes = checked_add(
        checked_mul(plan.planes, size_of[Scalar[C]]()), 12
    )
    for field in plan.fields:
        var source = frame.column(field.name)
        keys.append(source.copy())
        if field.dtype == DataType.BOOL:
            # Two packed bitmaps, both in staging and on the device.
            # A one-row fragment still needs one byte for each bitmap.
            row_bytes = checked_add(row_bytes, 4)
        else:
            var physical = (
                field.dtype.physical() if field.dtype.is_temporal() else field.dtype
            )
            row_bytes = checked_add(row_bytes, physical.bit_width() // 8 + 2)
        if field.name not in names:
            names.append(field.name.copy())
            sources.append(source^)
    var window = (info[2] - info[0] - 1) // row_bytes
    if window < 1:
        _ = scope.check(1 + row_bytes)
        raise Error("Invalid Metal sort window")
    if window >= frame.height():
        # A single run can transfer just the selected ranks. Copy exact
        # slices so that page-aligned mappings cannot exhaust the budget.
        var bytes = checked_mul(len(ranks) if ranks else limit, 4)
        var staging = _NativeReservation(scope, bytes, staging=bytes)
        var result = _sort_window[C](
            scope, frame, plan, limit, False, times, ranks=ranks
        )
        _ = staging^
        return result^
    var spill = Optional[TicketFile]()
    if _spill_needed(frame.height(), window, limit, info[2]):
        spill = TicketFile()
    var runs = List[List[UInt32]]()
    for start in range(0, frame.height(), min(window, frame.height())):
        var count = min(window, frame.height() - start)
        var retained = min(limit, count)
        var spans = List[Series](capacity=len(sources))
        for source in sources:
            spans.append(source.slice(start, count))
        var piece = DataFrame(spans^)
        var bytes = checked_mul(retained, 4)
        var staging = _NativeReservation(scope, bytes, staging=bytes)
        var tickets = _sort_window[C](
            scope, piece, plan, retained, False, times
        )
        _ = staging^
        var began = Int(perf_counter_ns())
        for i in range(len(tickets)):
            tickets[i] += UInt32(start)
        if spill:
            spill.value().append(tickets)
            times.finish_ns += Int(perf_counter_ns()) - began
            continue
        # Binary carry keeps just one merged prefix per level. A ticket
        # outside a run's first K positions cannot make the global top K.
        var level = 0
        while level < len(runs) and runs[level]:
            tickets = _merge_key_runs(keys, plan, runs[level], tickets, limit)
            runs[level] = List[UInt32]()
            level += 1
        if level == len(runs):
            runs.append(tickets^)
        else:
            runs[level] = tickets^
        times.finish_ns += Int(perf_counter_ns()) - began
    var began = Int(perf_counter_ns())
    if spill:
        var merged = _merge_spilled(
            keys,
            plan,
            spill.take(),
            frame.height(),
            window,
            limit,
            ranks,
            times,
        )
        times.finish_ns += Int(perf_counter_ns()) - began
        return merged^
    var result = List[UInt32]()
    for level in range(len(runs)):
        if runs[level]:
            if result:
                result = _merge_key_runs(keys, plan, runs[level], result, limit)
            else:
                swap(result, runs[level])
    # Ranks index the merged prefix, never a local run. Preserve order
    # and duplicates because interpolation consumers supply their own map.
    if ranks:
        var selected = List[UInt32](capacity=len(ranks))
        for rank in ranks:
            selected.append(result[rank])
        result = selected^
    times.finish_ns += Int(perf_counter_ns()) - began
    return result^


def execute_general_sort(
    region: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var matched = plan_general_sort(region)
    if not matched:
        raise Error("Metal sort did not accept this region")
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var plan = matched.take()
    var frame = row_scan_frame(region, 0)
    var n = frame.height()
    var limit = min(n, plan.limit) if plan.limit >= 0 else n
    var times = HandoffTimings()
    if not limit:
        return (frame.clear(), times^)
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var started = Int(perf_counter_ns())
    _ = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    var tickets: List[UInt32]
    if plan.compact:
        tickets = _sorted_rows[DType.uint32](
            scope, frame, plan, limit, zero_copy, times
        )
    else:
        tickets = _sorted_rows[DType.uint64](
            scope, frame, plan, limit, zero_copy, times
        )
    started = Int(perf_counter_ns())
    var result = gather_row_tickets(frame, tickets, ordered=False)
    times.finish_ns += Int(perf_counter_ns()) - started
    scope.mark_success()
    return (result^, times^)
