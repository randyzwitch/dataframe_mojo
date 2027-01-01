"""Materialized integer, floating-point and coded-string equality joins on Metal."""

from std.ffi import external_call
from std.memory import ArcPointer, Pointer
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from dataframe import DataFrame, DataType, LazyFrame, Series
from dataframe.kernels.gather import take_parallel, take_sorted_chunked
from dataframe.parallel import configured_workers, worker_count
from dataframe.join_type import JOIN_FULL, JOIN_INNER, JOIN_LEFT, JOIN_RIGHT
from dataframe.planning.model import AGG
from dataframe.vector.selection_batches import SelectionBatch, SelectionBatches
from dataframe.joins.validate import check_side_unique, key_columns
from .accelerator.faults import data_fault
from .accelerator.gpu.equijoin import (
    locate_join_ranges,
    emit_join_pairs,
    emit_single_outer_build_tickets,
    insert_unique_join_keys,
    probe_unique_join_keys,
    emit_unique_inner_join_pairs,
    JOIN_CODE_OUT_OF_DOMAIN,
    JOIN_INVALID_RANGE,
    JOIN_HASH_FALLBACK,
    JOIN_SCAN_BLOCK,
    scan_join_counts,
    scan_join_tiles,
    carry_join_counts,
    carry_join_tiles,
)
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.shared_pages import SharedPages
from .accelerator.gpu.target import METAL_TARGET, MetalContext
from .accelerator.gpu.typed_storage import _NativeReservation
from .equijoin_inputs import (
    JoinInputs,
    JoinWindow,
    _JoinLabels,
    _encode_join_windows,
)
from .equijoin_plan import EquiJoinPlan, equijoin_key, plan_equijoin
from .row_selection import gather_row_tickets
from .row_selection_layout import row_scan_frame
from .join_ranges import JoinRanges
from .join_group_pages import GroupTickets, GroupPages
from .ticket_file import TICKET_PAGE
from .ticket_sort import sort_tickets, ticket_capacity
from .equijoin_cost import equijoin_layout_keys
from .selection_group_plan import SelectionGroupPlan, plan_selection_group
from .selection_group_reduce import (
    execute_selection_group,
    execute_paged_group,
    grouped_selection_column_supported,
)


comptime JOIN_PAIRS_PER_THREAD = 4


def _scan_join_output[
    check_hash: Bool = False
](
    ctx: MetalContext,
    scope: Scope,
    starts: DeviceBuffer[DType.uint32],
    counts: DeviceBuffer[DType.uint32],
    fault: DeviceBuffer[DType.uint32],
    probes: Int,
    build_rows: Int,
    outer: Bool,
) raises -> Int:
    var sizes = List[Int]()
    var rows = probes
    var words = 0
    while rows > 1 or not sizes:
        rows = (rows + JOIN_SCAN_BLOCK - 1) // JOIN_SCAN_BLOCK
        sizes.append(rows)
        words += rows
    var reserved = _NativeReservation(scope, checked_mul(words, 8))
    var levels = List[DeviceBuffer[DType.uint64]]()
    var status = List[UInt32](length=1, fill=UInt32.max)
    var total = List[UInt64](length=1, fill=UInt64.max)
    try:
        for size in sizes:
            levels.append(ctx.enqueue_create_buffer[DType.uint64](size))
        ctx.enqueue_function[scan_join_counts[check_hash]](
            starts,
            counts,
            levels[0],
            UInt32(probes),
            UInt32(build_rows),
            UInt32(outer),
            fault,
            grid_dim=sizes[0],
            block_dim=JOIN_SCAN_BLOCK,
        )
        scope.record_launches(1)
        for level in range(len(levels) - 1):
            ctx.enqueue_function[scan_join_tiles](
                levels[level],
                levels[level + 1],
                UInt32(sizes[level]),
                grid_dim=sizes[level + 1],
                block_dim=JOIN_SCAN_BLOCK,
            )
            scope.record_launches(1)
        for step in range(len(levels) - 2):
            var level = len(levels) - 3 - step
            ctx.enqueue_function[carry_join_tiles](
                levels[level],
                levels[level + 1],
                UInt32(sizes[level]),
                grid_dim=sizes[level + 1],
                block_dim=JOIN_SCAN_BLOCK,
            )
            scope.record_launches(1)
        if len(levels) > 1:
            ctx.enqueue_function[carry_join_counts](
                counts,
                levels[0],
                UInt32(probes),
                grid_dim=sizes[0],
                block_dim=JOIN_SCAN_BLOCK,
            )
            scope.record_launches(1)
        ctx.enqueue_copy(status.unsafe_ptr(), fault)
        ctx.enqueue_copy(total.unsafe_ptr(), levels[len(levels) - 1])
        scope.synchronize()
        scope.record_download(12)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (levels^, reserved^, status^, total^)
        raise error^
    _ = (levels^, reserved^)
    if status[0] & JOIN_CODE_OUT_OF_DOMAIN:
        raise data_fault("dictionary code exceeds equijoin key domain")
    comptime if check_hash:
        if status[0] & JOIN_HASH_FALLBACK:
            return -1
    if status[0] & JOIN_INVALID_RANGE:
        raise Error("Incomplete Metal equijoin range")
    if total[0] >= UInt64(UInt32.max):
        raise data_fault("equijoin output exceeds UInt32 ticket capacity")
    if outer and total[0] < UInt64(probes):
        raise Error("Incomplete outer equijoin tickets")
    return Int(total[0])


struct _JoinTickets(Movable):
    # Mapped pages stay alive through CPU gathering after their device view ends.
    var pages: Optional[SharedPages]
    var copied: List[UInt32]
    var length: Int

    def __init__(out self, var copied: List[UInt32] = List[UInt32]()):
        self.pages = None
        self.length = len(copied)
        self.copied = copied^

    def __init__(out self, var pages: SharedPages, length: Int):
        self.pages = pages^
        self.copied = List[UInt32]()
        self.length = length

    def span(self) -> Span[UInt32, origin_of(self)]:
        if self.pages:
            return Span(
                unsafe_ptr=Pointer[UInt32, origin_of(self)](
                    unsafe_from_address=self.pages.value().address
                ).unsafe_mut_cast[False](),
                length=self.length,
            )
        return Span(
            unsafe_ptr=Pointer[UInt32, origin_of(self)](
                unsafe_from_address=Int(self.copied.unsafe_ptr())
            ).unsafe_mut_cast[False](),
            length=self.length,
        )

    def take_copied(mut self) raises -> List[UInt32]:
        if self.pages:
            raise Error("Metal retained grouping requires copied join indices")
        var host = List[UInt32]()
        swap(host, self.copied)
        return host^


struct _JoinTicketBuffer(Movable):
    var pages: Optional[SharedPages]
    var copied: List[UInt32]
    var _device: Optional[DeviceBuffer[DType.uint32]]
    var reservation: _NativeReservation
    var length: Int

    def __init__(
        out self, ctx: MetalContext, scope: Scope, rows: Int, shared: Bool
    ) raises:
        var bytes = checked_mul(rows, 4)
        # Under a device budget preserve the exact compact allocation, as the
        # mapped buffer would also have to charge its rounded page capacity.
        var map = shared and scope.info()[2] < 0
        var page = Int(external_call["getpagesize", Int32]()) if map else 4
        var rounded = checked_add(bytes, page - 1) // page * page
        var reserved = _NativeReservation(
            scope,
            rounded,
            owned=0 if map else rounded,
            staging=rounded if map else 0,
        )
        if map:
            var pages = SharedPages(rounded, page)
            self._device = ctx.wrap_host_memory[DType.uint32](
                Pointer[UInt32, MutAnyOrigin](
                    unsafe_from_address=pages.address
                ),
                rounded // 4,
            )
            self.pages = pages^
        else:
            self._device = ctx.enqueue_create_buffer[DType.uint32](rows)
            self.pages = None
        self.copied = List[UInt32]()
        self.reservation = reserved^
        self.length = rows

    def __deinit__(deinit self):
        _ = self._device^
        _ = self.pages^
        _ = self.reservation^

    def device(self) -> DeviceBuffer[DType.uint32]:
        return self._device.value().copy()

    def initialize(
        self, ctx: MetalContext, value: UInt32, *, copied: Bool = True
    ) raises:
        if self.pages:
            var pointer = Pointer[UInt32, MutAnyOrigin](
                unsafe_from_address=self.pages.value().address
            )
            for row in range(self.length):
                pointer[unsafe_offset=row] = value
        elif copied:
            ctx.enqueue_memset(self._device.value(), value)

    def enqueue_read(mut self, ctx: MetalContext) raises -> Int:
        if self.pages:
            return 0
        self.copied = List[UInt32](length=self.length, fill=UInt32.max - 1)
        ctx.enqueue_copy(self.copied.unsafe_ptr(), self._device.value())
        return checked_mul(self.length, 4)

    def take_rows(mut self) -> _JoinTickets:
        self._device = None
        if self.pages:
            return _JoinTickets(self.pages.take(), self.length)
        var host = List[UInt32]()
        swap(host, self.copied)
        return _JoinTickets(host^)


def _read_outer_build(
    ctx: MetalContext,
    scope: Scope,
    mut output: _JoinTicketBuffer,
    nbuild: Int,
) raises -> _JoinTickets:
    try:
        var bytes = output.enqueue_read(ctx)
        scope.synchronize()
        scope.record_download(bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        raise error^
    var tickets = output.take_rows()
    for ticket in tickets.span():
        if ticket != UInt32.max and Int(ticket) >= nbuild:
            raise Error("Invalid build equijoin ticket")
    return tickets^


def _emit_single_outer_build(
    ctx: MetalContext,
    scope: Scope,
    starts: DeviceBuffer[DType.uint32],
    sorted_build: DeviceBuffer[DType.uint32],
    probes: Int,
    nbuild: Int,
    shared_output: Bool,
) raises -> _JoinTickets:
    var tickets = _JoinTicketBuffer(ctx, scope, probes, shared_output)
    try:
        # Leave an invalid ticket if any output lane fails to write.
        tickets.initialize(ctx, UInt32.max - 1)
        ctx.enqueue_function[emit_single_outer_build_tickets](
            starts,
            sorted_build,
            UInt32(probes),
            tickets.device(),
            grid_dim=(probes + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = tickets^
        raise error^
    return _read_outer_build(ctx, scope, tickets, nbuild)


struct _PairOrder(Movable):
    var last_row: Int
    var last_build: Int

    def __init__(out self):
        self.last_row = -1
        self.last_build = -1

    def consume(
        mut self,
        probe_rows: Span[UInt32, _],
        build_rows: Span[UInt32, _],
        probes: Int,
        nbuild: Int,
        outer: Bool,
    ) raises:
        if len(probe_rows) != len(build_rows):
            raise Error("Invalid Metal join ticket count")
        for pos in range(len(probe_rows)):
            var row = Int(probe_rows[pos])
            if (
                row >= probes
                or row < self.last_row
                or (outer and row > self.last_row + 1)
            ):
                raise Error("Invalid preserved equijoin ticket")
            if row != self.last_row:
                self.last_row = row
                self.last_build = -1
            var ticket = Int(build_rows[pos])
            if ticket == Int(UInt32.max):
                if not outer or self.last_build != -1:
                    raise Error("Invalid null equijoin ticket")
            elif ticket >= nbuild or ticket <= self.last_build:
                raise Error("Invalid build equijoin ticket")
            self.last_build = ticket

    def finish(self, probes: Int, outer: Bool) raises:
        if outer and self.last_row != probes - 1:
            raise Error("Incomplete outer equijoin tickets")


def _payload(
    left: DataFrame,
    right: DataFrame,
    plan: EquiJoinPlan,
    a: Span[UInt32, _],
    b: Span[UInt32, _],
    identity: Bool,
) raises -> DataFrame:
    var columns = left.select(
        plan.left_output
    )._columns.copy() if identity and plan.how == JOIN_LEFT else _gather(
        left,
        plan.left_output,
        a,
        probe_order=plan.how not in [JOIN_RIGHT, JOIN_FULL],
    )
    var extra = right.select(
        plan.right_output
    )._columns.copy() if identity and plan.how == JOIN_RIGHT else _gather(
        right, plan.right_output, b, probe_order=plan.how == JOIN_RIGHT
    )
    if plan.how == JOIN_FULL and plan.coalesce:
        # _join_rows appends right-only rows after all left tickets.
        # Preserve the matched key's left payload (including NaN bits).
        # Only gather the missing tail from the right and keep the left
        # field metadata even when every result came from the right.
        var split = len(a)
        while split and a[split - 1] == UInt32.max:
            split -= 1
        if split < len(a):
            var tail = List[Int](capacity=len(a) - split)
            for i in range(split, len(a)):
                tail.append(Int(b[i]))
            for k in range(len(plan.left_keys)):
                var c = left._index(plan.left_keys[k])
                var suffix = right.column(plan.right_keys[k]).take(tail)
                suffix._field_metadata = left._columns[c]._field_metadata
                columns[c] = columns[c].slice(0, split).append(suffix)
    for i in range(len(extra)):
        columns.append(extra[i].rename(plan.right_names[i]))
    return DataFrame(columns^, height=max(len(a), len(b)))


struct _PayloadWindows(Movable):
    """Gather materialized output as soon as a validated ticket page is ready."""

    var left: DataFrame
    var right: DataFrame
    var plan: EquiJoinPlan
    var grouped: GroupPages
    var parts: List[List[Series]]
    var matched: List[Bool]
    var rows: Int
    var finish_ns: Int

    def __init__(
        out self, left: DataFrame, right: DataFrame, plan: EquiJoinPlan
    ):
        self.left = left.copy()
        self.right = right.copy()
        self.plan = plan.copy()
        self.grouped = None
        self.parts = List[List[Series]]()
        self.matched = List[Bool]()
        self.rows = 0
        self.finish_ns = 0

    def _append(mut self, a: Span[UInt32, _], b: Span[UInt32, _]) raises:
        if self.rows + len(a) >= Int(UInt32.max):
            raise Error("equijoin output exceeds UInt32 ticket capacity")
        var frame = _payload(self.left, self.right, self.plan, a, b, False)
        if not self.parts:
            for _ in range(frame.width()):
                self.parts.append(List[Series]())
        for i in range(frame.width()):
            self.parts[i].append(frame._columns[i].copy())
        self.rows += len(a)

    def consume(
        mut self, probe: Span[UInt32, _], build: Span[UInt32, _]
    ) raises:
        var started = Int(perf_counter_ns())
        if self.grouped:
            self.grouped.value()[].append(probe, build)
            self.rows += len(probe)
            self.finish_ns += Int(perf_counter_ns()) - started
            return
        if self.plan.how == JOIN_FULL:
            if not self.matched:
                self.matched = List[Bool](
                    length=self.right.height(), fill=False
                )
            for ticket in build:
                if ticket != UInt32.max:
                    self.matched[Int(ticket)] = True
        if self.plan.how == JOIN_RIGHT:
            self._append(build, probe)
        else:
            self._append(probe, build)
        self.finish_ns += Int(perf_counter_ns()) - started

    def finish(mut self) raises -> DataFrame:
        # The full join's missing right rows follow every left probe.
        if self.matched:
            var a = List[UInt32]()
            var b = List[UInt32]()
            for i in range(len(self.matched)):
                if not self.matched[i]:
                    a.append(UInt32.max)
                    b.append(UInt32(i))
                    if len(b) == 4096:
                        self._append(Span(a), Span(b))
                        a.clear()
                        b.clear()
            if b:
                self._append(Span(a), Span(b))
        var columns = List[Series](capacity=len(self.parts))
        for parts in self.parts:
            columns.append(Series._from_chunks(parts))
        return DataFrame(columns^, height=self.rows)


comptime PayloadSink = Optional[ArcPointer[_PayloadWindows]]


def _emit_windows(
    ctx: MetalContext,
    scope: Scope,
    starts: DeviceBuffer[DType.uint32],
    ends: DeviceBuffer[DType.uint32],
    order: DeviceBuffer[DType.uint32],
    probes: Int,
    total: Int,
    var width: Int,
    nbuild: Int,
    outer: Bool,
    batches: PayloadSink,
    probe_start: Int = 0,
) raises -> Tuple[_JoinTickets, _JoinTickets]:
    """Stream globally numbered ticket windows, including split duplicate runs."""
    from dataframe.execution_settings import DEVICE_MEMORY_BUDGET_ERROR

    # Combine small device windows before gathering or spooling them.
    var capacity = total
    if batches:
        width = min(total, min(width, 65536))
        if width > 0:
            capacity = min(total, max(1, 4096 // width) * width)
    if (
        width < 1
        or checked_mul(capacity, 8) > scope.memory_info().process.headroom()
    ):
        raise Error(DEVICE_MEMORY_BUDGET_ERROR)
    var hold = _NativeReservation(
        scope, checked_mul(width, 8), owned=checked_mul(width, 8)
    )
    var left = ctx.enqueue_create_buffer[DType.uint32](width)
    var right = ctx.enqueue_create_buffer[DType.uint32](width)
    var a = List[UInt32](length=capacity, fill=UInt32.max)
    var b = List[UInt32](length=capacity, fill=UInt32.max)
    var validation = _PairOrder()
    try:
        for first in range(0, total, width):
            var size = min(width, total - first)
            var offset = first % capacity
            var workers = (
                size + JOIN_PAIRS_PER_THREAD - 1
            ) // JOIN_PAIRS_PER_THREAD
            ctx.enqueue_memset(left, UInt32.max)
            ctx.enqueue_memset(right, UInt32.max - 1)
            ctx.enqueue_function[emit_join_pairs[JOIN_PAIRS_PER_THREAD]](
                starts,
                ends,
                order,
                UInt32(probes),
                UInt32(first),
                UInt32(size),
                left,
                right,
                grid_dim=(workers + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            ctx.enqueue_copy(
                a.unsafe_ptr().unsafe_offset(offset),
                left.create_sub_buffer[DType.uint32](0, size),
            )
            ctx.enqueue_copy(
                b.unsafe_ptr().unsafe_offset(offset),
                right.create_sub_buffer[DType.uint32](0, size),
            )
            scope.synchronize()
            scope.record_download(8 * size)
            if batches and (offset + size == capacity or first + size == total):
                var count = offset + size
                var build = Span(b)[:count]
                validation.consume(
                    Span(a)[:count], build, probes, nbuild, outer
                )
                if probe_start:
                    for i in range(count):
                        a[i] += UInt32(probe_start)
                batches.value()[].consume(Span(a)[:count], build)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (a^, b^, left^, right^, hold^)
        raise error^
    _ = (left^, right^, hold^)
    if batches:
        validation.finish(probes, outer)
        return (_JoinTickets(), _JoinTickets())
    return (_JoinTickets(a^), _JoinTickets(b^))


def _emit(
    ctx: MetalContext,
    scope: Scope,
    starts: DeviceBuffer[DType.uint32],
    ends: DeviceBuffer[DType.uint32],
    sorted_build: Optional[DeviceBuffer[DType.uint32]],
    probes: Int,
    nbuild: Int,
    total: Int,
    outer: Bool,
    shared_output: Bool,
    batches: PayloadSink = None,
) raises -> Tuple[_JoinTickets, _JoinTickets, Bool]:
    if not total:
        return (_JoinTickets(), _JoinTickets(), False)
    var live, _, limit = scope.info()
    if (
        sorted_build
        and limit >= 0
        and (
            checked_mul(total, 8) > limit - live or (batches and total > 65536)
        )
    ):
        var left_rows, right_rows = _emit_windows(
            ctx,
            scope,
            starts,
            ends,
            sorted_build.value(),
            probes,
            total,
            (limit - live) // 8,
            nbuild,
            outer,
            batches,
        )
        if batches:
            return (left_rows^, right_rows^, False)
        return _validated_pairs(
            left_rows^, right_rows^, probes, nbuild, total, outer
        )
    var a = _JoinTicketBuffer(ctx, scope, total, shared_output)
    var b = _JoinTicketBuffer(ctx, scope, total, shared_output)
    try:
        a.initialize(ctx, UInt32.max)
        # UInt32.max is a valid unmatched build ticket, not an unwritten one.
        b.initialize(ctx, UInt32.max - 1, copied=False)
        if sorted_build:
            var workers = (
                total + JOIN_PAIRS_PER_THREAD - 1
            ) // JOIN_PAIRS_PER_THREAD
            ctx.enqueue_function[emit_join_pairs[JOIN_PAIRS_PER_THREAD]](
                starts,
                ends,
                sorted_build.value(),
                UInt32(probes),
                UInt32(0),
                UInt32(total),
                a.device(),
                b.device(),
                grid_dim=(workers + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[emit_unique_inner_join_pairs](
                starts,
                ends,
                UInt32(probes),
                a.device(),
                b.device(),
                grid_dim=(probes + 255) // 256,
                block_dim=256,
            )
        scope.record_launches(1)
        var bytes = a.enqueue_read(ctx) + b.enqueue_read(ctx)
        scope.synchronize()
        scope.record_download(bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (a^, b^)
        raise error^
    return _validated_pairs(
        a.take_rows(), b.take_rows(), probes, nbuild, total, outer
    )


def _validated_pairs(
    var probe: _JoinTickets,
    var build: _JoinTickets,
    probes: Int,
    nbuild: Int,
    total: Int,
    outer: Bool,
) raises -> Tuple[_JoinTickets, _JoinTickets, Bool]:
    var probe_rows = probe.span()
    var build_rows = build.span()
    var state = _PairOrder()
    if len(probe_rows) != total or len(build_rows) != total:
        raise Error("Invalid Metal join ticket count")
    state.consume(probe_rows, build_rows, probes, nbuild, outer)
    state.finish(probes, outer)
    return (probe^, build^, False)


def _enqueue_join_hash[
    packed: Bool
](
    ctx: MetalContext,
    scope: Scope,
    windows: List[JoinWindow],
    build_codes: DeviceBuffer[DType.uint64],
    build_values: DeviceBuffer[DType.uint8],
    build_bits: DeviceBuffer[DType.uint8],
    build_descriptor: UInt64,
    build_rows: Int,
    lut: DeviceBuffer[DType.uint64],
    table: DeviceBuffer[DType.uint32],
    fallback: DeviceBuffer[DType.uint32],
    mask: UInt32,
    tickets: DeviceBuffer[DType.uint32],
    counts: DeviceBuffer[DType.uint32],
) raises:
    ctx.enqueue_function[insert_unique_join_keys[packed]](
        build_codes,
        build_values,
        build_bits,
        build_descriptor,
        UInt32(build_rows),
        lut,
        table,
        mask,
        fallback,
        grid_dim=(build_rows + 255) // 256,
        block_dim=256,
    )
    scope.record_launches(1)
    for window in windows:
        if window.build:
            continue
        ref v = window.view
        ctx.enqueue_function[probe_unique_join_keys[packed]](
            v.values,
            v.bits,
            window.descriptor,
            UInt32(v.rows),
            UInt32(window.base),
            build_codes,
            build_values,
            build_descriptor,
            UInt32(build_rows),
            lut,
            table,
            fallback,
            mask,
            tickets,
            counts,
            grid_dim=(v.rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)


def _probe_unique_keys[
    count_matches: Bool = True
](
    ctx: MetalContext,
    scope: Scope,
    windows: List[JoinWindow],
    build: DeviceBuffer[DType.uint64],
    lut: DeviceBuffer[DType.uint64],
    empty: DeviceBuffer[DType.uint8],
    fault: DeviceBuffer[DType.uint32],
    tickets: DeviceBuffer[DType.uint32],
    counts: DeviceBuffer[DType.uint32],
    probes: Int,
    build_rows: Int,
    outer: Bool,
) raises -> Int:
    var build_index = -1
    for i in range(len(windows)):
        if windows[i].build:
            if build_index >= 0:
                # Native probe windows still avoid encoding when the build
                # spans multiple owners and needs a contiguous comparison key.
                build_index = -1
                break
            build_index = i
    var slots = 1
    while slots < 2 * build_rows:
        slots *= 2
    if slots > Int(UInt32.max):
        return -1
    var bytes = checked_mul(slots, 4)
    var live, _, limit = scope.info()
    if limit >= 0 and bytes > limit - live:
        return -1
    var reserved = _NativeReservation(scope, bytes)
    var table = ctx.enqueue_create_buffer[DType.uint32](slots)
    # A finite budget can release the table before the prefix allocations.
    # Without a ceiling the prefix root can return count and hash status in
    # the same synchronization, while the table stays alive for the probe.
    var fused = count_matches and not outer and limit < 0
    var total = -1
    var status = List[UInt32](length=1, fill=UInt32.max)
    try:
        ctx.enqueue_memset(table, UInt32(0))
        ctx.enqueue_memset(tickets, UInt32.max - 1)
        ctx.enqueue_memset(counts, UInt32.max)
        if build_index >= 0:
            ref window = windows[build_index]
            _enqueue_join_hash[False](
                ctx,
                scope,
                windows,
                build,
                window.view.values,
                window.view.bits,
                window.descriptor,
                build_rows,
                lut,
                table,
                fault,
                UInt32(slots - 1),
                tickets,
                counts,
            )
        else:
            _encode_join_windows(
                ctx,
                scope,
                windows,
                lut,
                build,
                build,
                fault,
                probes,
                build_rows,
                build_only=True,
            )
            _enqueue_join_hash[True](
                ctx,
                scope,
                windows,
                build,
                empty,
                empty,
                UInt64(0),
                build_rows,
                lut,
                table,
                fault,
                UInt32(slots - 1),
                tickets,
                counts,
            )
        if fused:
            total = _scan_join_output[True](
                ctx, scope, tickets, counts, fault, probes, build_rows, False
            )
        else:
            ctx.enqueue_copy(status.unsafe_ptr(), fault)
            scope.synchronize()
            scope.record_download(4)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (table^, reserved^, status^)
        raise error^
    _ = (table^, reserved^)
    if fused:
        return total
    if status[0] & JOIN_HASH_FALLBACK:
        return -1
    if outer or not count_matches:
        return 0
    return _scan_join_output(
        ctx, scope, tickets, counts, fault, probes, build_rows, False
    )


def _sort_pairs(
    ctx: MetalContext,
    scope: Scope,
    probe: DeviceBuffer[DType.uint64],
    build: DeviceBuffer[DType.uint64],
    starts: DeviceBuffer[DType.uint32],
    counts: DeviceBuffer[DType.uint32],
    fault: DeviceBuffer[DType.uint32],
    p: Int,
    b: Int,
    fields: Int,
    outer: Bool,
    shared_output: Bool,
    batches: PayloadSink = None,
) raises -> Tuple[_JoinTickets, _JoinTickets, Bool]:
    var capacity = ticket_capacity(b, b)
    var reserved = _NativeReservation(scope, checked_mul(capacity, 8))
    var first = ctx.enqueue_create_buffer[DType.uint32](capacity)
    var second = ctx.enqueue_create_buffer[DType.uint32](capacity)
    try:
        ctx.enqueue_memset(counts, UInt32.max)
        var order = sort_tickets(
            ctx, scope, build, b, 2 * fields, b, first, second
        )
        ctx.enqueue_function[locate_join_ranges](
            probe,
            build,
            order,
            UInt32(p),
            UInt32(b),
            UInt32(fields),
            starts,
            counts,
            grid_dim=(p + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        var total = _scan_join_output(
            ctx, scope, starts, counts, fault, p, b, outer
        )
        # Each outer probe contributes at least one result. If the exact
        # total equals the probe length, its tickets are the input order.
        if outer and total == p:
            return (
                _JoinTickets(),
                _emit_single_outer_build(
                    ctx, scope, starts, order, p, b, shared_output
                ),
                True,
            )
        return _emit(
            ctx,
            scope,
            starts,
            counts,
            Optional(order.copy()),
            p,
            b,
            total,
            outer,
            shared_output,
            batches,
        )
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (first^, second^, reserved^)
        raise error^


def _window_sizes(
    probe_rows: Int, build_rows: Int, fields: Int, budget: Int
) raises -> Tuple[Int, Int]:
    # Zero widths keep the original whole-input path. The build needs both
    # UInt64 comparison planes per field and two UInt32 sort buffers.
    # Allow twelve bytes per field for native values, bitmaps and staging.
    if budget < 0:
        return (0, 0)
    var codes = checked_mul(16, fields)
    var native = checked_mul(12, fields)
    var fixed = checked_add(13, checked_mul(build_rows, codes + 8))
    var build_peak = checked_add(fixed, checked_mul(build_rows, native))
    var probe_bytes = codes + native + 16
    # Keep the complete route when both native inputs and scratch fit.
    if (
        checked_add(
            build_peak, checked_add(16, checked_mul(probe_rows, probe_bytes))
        )
        <= budget
    ):
        return (0, 0)
    # After encoding the build, its native storage is no longer needed.
    # Start a separate probe even when it all fits in one such window.
    if build_peak <= budget and budget >= fixed + 16 + probe_bytes:
        return (min(probe_rows, (budget - fixed - 16) // probe_bytes), 0)
    # Staging the build or fitting one probe alongside it would overflow.
    # Bound both sides including readback staging and scan scratch.
    return (0, max(0, min(65536, (budget - 13) // (2 * (28 * fields + 24)))))


def _encode_side(
    ctx: MetalContext,
    scope: Scope,
    frame: DataFrame,
    names: List[String],
    base: Int,
    rows: Int,
    build: Bool,
    codes: DeviceBuffer[DType.uint64],
    empty: DeviceBuffer[DType.uint8],
    lut: DeviceBuffer[DType.uint64],
    fault: DeviceBuffer[DType.uint32],
    mut labels: List[Optional[_JoinLabels]],
    mut timings: HandoffTimings,
) raises:
    var started = Int(perf_counter_ns())
    var inputs = JoinInputs()
    try:
        # The first side fixes the domain for every subsequent lookup.
        # It is the build for a reusable order, or the probe slice when
        # spilling. Unknown labels on the opposite side can never match.
        var establish = not labels
        for k in range(len(names)):
            var piece = frame.column(names[k]).slice(base, rows)
            if establish:
                if piece.dtype() == DataType.STRING:
                    labels.append(Optional(_JoinLabels()))
                else:
                    labels.append(None)
            if labels[k]:
                piece = (
                    labels[k].value().encode(piece, probe_only=not establish)
                )
            inputs._bind(piece, k, build, 0, scope, False, empty)
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        # All views describe one side. No dummy full-sized second plane.
        _encode_join_windows(
            ctx, scope, inputs.windows, lut, codes, codes, fault, rows, rows
        )
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = inputs^
        raise error^
    _ = inputs^
    timings.kernel_ns += Int(perf_counter_ns()) - started


def _probe_windows(
    scope: Scope,
    probe: DataFrame,
    build: DataFrame,
    probe_keys: List[String],
    build_keys: List[String],
    width: Int,
    outer: Bool,
    batches: PayloadSink,
    mut timings: HandoffTimings,
) raises:
    var ctx = scope.context()
    var fields = len(probe_keys)
    var planes = 2 * fields
    var b = build.height()
    var fixed = checked_add(13, checked_mul(b, 16 * fields + 8))
    var reservation = _NativeReservation(scope, fixed, owned=fixed)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var lut = ctx.enqueue_create_buffer[DType.uint64](1)
    var fault = ctx.enqueue_create_buffer[DType.uint32](1)
    var labels = List[Optional[_JoinLabels]]()
    var build_codes = ctx.enqueue_create_buffer[DType.uint64](planes * b)
    var first = ctx.enqueue_create_buffer[DType.uint32](b)
    var second = ctx.enqueue_create_buffer[DType.uint32](b)
    try:
        ctx.enqueue_memset(fault, UInt32(0))
        _encode_side(
            ctx,
            scope,
            build,
            build_keys,
            0,
            b,
            True,
            build_codes,
            empty,
            lut,
            fault,
            labels,
            timings,
        )
        var start = Int(perf_counter_ns())
        var order = sort_tickets(
            ctx, scope, build_codes, b, planes, b, first, second
        )
        scope.synchronize()
        timings.kernel_ns += Int(perf_counter_ns()) - start
        for base in range(0, probe.height(), width):
            var rows = min(width, probe.height() - base)
            var bytes = checked_mul(rows, 16 * fields + 8)
            var scratch = _NativeReservation(scope, bytes, owned=bytes)
            var codes = ctx.enqueue_create_buffer[DType.uint64](planes * rows)
            var starts = ctx.enqueue_create_buffer[DType.uint32](rows)
            var counts = ctx.enqueue_create_buffer[DType.uint32](rows)
            try:
                _encode_side(
                    ctx,
                    scope,
                    probe,
                    probe_keys,
                    base,
                    rows,
                    False,
                    codes,
                    empty,
                    lut,
                    fault,
                    labels,
                    timings,
                )
                start = Int(perf_counter_ns())
                ctx.enqueue_memset(counts, UInt32.max)
                ctx.enqueue_function[locate_join_ranges](
                    codes,
                    build_codes,
                    order,
                    UInt32(rows),
                    UInt32(b),
                    UInt32(fields),
                    starts,
                    counts,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches()
                var total = _scan_join_output(
                    ctx, scope, starts, counts, fault, rows, b, outer
                )
                if total:
                    var live, _, limit = scope.info()
                    _ = _emit_windows(
                        ctx,
                        scope,
                        starts,
                        counts,
                        order,
                        rows,
                        total,
                        (limit - live) // 8,
                        b,
                        outer,
                        batches,
                        base,
                    )
                timings.kernel_ns += Int(perf_counter_ns()) - start
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (codes^, starts^, counts^, scratch^)
                raise error^
            _ = (codes^, starts^, counts^, scratch^)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (first^, second^, build_codes^, empty^, lut^, fault^, reservation^)
        raise error^
    _ = (first^, second^, build_codes^, empty^, lut^, fault^, reservation^)


struct _ReplayPage(Movable):
    var probes: List[UInt32]
    var builds: List[UInt32]
    var validation: _PairOrder
    var base: Int
    var rows: Int
    var build_rows: Int
    var outer: Bool
    var emitted: Int

    def __init__(out self, base: Int, rows: Int, build_rows: Int, outer: Bool):
        self.probes = List[UInt32](capacity=TICKET_PAGE)
        self.builds = List[UInt32](capacity=TICKET_PAGE)
        self.validation = _PairOrder()
        self.base = base
        self.rows = rows
        self.build_rows = build_rows
        self.outer = outer
        self.emitted = 0

    def flush(mut self, batches: PayloadSink) raises:
        if not self.probes:
            return
        self.validation.consume(
            Span(self.probes),
            Span(self.builds),
            self.rows,
            self.build_rows,
            self.outer,
        )
        for i in range(len(self.probes)):
            self.probes[i] += UInt32(self.base)
        batches.value()[].consume(Span(self.probes), Span(self.builds))
        self.probes.clear()
        self.builds.clear()

    def append(
        mut self, batches: PayloadSink, probe: Int, build: UInt32
    ) raises:
        self.probes.append(UInt32(probe))
        self.builds.append(build)
        if build != UInt32.max:
            self.emitted += 1
        if len(self.probes) == TICKET_PAGE:
            self.flush(batches)

    def replay(mut self, runs: JoinRanges, batches: PayloadSink) raises:
        runs.file.finish()
        var record = List[UInt32](length=5, fill=0)
        var tickets = List[UInt32](length=TICKET_PAGE, fill=0)
        for i in range(self.rows):
            var link = runs.heads[i]
            if not link and self.outer:
                self.append(batches, i, UInt32.max)
            while link:
                var following, start, count = runs.span_at(link, record)
                for at in range(0, count, TICKET_PAGE):
                    var size = min(count - at, TICKET_PAGE)
                    runs.file.read(start + at, tickets, size)
                    for j in range(size):
                        self.append(batches, i, tickets[j])
                link = following
        self.flush(batches)
        self.validation.finish(self.rows, self.outer)
        if self.emitted != runs.matches:
            raise Error("Incomplete spilled Metal join output")


def _build_slice(
    ctx: MetalContext,
    scope: Scope,
    build: DataFrame,
    keys: List[String],
    base: Int,
    rows: Int,
    probes: Int,
    probe: DeviceBuffer[DType.uint64],
    starts: DeviceBuffer[DType.uint32],
    counts: DeviceBuffer[DType.uint32],
    empty: DeviceBuffer[DType.uint8],
    lut: DeviceBuffer[DType.uint64],
    fault: DeviceBuffer[DType.uint32],
    mut runs: JoinRanges,
    mut labels: List[Optional[_JoinLabels]],
    mut timings: HandoffTimings,
) raises:
    var fields = len(keys)
    var bytes = rows * (16 * fields + 8)
    var staging = 4 * rows + 8 * probes
    var hold = _NativeReservation(
        scope, bytes + staging, owned=bytes, staging=staging
    )
    var codes = ctx.enqueue_create_buffer[DType.uint64](rows * 2 * fields)
    var first = ctx.enqueue_create_buffer[DType.uint32](rows)
    var second = ctx.enqueue_create_buffer[DType.uint32](rows)
    var ordered = List[UInt32](length=rows, fill=0)
    var positions = List[UInt32](length=probes, fill=0)
    var ends = List[UInt32](length=probes, fill=0)
    try:
        _encode_side(
            ctx,
            scope,
            build,
            keys,
            base,
            rows,
            True,
            codes,
            empty,
            lut,
            fault,
            labels,
            timings,
        )
        var t = Int(perf_counter_ns())
        var order = sort_tickets(
            ctx, scope, codes, rows, 2 * fields, rows, first, second
        )
        ctx.enqueue_memset(counts, UInt32.max)
        ctx.enqueue_function[locate_join_ranges](
            probe,
            codes,
            order,
            UInt32(probes),
            UInt32(rows),
            UInt32(fields),
            starts,
            counts,
            grid_dim=(probes + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        # Missing rows are resolved once, after searching all build slices.
        var total = _scan_join_output(
            ctx, scope, starts, counts, fault, probes, rows, False
        )
        if total:
            if runs.matches + total >= Int(UInt32.max):
                raise data_fault(
                    "equijoin output exceeds UInt32 ticket capacity"
                )
            scope.enqueue_download(ctx, order, ordered.unsafe_ptr())
            scope.enqueue_download(ctx, starts, positions.unsafe_ptr())
            scope.enqueue_download(ctx, counts, ends.unsafe_ptr())
            scope.synchronize()
        timings.kernel_ns += Int(perf_counter_ns()) - t
        if total:
            t = Int(perf_counter_ns())
            runs.add(base, ordered, positions, ends, total)
            timings.finish_ns += Int(perf_counter_ns()) - t
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (codes^, first^, second^, ordered^, positions^, ends^, hold^)
        raise error^
    _ = (codes^, first^, second^, ordered^, positions^, ends^, hold^)


def _spill_join(
    scope: Scope,
    probe: DataFrame,
    build: DataFrame,
    probe_keys: List[String],
    build_keys: List[String],
    width: Int,
    outer: Bool,
    batches: PayloadSink,
    mut timings: HandoffTimings,
) raises:
    var ctx = scope.context()
    var fields = len(probe_keys)
    var fixed = _NativeReservation(scope, 13, owned=13)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var lut = ctx.enqueue_create_buffer[DType.uint64](1)
    var fault = ctx.enqueue_create_buffer[DType.uint32](1)
    for base in range(0, probe.height(), width):
        var rows = min(width, probe.height() - base)
        var labels = List[Optional[_JoinLabels]]()
        var runs = JoinRanges(rows)
        var bytes = rows * (16 * fields + 8)
        var hold = _NativeReservation(scope, bytes, owned=bytes)
        var codes = ctx.enqueue_create_buffer[DType.uint64](rows * 2 * fields)
        var starts = ctx.enqueue_create_buffer[DType.uint32](rows)
        var counts = ctx.enqueue_create_buffer[DType.uint32](rows)
        try:
            ctx.enqueue_memset(fault, UInt32(0))
            _encode_side(
                ctx,
                scope,
                probe,
                probe_keys,
                base,
                rows,
                False,
                codes,
                empty,
                lut,
                fault,
                labels,
                timings,
            )
            var stop = build.height()
            while stop:
                var begin = max(0, stop - width)
                _build_slice(
                    ctx,
                    scope,
                    build,
                    build_keys,
                    begin,
                    stop - begin,
                    rows,
                    codes,
                    starts,
                    counts,
                    empty,
                    lut,
                    fault,
                    runs,
                    labels,
                    timings,
                )
                stop = begin
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (codes^, starts^, counts^, hold^, fault^, empty^, lut^, fixed^)
            raise error^
        _ = (codes^, starts^, counts^, hold^)
        var page = _ReplayPage(base, rows, build.height(), outer)
        var t = Int(perf_counter_ns())
        page.replay(runs, batches)
        # _join_rows moves the payload gather portion to finish time.
        timings.kernel_ns += Int(perf_counter_ns()) - t
        timings.join_spill_bytes += 4 * runs.file.length
    _ = (fault^, empty^, lut^, fixed^)


def _pairs(
    probe: DataFrame,
    build: DataFrame,
    probe_keys: List[String],
    build_keys: List[String],
    scope: Scope,
    zero_copy: Bool,
    outer: Bool,
    shared_output: Bool,
    mut timings: HandoffTimings,
    batches: PayloadSink = None,
) raises -> Tuple[_JoinTickets, _JoinTickets, Bool]:
    comptime if not METAL_TARGET:
        raise Error("Metal equijoins require an Apple compilation target")
    else:
        var p = probe.height()
        var b = build.height()
        if batches:
            var width, spill_width = _window_sizes(
                p, b, len(probe_keys), scope.info()[2]
            )
            if spill_width:
                _spill_join(
                    scope,
                    probe,
                    build,
                    probe_keys,
                    build_keys,
                    spill_width,
                    outer,
                    batches,
                    timings,
                )
                return (_JoinTickets(), _JoinTickets(), False)
            if width:
                _probe_windows(
                    scope,
                    probe,
                    build,
                    probe_keys,
                    build_keys,
                    width,
                    outer,
                    batches,
                    timings,
                )
                return (_JoinTickets(), _JoinTickets(), False)
        var fields = len(probe_keys)
        var planes = checked_mul(2, fields)
        var use_hash = (
            fields == 1 and build.column(build_keys[0]).dtype().is_integer()
        )
        var key_count = checked_mul(planes, checked_add(p, b))
        var bytes = checked_add(checked_mul(key_count, 8), checked_mul(p, 4))
        var fixed = _NativeReservation(scope, checked_add(bytes, 5))
        var ctx = scope.context()
        var t = Int(perf_counter_ns())
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var inputs = JoinInputs()
        for k in range(fields):
            inputs.bind_pair(
                probe.column(probe_keys[k]),
                build.column(build_keys[k]),
                k,
                scope,
                # A finite budget is sized for compact key values.
                # Mapping two small buffers can cost two whole pages.
                zero_copy and scope.info()[2] < 0,
                empty,
            )
        var lut_words = max(1, len(inputs.lut))
        var lut_res = _NativeReservation(scope, checked_mul(lut_words, 8))
        var lut = ctx.enqueue_create_buffer[DType.uint64](lut_words)
        var probe_codes = ctx.enqueue_create_buffer[DType.uint64](planes * p)
        var build_codes = ctx.enqueue_create_buffer[DType.uint64](planes * b)
        var starts = _JoinTicketBuffer(
            ctx, scope, p, shared_output and use_hash and outer
        )
        var counts = ctx.enqueue_create_buffer[DType.uint32](p)
        var fault = ctx.enqueue_create_buffer[DType.uint32](1)
        timings.upload_ns += Int(perf_counter_ns()) - t
        t = Int(perf_counter_ns())
        var result: Tuple[_JoinTickets, _JoinTickets, Bool]
        try:
            ctx.enqueue_memset(fault, UInt32(0))
            if inputs.lut:
                ctx.enqueue_copy(lut, inputs.lut.unsafe_ptr())
                scope.record_upload(8 * len(inputs.lut))
            var hashed = -1
            if use_hash:
                hashed = _probe_unique_keys(
                    ctx,
                    scope,
                    inputs.windows,
                    build_codes,
                    lut,
                    empty,
                    fault,
                    starts.device(),
                    counts,
                    p,
                    b,
                    outer,
                )
            if hashed >= 0:
                if outer:
                    var completed = _read_outer_build(ctx, scope, starts, b)
                    result = (
                        _JoinTickets(),
                        completed^,
                        True,
                    )
                else:
                    result = _emit(
                        ctx,
                        scope,
                        starts.device(),
                        counts,
                        None,
                        p,
                        b,
                        hashed,
                        False,
                        shared_output,
                    )
            else:
                if use_hash:
                    ctx.enqueue_memset(fault, UInt32(0))
                _encode_join_windows(
                    ctx,
                    scope,
                    inputs.windows,
                    lut,
                    probe_codes,
                    build_codes,
                    fault,
                    p,
                    b,
                )
                result = _sort_pairs(
                    ctx,
                    scope,
                    probe_codes,
                    build_codes,
                    starts.device(),
                    counts,
                    fault,
                    p,
                    b,
                    fields,
                    outer,
                    shared_output,
                    batches,
                )
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                inputs^,
                empty^,
                lut^,
                lut_res^,
                probe_codes^,
                build_codes^,
                starts^,
                counts^,
                fault^,
                fixed^,
            )
            raise error^
        _ = (
            inputs^,
            empty^,
            lut^,
            lut_res^,
            probe_codes^,
            build_codes^,
            starts^,
            counts^,
            fault^,
            fixed^,
        )
        timings.kernel_ns += Int(perf_counter_ns()) - t
        return result^


def _gather(
    source: DataFrame,
    names: List[String],
    rows: Span[UInt32, _],
    *,
    probe_order: Bool = False,
) raises -> List[Series]:
    if not names:
        return List[Series]()
    var frame = source.select(names)
    if probe_order and len(rows) > 0:
        for column in frame._columns:
            if column.is_chunked():
                # The pair emission validates probe order and bounds. Repeated
                # probe rows are legal when several build rows match.
                var indices = List[Int](capacity=len(rows))
                for row in rows:
                    indices.append(Int(row))
                return take_sorted_chunked(
                    frame._columns,
                    indices^,
                    configured_workers(),
                    allow_repeats=True,
                )
    if UInt32.max not in rows:
        return gather_row_tickets(frame, rows, ordered=False)._columns.copy()
    var workers = worker_count(len(rows))
    if workers > 1 and 0 < frame.height() <= len(rows):
        var matches = 0
        for row in rows:
            matches += Int(row != UInt32.max)
        # A dense result can amortize rechunking the input and write nulls
        # directly into the result, without gathering a matched intermediate.
        if matches >= frame.height():
            var direct = List[Int](capacity=len(rows))
            for row in rows:
                if row == UInt32.max:
                    direct.append(-1)
                else:
                    if Int(row) >= frame.height():
                        raise Error(
                            "Metal output row ticket is outside its bounds"
                        )
                    direct.append(Int(row))
            return take_parallel(frame._columns, direct^, workers, or_null=True)
    # Gather sparse matches from each native payload owner first. Only this
    # result-sized intermediate needs nullable indexing for unmatched rows.
    var valid = List[UInt32]()
    var indices = List[Int](capacity=len(rows))
    for row in rows:
        if row == UInt32.max:
            indices.append(-1)
        else:
            indices.append(len(valid))
            valid.append(row)
    var matched = gather_row_tickets(frame, valid, ordered=False)
    var result = List[Series](capacity=matched.width())
    for column in matched._columns:
        result.append(column.take_or_null(indices))
    return result^


def _join_rows(
    region: LazyFrame,
    plan: EquiJoinPlan,
    left: DataFrame,
    right: DataFrame,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    *,
    shared_output: Bool = False,
    batches: PayloadSink = None,
) raises -> Tuple[_JoinTickets, _JoinTickets, Bool]:
    var t = Int(perf_counter_ns())
    if plan.validation:
        # Retain the CPU's existing uniqueness rules and diagnostics. If
        # both sides fail, adjudication determines the public error order.
        try:
            check_side_unique(
                key_columns(right, plan.right_keys),
                plan.right_keys,
                plan.validation,
                True,
            )
            check_side_unique(
                key_columns(left, plan.left_keys),
                plan.left_keys,
                plan.validation,
                False,
            )
        except error:
            if String(error).startswith("join keys did not fulfill "):
                raise data_fault(String(error))
            raise error^
    timings.upload_ns = Int(perf_counter_ns()) - t
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var outer = plan.how != JOIN_INNER
    var flipped = plan.how == JOIN_RIGHT
    var a = _JoinTickets()
    var b = _JoinTickets()
    var identity = False
    if left.height() and right.height():
        t = Int(perf_counter_ns())
        _ = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - t
        var pairs: Tuple[_JoinTickets, _JoinTickets, Bool]
        if flipped:
            pairs = _pairs(
                right,
                left,
                plan.right_keys,
                plan.left_keys,
                scope,
                zero_copy,
                True,
                shared_output,
                timings,
                batches,
            )
        else:
            pairs = _pairs(
                left,
                right,
                plan.left_keys,
                plan.right_keys,
                scope,
                zero_copy,
                outer,
                shared_output,
                timings,
                batches,
            )
        identity = pairs[2]
        swap(a, pairs[0])
        swap(b, pairs[1])
        if flipped:
            swap(a, b)
    elif outer:
        identity = True
        if flipped:
            a = _JoinTickets(
                List[UInt32](length=right.height(), fill=UInt32.max)
            )
        else:
            b = _JoinTickets(
                List[UInt32](length=left.height(), fill=UInt32.max)
            )
    if batches and batches.value()[].rows:
        var elapsed = batches.value()[].finish_ns
        timings.kernel_ns -= elapsed
        timings.finish_ns += elapsed
    elif plan.how == JOIN_FULL:
        t = Int(perf_counter_ns())
        # The left-outer pass preserves every left row. Append only right
        # rows absent from its emitted build tickets, keeping right input
        # order among the unmatched rows.
        var matched = List[Bool](length=right.height(), fill=False)
        for ticket in b.span():
            if ticket != UInt32.max:
                if Int(ticket) >= right.height():
                    raise Error("Invalid full equijoin build ticket")
                matched[Int(ticket)] = True
        var unmatched = 0
        for row in range(right.height()):
            unmatched += Int(not matched[row])
        var left_count = len(b.span()) if identity else len(a.span())
        if left_count + unmatched >= Int(UInt32.max):
            raise Error("equijoin output exceeds UInt32 ticket capacity")
        var left_tickets = List[UInt32](capacity=left_count + unmatched)
        var right_tickets = List[UInt32](capacity=len(b.span()) + unmatched)
        if identity:
            for row in range(len(b.span())):
                left_tickets.append(UInt32(row))
        else:
            for ticket in a.span():
                left_tickets.append(ticket)
        for ticket in b.span():
            right_tickets.append(ticket)
        for row in range(right.height()):
            if not matched[row]:
                left_tickets.append(UInt32.max)
                right_tickets.append(UInt32(row))
        a = _JoinTickets(left_tickets^)
        b = _JoinTickets(right_tickets^)
        identity = False
        timings.finish_ns += Int(perf_counter_ns()) - t
    if scope.initialized():
        scope.mark_success()
    return (a^, b^, identity)


def execute_equijoin(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal equijoins require an Apple compilation target")
    else:
        var bound = plan_equijoin(region)
        if not bound:
            raise Error("Unsupported Metal materialized equijoin")
        var plan = bound.take()
        var left = row_scan_frame(region, plan.left_scan)
        var right = row_scan_frame(region, plan.right_scan)
        var timings = HandoffTimings()
        var batches = PayloadSink()
        if region._plan.device_memory_limit() >= 0:
            batches = ArcPointer(_PayloadWindows(left, right, plan))
        var pairs = _join_rows(
            region,
            plan,
            left,
            right,
            zero_copy,
            timings,
            shared_output=zero_copy,
            batches=batches,
        )
        var a = pairs[0].span()
        var b = pairs[1].span()
        var t = Int(perf_counter_ns())
        var result: DataFrame
        if batches and batches.value()[].rows:
            result = batches.value()[].finish()
        else:
            result = _payload(left, right, plan, a, b, pairs[2])
        timings.finish_ns += Int(perf_counter_ns()) - t
        return (result^, timings^)


@fieldwise_init
struct EquijoinGroup(Movable):
    var join: LazyFrame
    var join_plan: EquiJoinPlan
    var group: SelectionGroupPlan
    var schema: DataFrame
    var columns: List[Series]


def plan_equijoin_group(region: LazyFrame) raises -> Optional[EquijoinGroup]:
    ref nodes = region._plan._nodes
    if len(nodes) != 4 or nodes[3].kind != AGG or nodes[3].left != 2:
        return None
    var join = region.copy()
    _ = join._plan._nodes.pop()
    var matched = plan_equijoin(join)
    if not matched or matched.value().how != JOIN_INNER:
        return None
    var plan = matched.take()
    var left = row_scan_frame(join, plan.left_scan)
    var right = row_scan_frame(join, plan.right_scan)
    var columns = List[Series]()
    for name in plan.left_output:
        columns.append(left.column(name))
    for i in range(len(plan.right_output)):
        columns.append(
            right.column(plan.right_output[i]).rename(plan.right_names[i])
        )
    var empty = List[Series](capacity=len(columns))
    for column in columns:
        empty.append(column.slice(0, 0))
    var schema = DataFrame(empty^)
    var group = plan_selection_group(
        region._plan.with_input(schema).push(nodes[3].copy())
    )
    if not group:
        return None
    var selected = group.take()
    for key in selected.keys:
        if not grouped_selection_column_supported(columns[key]):
            return None
    for field in selected.fields:
        if not grouped_selection_column_supported(columns[field.column]):
            return None
    return EquijoinGroup(join^, plan^, selected^, schema^, columns^)


def execute_equijoin_group(
    region: LazyFrame,
    var planned: EquijoinGroup,
    zero_copy: Bool,
) raises -> Tuple[DataFrame, HandoffTimings]:
    var left = row_scan_frame(planned.join, planned.join_plan.left_scan)
    var right = row_scan_frame(planned.join, planned.join_plan.right_scan)
    var timings = HandoffTimings()
    var budget = region._plan.device_memory_limit()
    var sink = PayloadSink()
    var pages = GroupPages()
    if budget >= 0:
        pages = ArcPointer(
            GroupTickets(
                planned.columns,
                len(planned.join_plan.left_output),
                len(planned.group.keys) + len(planned.group.fields),
                budget,
            )
        )
        sink = ArcPointer(_PayloadWindows(left, right, planned.join_plan))
        sink.value()[].grouped = pages.copy()
    var pairs = _join_rows(
        region, planned.join_plan, left, right, zero_copy, timings, batches=sink
    )
    if pages:
        var begin = Int(perf_counter_ns())
        # Small outputs and the unique-key hash path return one ticket pair.
        # Windowed paths already wrote the pairs into the sink.
        if pairs[0].length:
            pages.value()[].append(pairs[0].span(), pairs[1].span())
        timings.join_spill_bytes += pages.value()[].finish()
        timings.finish_ns += Int(perf_counter_ns()) - begin
        _ = pairs^
        var grouped, extra = execute_paged_group(
            planned.group,
            planned.schema,
            pages.value(),
            region._plan._device_observation,
            budget,
        )
        timings.join_spill_bytes += extra
        return (grouped^, timings^)
    var rows = pairs[0].length
    if rows >= Int(Int32.max):
        raise data_fault("Metal retained grouping has too many input rows")
    # Match tickets already refer to the original input rows in join order.
    # The grouped reducer reads those owners directly.
    var batch = SelectionBatch()
    batch.count = rows
    batch.starts = List[Int](length=len(planned.columns), fill=0)
    for c in range(len(planned.columns)):
        batch.lists.append(Int(c >= len(planned.join_plan.left_output)))
    swap(batch.columns, planned.columns)
    var a = _JoinTickets()
    var b = _JoinTickets()
    swap(a, pairs[0])
    swap(b, pairs[1])
    batch.rows.append(a.take_copied())
    batch.rows.append(b.take_copied())
    var batches = SelectionBatches(planned.schema)
    if rows:
        batches.append(batch^)
    batches.ready = True
    var result = execute_selection_group(
        planned.group,
        batches,
        region._plan._device_observation,
        region._plan.device_memory_limit(),
        zero_copy=zero_copy,
    )
    return (result^, timings^)
