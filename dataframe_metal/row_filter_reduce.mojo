"""Select stable logical rows on Metal and gather only the projected payload."""
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu.globals import WARP_SIZE
from .accelerator.gpu.row_selection import TICKET_BLOCK
from dataframe import DataFrame, LazyFrame, Series
from dataframe.execution_settings import is_device_memory_budget_error
from .accelerator.gpu.erased_input import numeric_views
from .accelerator.gpu.numeric_view import NumericView, intersect_numeric_views
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.row_filter import filter_row_flags
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .row_filter_plan import RowFilterPlan, plan_row_filter
from .row_selection import compact_row_flags, gather_row_tickets
from .row_selection_layout import row_scan_frame
from .value_program_metadata import predicate_words, write_predicate


def _predicate_window_fits(
    rows: Int,
    tag: Int,
    nullable: Bool,
    bit_offset: Int,
    value_bit_offset: Int,
    value_bytes: Int,
    validity_bytes: Int,
) -> Bool:
    """Check the two pointer extents and the UInt32 bit address in _valid."""
    if rows <= 0 or rows >= Int(Int32.max) or tag < 0 or tag > 3:
        return False
    if bit_offset < 0 or bit_offset > Int(UInt32.max) - (rows - 1):
        return False
    if (not nullable and bit_offset != 0) or (
        nullable and validity_bytes < (bit_offset + rows + 7) // 8
    ):
        return False
    if tag == 3:
        return (
            0 <= value_bit_offset <= 7
            and value_bytes >= (value_bit_offset + rows + 7) // 8
        )
    return value_bit_offset == 0 and value_bytes >= rows * (
        8 if tag == 1 else 4
    )


@fieldwise_init
struct FilterMask(Movable):
    """Keep asynchronous metadata uploads and mask storage live through the sink."""

    var reservation: _NativeReservation
    var words: List[UInt64]
    var descriptor: Optional[DeviceBuffer[DType.uint64]]
    var flags: DeviceBuffer[DType.uint32]


def enqueue_filter_mask[
    packed: Bool = False
](
    ctx: DeviceContext,
    scope: Scope,
    plan: RowFilterPlan,
    segments: List[List[NumericView]],
    empty: DeviceBuffer[DType.uint8],
    rows: Int,
    *,
    reuse: Optional[DeviceBuffer[DType.uint32]] = None,
) raises -> FilterMask:
    var width = 2 + predicate_words(plan.predicate)
    var size = checked_mul(len(segments), width)
    var flag_words = (rows + 31) // 32 if packed else rows
    if reuse and (len(reuse.value()) != flag_words or len(segments) != 1):
        raise Error("Invalid resident filter slot")
    var reservation = _NativeReservation(
        scope,
        checked_add(
            checked_mul(8, size), 0 if reuse else checked_mul(4, flag_words)
        ),
    )
    var words = List[UInt64](capacity=size)
    var base = 0
    for segment in segments:
        var length = segment[0].rows if segment else rows
        # Both operands of each column comparison are in this bound window.
        for view in segment:
            if view.rows != length or not _predicate_window_fits(
                length,
                view.tag,
                view.nullable,
                view.bit_offset,
                view.value_bit_offset,
                len(view.values),
                len(view.bits),
            ):
                raise Error(
                    "Metal unsupported [handoff]: predicate window exceeds its native descriptor"
                )
        var meta = List[UInt64](length=width, fill=0)
        meta[0] = UInt64(length)
        meta[1] = UInt64(base)
        write_predicate(meta, 2, plan.predicate, segment)
        words.extend(meta^)
        base += length
    if base != rows:
        raise Error("Metal filter input windows do not cover their frame")
    var descriptor = ctx.enqueue_create_buffer[DType.uint64](size)
    var flags = reuse.value().copy() if reuse else ctx.enqueue_create_buffer[
        DType.uint32
    ](flag_words)
    try:
        ctx.enqueue_copy(descriptor, words.unsafe_ptr())
        scope.record_upload(8 * len(words))
        for i in range(len(segments)):
            var inputs = segments[i].copy()
            var length = Int(words[i * width])
            if length == 0:
                continue
            comptime if packed:
                length += Int(words[i * width + 1]) % 32
            var dummy = NumericView(empty.copy(), empty.copy(), 0, 0, 0, False)
            while len(inputs) < 9:
                inputs.append(dummy.copy())
            ctx.enqueue_function[filter_row_flags[packed]](
                inputs[0].values,
                inputs[1].values,
                inputs[2].values,
                inputs[3].values,
                inputs[4].values,
                inputs[5].values,
                inputs[6].values,
                inputs[7].values,
                inputs[0].bits,
                inputs[1].bits,
                inputs[2].bits,
                inputs[3].bits,
                inputs[4].bits,
                inputs[5].bits,
                inputs[6].bits,
                inputs[7].bits,
                inputs[8].values,
                inputs[8].bits,
                descriptor.create_sub_buffer[DType.uint64](i * width, width),
                flags,
                grid_dim=(length + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (words^, descriptor^, flags^, reservation^)
        raise error^
    return FilterMask(reservation^, words^, descriptor^, flags^)


def _filter_tickets[
    packed: Bool
](
    ctx: DeviceContext,
    scope: Scope,
    plan: RowFilterPlan,
    segments: List[List[NumericView]],
    empty: DeviceBuffer[DType.uint8],
    rows: Int,
) raises -> List[UInt32]:
    var mask = enqueue_filter_mask[packed](
        ctx, scope, plan, segments, empty, rows
    )
    try:
        var tickets = compact_row_flags[packed](ctx, scope, mask.flags, rows)
        _ = mask^
        return tickets^
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = mask^
        raise error^


def _filter_window(
    ctx: DeviceContext,
    scope: Scope,
    plan: RowFilterPlan,
    frame: DataFrame,
    zero_copy: Bool,
    packed: Optional[Bool],
    empty: DeviceBuffer[DType.uint8],
    mut timings: HandoffTimings,
) raises -> Optional[List[UInt32]]:
    var started = Int(perf_counter_ns())
    var owners = List[NativeColumnAny]()
    var views = List[List[NumericView]]()
    var tickets: List[UInt32]
    try:
        for name in plan.inputs:
            views.append(
                numeric_views(
                    frame,
                    name,
                    scope,
                    zero_copy,
                    empty,
                    owners,
                    coalesce=True,
                )
            )
        var segments = intersect_numeric_views(views, frame.height())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var rows = frame.height()
        var memory = scope.info()
        # Packing reduces memory at a latency cost. Prefer word flags
        # whenever they fit even if all rows require output tickets.
        var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
        var descriptor = (
            len(segments) * (2 + predicate_words(plan.predicate)) * 8
        )
        var tight = (
            memory[2] >= 0
            and memory[2] - memory[0] < descriptor + 4 * blocks + 8 * rows
        )
        if WARP_SIZE == 32 and packed.or_else(tight):
            tickets = _filter_tickets[True](
                ctx, scope, plan, segments, empty, rows
            )
        else:
            tickets = _filter_tickets[False](
                ctx, scope, plan, segments, empty, rows
            )
        timings.kernel_ns += Int(perf_counter_ns()) - started
    except error:
        scope.synchronize()
        _ = (owners^, views^)
        if (
            not Bool(packed)
            and is_device_memory_budget_error(error)
            and (zero_copy or frame.height() > 1)
        ):
            return None
        raise error^
    _ = (owners^, views^)
    return tickets^


def execute_row_filter(
    region: LazyFrame, zero_copy: Bool = True, *, packed: Optional[Bool] = None
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal row selection requires an Apple compilation target")
    else:
        var offered = plan_row_filter(region, allow_page=True)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: row filter was not accepted"
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var timings = HandoffTimings()
        var started = Int(perf_counter_ns())
        var columns = List[Series](capacity=len(plan.outputs))
        for i in range(len(plan.outputs)):
            columns.append(
                frame.column(plan.sources[i]).rename(plan.outputs[i])
            )
        var projected = DataFrame(columns^, height=frame.height())
        timings.finish_ns = Int(perf_counter_ns()) - started
        if not frame.height():
            return (projected^, timings^)
        started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var dummy = _NativeReservation(scope, 1)
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var tickets = List[UInt32]()
        var processed = 0
        var matched = 0
        var backward = plan.page and plan.page.value().backward
        var size = frame.height()
        if plan.page:
            # Limit temporary flags, tickets and readback for a small preview.
            # Unbounded filters retain the original one-shot fast path.
            size = min(size, 65536)
            if plan.page.value().stop <= 1024:
                size = min(size, 4096)
        var mapped = zero_copy
        var predicate_frame = plan.predicate_frame(frame)
        timings.upload_ns = Int(perf_counter_ns()) - started
        while processed < frame.height():
            size = min(size, frame.height() - processed)
            var base = (
                frame.height() - processed - size if backward else processed
            )
            # Keep the normal one-shot path, including the packed-mask choice.
            # Retry only a checked budget refusal. Forced mask modes are used
            # to measure a single allocation and must not change shape.
            var window = (
                predicate_frame.copy() if size
                == frame.height() else predicate_frame.slice(base, size)
            )
            var attempt = _filter_window(
                ctx, scope, plan, window, mapped, packed, empty, timings
            )
            if not attempt:
                if mapped:
                    # A mapped slice can still cost multiple whole pages.
                    mapped = False
                else:
                    size = size // 2
                continue
            var local = attempt.take()
            if plan.page:
                ref page = plan.page.value()
                for i in range(len(local)):
                    if matched >= page.stop:
                        break
                    if (
                        matched >= page.skip
                        and (matched - page.skip) % page.stride == 0
                    ):
                        var at = len(local) - 1 - i if backward else i
                        tickets.append(UInt32(base) + local[at])
                    matched += 1
                if matched >= page.stop:
                    break
            elif not base:
                tickets = local^
            else:
                for ticket in local:
                    tickets.append(UInt32(base) + ticket)
            processed += size
        if backward:
            tickets.reverse()
        _ = (empty^, dummy^)
        started = Int(perf_counter_ns())
        var result = gather_row_tickets(projected, tickets, True)
        timings.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, timings^)
