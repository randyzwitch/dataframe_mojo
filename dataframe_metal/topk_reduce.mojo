"""Select bounded stable row tickets on Metal and gather the selected payload."""

from std.sys import size_of
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import NativeColumn, _NativeReservation
from .accelerator.gpu.topk import (
    CLASS_BIT,
    NO_TICKET,
    TOPK_GROUPS,
    TOPK_LANES,
    merge_topk_runs,
    select_topk_runs,
)
from .accelerator.gpu.erased_input import numeric_views
from .accelerator.gpu.numeric_view import NumericView, intersect_numeric_views
from .accelerator.gpu.typed_storage import NativeColumnAny
from .row_filter_reduce import FilterMask, enqueue_filter_mask
from .row_selection import gather_row_tickets
from .topk_plan import TOPK_TYPES, ranking_type, TopKPlan, plan_topk, topk_frame


def _tile_width(k: Int) -> Int:
    return 1 if k == 1 else TOPK_LANES if k <= TOPK_LANES else 1024


def _groups(rows: Int, width: Int) -> Int:
    var size = max(TOPK_LANES, width)
    return min(TOPK_GROUPS, (rows + size - 1) // size)


def _tickets[
    D: DType
](
    frame: DataFrame,
    plan: TopKPlan,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> List[UInt32]:
    comptime if not METAL_TARGET:
        raise Error("Metal top-K requires an Apple compilation target")
    else:
        var source = frame.column(plan.key)
        var k = min(plan.limit, len(source))
        var width = _tile_width(k)
        var chunks = source.chunks()
        var max_runs = 0
        for chunk in chunks:
            if len(chunk):
                max_runs = max(
                    max_runs, _groups(len(chunk), width) + Int(max_runs != 0)
                )
        var entries = checked_mul(max_runs, k)
        # Two reusable arrays of (UInt64 key, UInt32 class/ticket), and one
        # byte for an unused all-valid binding. Mapped inputs charge separately.
        var reservation = _NativeReservation(
            scope, checked_add(1, checked_mul(entries, 24))
        )
        var ctx = scope.context()
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var keys = ctx.enqueue_create_buffer[DType.uint64](entries)
        var rows = ctx.enqueue_create_buffer[DType.uint32](entries)
        var next_keys = ctx.enqueue_create_buffer[DType.uint64](entries)
        var next_rows = ctx.enqueue_create_buffer[DType.uint32](entries)
        var owners = List[NativeColumn[D]]()
        var constants = List[Series]()
        var tickets = List[UInt32](length=k, fill=NO_TICKET)
        var base = 0
        var mask = Optional[FilterMask]()
        var predicate_owners = List[NativeColumnAny]()
        var views = List[List[NumericView]]()
        try:
            if plan.selection:
                var start = Int(perf_counter_ns())
                ref selection = plan.selection.value()
                var predicate_frame = selection.predicate_frame(frame)
                for name in selection.inputs:
                    views.append(
                        numeric_views(
                            predicate_frame,
                            name,
                            scope,
                            zero_copy,
                            empty,
                            predicate_owners,
                            coalesce=True,
                        )
                    )
                var segments = intersect_numeric_views(views, frame.height())
                mask = enqueue_filter_mask(
                    ctx, scope, selection, segments, empty, frame.height()
                )
                timings.upload_ns += Int(perf_counter_ns()) - start
            # Without a mask, the kernel ignores the binding. The merge
            # workspace is idle while selecting runs, and never aliases rows.
            for chunk in chunks:
                if not len(chunk):
                    continue
                var started = Int(perf_counter_ns())
                ref column = chunk._data[Column[Scalar[D]]]
                var broadcast = column.is_constant()
                if broadcast:
                    constants.append(Series(source.name(), column._resized(1)))
                    owners.append(
                        _place[D](
                            scope, constants[len(constants) - 1], zero_copy
                        )
                    )
                else:
                    owners.append(_place[D](scope, chunk, zero_copy))
                ref key = owners[len(owners) - 1]
                var validity = key.validity()
                var bits = validity.take() if validity else empty.copy()
                if (
                    key.value_offset < 0
                    or key.value_offset > Int.max - key.length
                    or key.validity_bit_offset < 0
                    or key.validity_bit_offset > Int(UInt32.max) - key.length
                ):
                    raise Error(
                        "Metal top-K input offset exceeds its address range"
                    )
                var flags = (
                    UInt32(plan.descending)
                    | (UInt32(plan.nulls_last) << 1)
                    | (UInt32(key.has_validity()) << 2)
                    | (UInt32(broadcast) << 3)
                    | (UInt32(Bool(mask)) << 4)
                )
                timings.upload_ns += Int(perf_counter_ns()) - started
                started = Int(perf_counter_ns())
                var groups = _groups(len(chunk), width)
                # The previous span's best K occupy run zero. New workgroups
                # write disjoint runs and read only this native span.
                comptime for w in [1, TOPK_LANES, 1024]:
                    if width == w:
                        ctx.enqueue_function[select_topk_runs[D, w]](
                            key.values().create_sub_buffer[DType.uint8](
                                0, len(key.values()) * size_of[Scalar[D]]()
                            ),
                            bits,
                            mask.value().flags if mask else next_rows,
                            UInt64(key.value_offset),
                            UInt32(key.validity_bit_offset),
                            UInt32(base),
                            UInt32(len(chunk)),
                            flags,
                            UInt32(groups),
                            UInt32(k),
                            UInt32(base != 0),
                            keys,
                            rows,
                            grid_dim=groups,
                            block_dim=TOPK_LANES,
                        )
                        scope.record_launches(1)
                var runs = groups + Int(base != 0)
                while runs > 1:
                    var merged = (runs + 1) // 2
                    ctx.enqueue_function[merge_topk_runs](
                        keys,
                        rows,
                        UInt32(runs),
                        UInt32(k),
                        next_keys,
                        next_rows,
                        grid_dim=(merged * k + TOPK_LANES - 1) // TOPK_LANES,
                        block_dim=TOPK_LANES,
                    )
                    scope.record_launches(1)
                    swap(keys, next_keys)
                    swap(rows, next_rows)
                    runs = merged
                base += len(chunk)
                timings.kernel_ns += Int(perf_counter_ns()) - started
            var started = Int(perf_counter_ns())
            ctx.enqueue_copy(
                tickets.unsafe_ptr(), rows.create_sub_buffer[DType.uint32](0, k)
            )
            scope.synchronize()
            scope.record_download(k * 4)
            timings.kernel_ns += Int(perf_counter_ns()) - started
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                owners^,
                constants^,
                mask^,
                predicate_owners^,
                views^,
                chunks^,
                keys^,
                rows^,
                next_keys^,
                next_rows^,
                empty^,
                tickets^,
                reservation^,
            )
            raise error^
        _ = (
            owners^,
            constants^,
            mask^,
            predicate_owners^,
            views^,
            chunks^,
            keys^,
            rows^,
            next_keys^,
            next_rows^,
            empty^,
            reservation^,
        )
        if base != len(source):
            raise Error("Metal top-K did not cover all source rows")
        for i in range(k):
            if tickets[i] == NO_TICKET:
                if not plan.selection:
                    raise Error("Metal top-K did not fill the result")
                for j in range(i, k):
                    if tickets[j] != NO_TICKET:
                        raise Error("Invalid Metal top-K padding")
                while len(tickets) > i:
                    _ = tickets.pop()
                break
            tickets[i] &= ~CLASS_BIT
        return tickets^


def execute_topk(
    region: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var selected = plan_topk(region)
    if not selected:
        raise Error("Metal top-K did not accept this region")
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var plan = selected.take()
    var frame = topk_frame(region)
    var timings = HandoffTimings()
    if not frame.height():
        return (frame^, timings^)
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var started = Int(perf_counter_ns())
    _ = scope.context()
    timings.context_ns = Int(perf_counter_ns()) - started
    var tickets = List[UInt32]()
    var encoding = ranking_type(plan.dtype)
    comptime for i in range(len(TOPK_TYPES)):
        comptime D = TOPK_TYPES[i]
        if encoding == DataType.of(D):
            tickets = _tickets[D](frame, plan, scope, zero_copy, timings)
    started = Int(perf_counter_ns())
    var result = gather_row_tickets(frame, tickets, ordered=False)
    timings.finish_ns = Int(perf_counter_ns()) - started
    scope.mark_success()
    return (result^, timings^)
