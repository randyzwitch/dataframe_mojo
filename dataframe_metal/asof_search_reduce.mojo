"""Metal binary-search matching for ordered and stably partitioned as-of joins."""
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from std.sys import size_of
from .accelerator.gpu.target import MetalContext
from dataframe import DataFrame, DataType, LazyFrame, Series
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.asof_search import (
    asof_search,
    asof_group_search,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumn
from .asof_search_plan import (
    ASOF_TYPES,
    AsOfSearchPlan,
    plan_asof_search,
    index_asof_groups,
)
from .row_selection_layout import row_scan_frame


def _probe_tile[
    D: DType,
](
    ctx: MetalContext,
    scope: Scope,
    left: Series,
    rhs: NativeColumn[D],
    plan: AsOfSearchPlan,
    first: Int,
    starts: Optional[DeviceBuffer[DType.int32]],
    stops: Optional[DeviceBuffer[DType.int32]],
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[Int]:
    var started = Int(perf_counter_ns())
    var rows = len(left)
    var lhs = _place[D](scope, left, zero_copy)
    var left_validity = lhs.validity()
    var bits = (
        left_validity.take() if left_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    var ids = Optional[DeviceBuffer[DType.int32]]()
    var tickets = ctx.enqueue_create_buffer[DType.uint32](rows)
    var host = List[UInt32](length=rows, fill=UInt32.max)
    var left_bytes = lhs.values().create_sub_buffer[DType.uint8](
        0, len(lhs.values()) * size_of[Scalar[D]]()
    )
    var right_bytes = rhs.values().create_sub_buffer[DType.uint8](
        0, len(rhs.values()) * size_of[Scalar[D]]()
    )
    try:
        if plan.indexed:
            ids = ctx.enqueue_create_buffer[DType.int32](rows)
            scope.enqueue_upload(
                ctx,
                ids.value(),
                plan.left_group_ids.unsafe_ptr().unsafe_offset(first),
            )
            scope.synchronize()
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if plan.indexed:
            var groups = len(plan.group_starts)
            ctx.enqueue_function[asof_group_search[D]](
                left_bytes,
                bits,
                right_bytes,
                ids.value(),
                starts.value(),
                stops.value(),
                UInt32(rows),
                UInt32(groups),
                UInt32(groups if len(plan.group_stops) > groups else 0),
                Int64(lhs.value_offset),
                Int64(lhs.validity_bit_offset),
                Int64(rhs.value_offset),
                UInt32(lhs.has_validity()),
                UInt32(plan.strategy == "forward"),
                UInt32(plan.strategy == "nearest"),
                UInt32(plan.exact),
                UInt32(plan.has_tolerance),
                plan.tolerance,
                tickets,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[asof_search[D]](
                left_bytes,
                bits,
                right_bytes,
                UInt32(rows),
                UInt32(plan.right_rows),
                Int64(lhs.value_offset),
                Int64(lhs.validity_bit_offset),
                Int64(rhs.value_offset),
                UInt32(lhs.has_validity()),
                UInt32(plan.strategy == "forward"),
                UInt32(plan.strategy == "nearest"),
                UInt32(plan.exact),
                UInt32(plan.has_tolerance),
                plan.tolerance,
                tickets,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches(1)
        ctx.enqueue_copy(host.unsafe_ptr(), tickets)
        scope.synchronize()
        scope.record_download(4 * rows)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (lhs^, bits^, ids^, tickets^, host^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    var matches = List[Int](length=rows, fill=-1)
    var stop = len(plan.right_order) if plan.indexed else plan.right_rows
    for row in range(rows):
        if host[row] != UInt32.max:
            var ticket = Int(host[row])
            if ticket >= stop:
                raise Error("Invalid Metal as-of row ticket")
            matches[row] = plan.right_order[ticket] if plan.indexed else ticket
    _ = (lhs^, bits^, ids^, tickets^, host^)
    return matches^


def _probe_tiles[
    D: DType
](
    scope: Scope,
    left: Series,
    right_key: Series,
    right: DataFrame,
    plan: AsOfSearchPlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[Series]:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    # Page rounding can differ between consecutive slices. Under a finite
    # budget use exact-width uploads to guarantee every tile will fit.
    var mapped = zero_copy and scope.info()[2] < 0
    var rhs = _place[D](scope, right_key, mapped)
    var groups = len(plan.group_starts)
    var limits = len(plan.group_stops)
    var bounds = checked_mul(checked_add(groups, limits), 4)
    var host_index = checked_add(
        bounds, checked_mul(len(plan.left_group_ids), 4)
    )
    var index_memory = _NativeReservation(
        scope,
        checked_add(bounds, host_index),
        owned=bounds,
        staging=host_index,
    )
    # Each row needs one UInt32 ticket on each side, a host Int for the
    # gather, its key and optionally an Int32 group ID. Bound a sliced or
    # repacked bitmap by one device and one staging byte per nullable row.
    var owned = 8 if plan.indexed else 4
    var per_row = (
        owned + 12 + size_of[Scalar[D]]() + 2 * Int(left.null_count() > 0)
    )
    var tile = min(plan.rows, 65536)
    var memory = scope.info()
    if memory[2] >= 0:
        _ = scope.check(per_row + 1)
        tile = min(tile, (memory[2] - memory[0] - 1) // per_row)
    var starts = Optional[DeviceBuffer[DType.int32]]()
    var stops = Optional[DeviceBuffer[DType.int32]]()
    if plan.indexed:
        starts = ctx.enqueue_create_buffer[DType.int32](groups)
        stops = ctx.enqueue_create_buffer[DType.int32](limits)
        try:
            scope.enqueue_upload(
                ctx, starts.value(), plan.group_starts.unsafe_ptr()
            )
            scope.enqueue_upload(
                ctx, stops.value(), plan.group_stops.unsafe_ptr()
            )
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (starts^, stops^, index_memory^, rhs^)
            raise error^
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    # Rechunk each input payload at most once. Retain the gathered chunks
    # in order without keeping a left-sized vector of host positions.
    var sources = List[Series]()
    var parts = List[List[Series]]()
    for output in plan.outputs:
        sources.append(right._columns[output[0]].rechunk())
        parts.append(List[Series]())
    times.finish_ns += Int(perf_counter_ns()) - started
    for first in range(0, plan.rows, tile):
        var rows = min(tile, plan.rows - first)
        var scratch = _NativeReservation(
            scope,
            (owned + 12) * rows + 1,
            owned=owned * rows + 1,
            staging=12 * rows,
        )
        var matches = _probe_tile[D](
            ctx,
            scope,
            left.slice(first, rows),
            rhs,
            plan,
            first,
            starts,
            stops,
            mapped,
            times,
        )
        started = Int(perf_counter_ns())
        for i in range(len(sources)):
            parts[i].append(sources[i].take_or_null(matches))
        times.finish_ns += Int(perf_counter_ns()) - started
        _ = (matches^, scratch^)
    _ = (rhs^, starts^, stops^, index_memory^)
    started = Int(perf_counter_ns())
    var result = List[Series]()
    for i in range(len(parts)):
        result.append(Series._from_chunks(parts[i]).rename(plan.outputs[i][1]))
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_asof_search(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal as-of joins require an Apple compilation target")
    else:
        var offered = plan_asof_search(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: as-of join was not accepted"
            )
        var plan = offered.take()
        var left = row_scan_frame(region, 0)
        var right = row_scan_frame(region, 1)
        var times = HandoffTimings()
        var columns = left._columns.copy()
        if not plan.rows or not plan.right_rows:
            var missing = List[Int](length=plan.rows, fill=-1)
            for output in plan.outputs:
                columns.append(
                    right._columns[output[0]]
                    .take_or_null(missing)
                    .rename(output[1])
                )
            return (DataFrame(columns^, height=plan.rows), times^)
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var left_key = left.column(plan.left_key)
        var right_key = right.column(plan.right_key)
        if plan.indexed:
            started = Int(perf_counter_ns())
            index_asof_groups(plan, left, right)
            right_key = right_key.take(plan.right_order)
            times.upload_ns += Int(perf_counter_ns()) - started
        comptime for i in range(len(ASOF_TYPES)):
            comptime D = ASOF_TYPES[i]
            if plan.dtype.physical() == DataType.of(D):
                var payload = _probe_tiles[D](
                    scope,
                    left_key,
                    right_key,
                    right,
                    plan,
                    zero_copy,
                    times,
                )
                if len(payload) != len(plan.outputs):
                    raise Error("Invalid Metal as-of output width")
                started = Int(perf_counter_ns())
                for field in payload:
                    columns.append(field.copy())
                var result = DataFrame(columns^, height=plan.rows)
                times.finish_ns += Int(perf_counter_ns()) - started
                scope.mark_success()
                return (result^, times^)
        raise Error("Unsupported Metal as-of key layout")
