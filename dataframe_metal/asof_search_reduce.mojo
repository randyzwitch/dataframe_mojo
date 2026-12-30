"""Metal binary-search matching for ordered and stably partitioned as-of joins."""
from std.time import perf_counter_ns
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
from .accelerator.gpu.typed_storage import _NativeReservation
from .asof_search_plan import (
    ASOF_TYPES,
    AsOfSearchPlan,
    plan_asof_search,
    index_asof_groups,
)
from .row_selection_layout import row_scan_frame


def _matches[
    dtype: DType,
](
    ctx: MetalContext,
    scope: Scope,
    left: Series,
    right: Series,
    rows: Int,
    right_rows: Int,
    forward: Bool,
    nearest: Bool,
    exact: Bool,
    has_tolerance: Bool,
    tolerance: UInt64,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[Int]:
    var started = Int(perf_counter_ns())
    var lhs = _place[dtype](scope, left, zero_copy)
    var rhs = _place[dtype](scope, right, zero_copy)
    var left_validity = lhs.validity()
    var bits = (
        left_validity.take() if left_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    times.upload_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var tickets = ctx.enqueue_create_buffer[DType.uint32](rows)
    var host = List[UInt32](length=rows, fill=UInt32.max)
    try:
        ctx.enqueue_function[asof_search[dtype]](
            lhs.values().create_sub_buffer[DType.uint8](
                0, len(lhs.values()) * size_of[Scalar[dtype]]()
            ),
            bits,
            rhs.values().create_sub_buffer[DType.uint8](
                0, len(rhs.values()) * size_of[Scalar[dtype]]()
            ),
            UInt32(rows),
            UInt32(right_rows),
            Int64(lhs.value_offset),
            Int64(lhs.validity_bit_offset),
            Int64(rhs.value_offset),
            UInt32(lhs.has_validity()),
            UInt32(forward),
            UInt32(nearest),
            UInt32(exact),
            UInt32(has_tolerance),
            tolerance,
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
        _ = (lhs^, rhs^, bits^, tickets^, host^)
        raise error^
    times.kernel_ns = Int(perf_counter_ns()) - started
    var matches = List[Int](length=rows, fill=-1)
    for row in range(rows):
        if host[row] != UInt32.max:
            if Int(host[row]) >= right_rows:
                raise Error("Invalid Metal as-of row ticket")
            matches[row] = Int(host[row])
    _ = (lhs^, rhs^, bits^, tickets^, host^)
    return matches^


def _matches_grouped[
    dtype: DType,
](
    ctx: MetalContext,
    scope: Scope,
    left: Series,
    right: Series,
    plan: AsOfSearchPlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[Int]:
    var started = Int(perf_counter_ns())
    var lhs = _place[dtype](scope, left, zero_copy)
    var rhs = _place[dtype](scope, right, zero_copy)
    var left_validity = lhs.validity()
    var bits = (
        left_validity.take() if left_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    var rows = plan.rows
    var groups = len(plan.group_starts)
    var ids_bytes = checked_mul(rows, 4)
    var stops = len(plan.group_stops)
    var bounds_bytes = checked_mul(checked_add(groups, stops), 4)
    var group_bytes = checked_add(ids_bytes, bounds_bytes)
    var group_reservation = _NativeReservation(
        scope,
        checked_mul(group_bytes, 2),
        owned=group_bytes,
        staging=group_bytes,
    )
    var group_ids = ctx.enqueue_create_buffer[DType.int32](rows)
    var group_starts = ctx.enqueue_create_buffer[DType.int32](groups)
    var group_stops = ctx.enqueue_create_buffer[DType.int32](stops)
    var tickets = ctx.enqueue_create_buffer[DType.uint32](rows)
    var host = List[UInt32](length=rows, fill=UInt32.max)
    try:
        scope.enqueue_upload(ctx, group_ids, plan.left_group_ids.unsafe_ptr())
        scope.enqueue_upload(ctx, group_starts, plan.group_starts.unsafe_ptr())
        scope.enqueue_upload(ctx, group_stops, plan.group_stops.unsafe_ptr())
        scope.synchronize()
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[asof_group_search[dtype]](
            lhs.values().create_sub_buffer[DType.uint8](
                0, len(lhs.values()) * size_of[Scalar[dtype]]()
            ),
            bits,
            rhs.values().create_sub_buffer[DType.uint8](
                0, len(rhs.values()) * size_of[Scalar[dtype]]()
            ),
            group_ids,
            group_starts,
            group_stops,
            UInt32(rows),
            UInt32(groups),
            UInt32(groups if stops > groups else 0),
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
        _ = (
            lhs^,
            rhs^,
            bits^,
            group_ids^,
            group_starts^,
            group_stops^,
            tickets^,
            host^,
            group_reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    var matches = List[Int](length=rows, fill=-1)
    for row in range(rows):
        if host[row] != UInt32.max:
            var ticket = Int(host[row])
            if ticket < 0 or ticket >= len(plan.right_order):
                raise Error("Invalid Metal grouped as-of row ticket")
            matches[row] = plan.right_order[ticket]
    _ = (
        lhs^,
        rhs^,
        bits^,
        group_ids^,
        group_starts^,
        group_stops^,
        tickets^,
        host^,
        group_reservation^,
    )
    return matches^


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
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var staging = _NativeReservation(
            scope,
            checked_mul(plan.rows, 16) + 1,
            owned=checked_mul(plan.rows, 4) + 1,
            staging=checked_mul(plan.rows, 12),
        )
        var left_key = left.column(plan.left_key)
        var right_key = right.column(plan.right_key)
        if plan.indexed:
            started = Int(perf_counter_ns())
            index_asof_groups(plan, left, right)
            right_key = right_key.take(plan.right_order)
            times.upload_ns += Int(perf_counter_ns()) - started
        var matches = List[Int]()
        comptime for i in range(len(ASOF_TYPES)):
            comptime D = ASOF_TYPES[i]
            if plan.dtype.physical() == DataType.of(D):
                if plan.indexed:
                    matches = _matches_grouped[D](
                        ctx,
                        scope,
                        left_key,
                        right_key,
                        plan,
                        zero_copy,
                        times,
                    )
                else:
                    matches = _matches[D](
                        ctx,
                        scope,
                        left_key,
                        right_key,
                        plan.rows,
                        plan.right_rows,
                        plan.strategy == "forward",
                        plan.strategy == "nearest",
                        plan.exact,
                        plan.has_tolerance,
                        plan.tolerance,
                        zero_copy,
                        times,
                    )
        if len(matches) != plan.rows:
            raise Error("Unsupported Metal as-of key layout")
        started = Int(perf_counter_ns())
        for output in plan.outputs:
            columns.append(
                right._columns[output[0]]
                .take_or_null(matches)
                .rename(output[1])
            )
        var result = DataFrame(columns^, height=plan.rows)
        times.finish_ns = Int(perf_counter_ns()) - started
        _ = staging^
        scope.mark_success()
        return (result^, times^)
