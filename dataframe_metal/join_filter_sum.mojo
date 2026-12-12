"""A resident inner equijoin followed by a native integer filter and sum."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series, col, lit
from dataframe.join_type import JOIN_INNER
from dataframe.lazy import FILTER, SELECT
from .accelerator.faults import data_fault
from .accelerator.gpu.equijoin import JOIN_INVALID_RANGE, encode_join_field
from .accelerator.gpu.erased_input import numeric_views, single_native_span
from .accelerator.gpu.filter_sum import BLOCK_SIZE
from .accelerator.gpu.join_filter_sum import (
    filtered_join_partials,
    finish_join_partials,
)
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .equijoin import _probe_unique_keys
from .equijoin_inputs import JoinInputs
from .equijoin_plan import EquiJoinPlan, plan_equijoin
from .filter_plan import FilterSum, plan_region
from .group_keys import tuple_descriptor
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct JoinedFilterSum(Movable):
    var join: LazyFrame
    var keys: EquiJoinPlan
    var reduction: FilterSum
    var predicate_side: Bool
    var predicate_name: String
    var value_side: Bool
    var value_name: String


def join_filter_tail(region: LazyFrame, frame: DataFrame) -> LazyFrame:
    var tail = region._plan.with_input(frame)
    for at in range(3, len(region._plan._nodes)):
        tail = tail.push(region._plan._nodes[at].copy())
    return LazyFrame(_context=tail^)


def plan_join_filter_sum(region: LazyFrame) raises -> Optional[JoinedFilterSum]:
    ref nodes = region._plan._nodes
    if len(nodes) < 5 or nodes[len(nodes) - 1].kind != SELECT:
        return None
    for at in range(3, len(nodes)):
        if nodes[at].left != at - 1 or (
            at < len(nodes) - 1 and nodes[at].kind != FILTER
        ):
            return None
    var join = region.copy()
    while len(join._plan._nodes) > 3:
        _ = join._plan._nodes.pop()
    var found = plan_equijoin(join)
    if not found:
        return None
    var keys = found.take()
    if keys.how != JOIN_INNER or keys.validation or len(keys.left_keys) != 1:
        return None
    var left = row_scan_frame(join, keys.left_scan)
    var right = row_scan_frame(join, keys.right_scan)
    if not left.column(keys.left_keys[0]).dtype().is_integer():
        return None
    var columns = List[Series]()
    for name in keys.left_output:
        columns.append(left.column(name).slice(0, 0))
    for at in range(len(keys.right_output)):
        columns.append(
            right.column(keys.right_output[at])
            .slice(0, 0)
            .rename(keys.right_names[at])
        )
    var tail = join_filter_tail(region, DataFrame(columns^))
    var filtered = plan_region(tail)
    if not filtered:
        return None
    var spec = filtered.take()
    if spec.filter_dtype != DataType.INT32 or spec.dtype != DataType.INT32:
        return None
    var filter_at = (
        keys.right_names.index(spec.filter_column) if spec.filter_column
        in keys.right_names else -1
    )
    var value_at = (
        keys.right_names.index(spec.column) if spec.column
        in keys.right_names else -1
    )
    var filter_name = (
        keys.right_output[filter_at].copy() if filter_at
        >= 0 else spec.filter_column.copy()
    )
    var value_name = (
        keys.right_output[value_at].copy() if value_at
        >= 0 else spec.column.copy()
    )
    var source = right.copy() if filter_at >= 0 else left.copy()
    var values = right.copy() if value_at >= 0 else left.copy()
    if (
        left.height()
        and right.height()
        and (
            not single_native_span(source.column(filter_name))
            or not single_native_span(values.column(value_name))
        )
    ):
        return None
    return JoinedFilterSum(
        join^,
        keys^,
        spec^,
        filter_at >= 0,
        filter_name^,
        value_at >= 0,
        value_name^,
    )


def filter_join_input(plan: JoinedFilterSum) raises -> LazyFrame:
    # The accepted predicate uses only one side of an inner join. Apply it
    # before the materialized join so rejected rows never become match pairs.
    var join = plan.join.copy()
    var scan = (
        plan.keys.right_scan if plan.predicate_side else plan.keys.left_scan
    )
    var slot = join._plan._nodes[scan].source_slot()
    var lo = Int32(max(plan.reduction.low, Int64(Int32.min)))
    var hi = Int32(min(plan.reduction.high, Int64(Int32.max)))
    var key = col(plan.predicate_name)
    join._plan._frames[slot] = join._plan._frames[slot].filter(
        (key >= lit(lo)) & (key <= lit(hi))
    )
    return join^


def _finish_sum(
    spec: FilterSum, total: Int64, count: Int64
) raises -> DataFrame:
    if total > Int64(Int32.max) or total < Int64(Int32.min):
        raise data_fault("int32 expression sum overflow")
    return DataFrame(
        [
            Series(
                spec.output,
                Column[Int32]([Int32(total)], [count >= Int64(spec.min_count)]),
            )
        ]
    )


def execute_join_filter_sum(
    region: LazyFrame, plan: JoinedFilterSum, zero_copy: Bool
) raises -> Optional[Tuple[DataFrame, HandoffTimings]]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal join filter sum requires an Apple compilation target"
        )
    else:
        var timings = HandoffTimings()
        var left = row_scan_frame(plan.join, plan.keys.left_scan)
        var right = row_scan_frame(plan.join, plan.keys.right_scan)
        var probes = left.height()
        var builds = right.height()
        if not probes or not builds:
            return Optional((_finish_sum(plan.reduction, 0, 0), timings^))
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var blocks = (probes + BLOCK_SIZE - 1) // BLOCK_SIZE
        var bytes = checked_add(
            checked_add(
                checked_mul(checked_add(probes, builds), 16),
                checked_mul(probes, 8),
            ),
            checked_add(checked_mul(blocks, 16), 29),
        )
        var reserved = _NativeReservation(scope, bytes)
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var owners = List[NativeColumnAny]()
        var predicates = numeric_views(
            right.copy() if plan.predicate_side else left.copy(),
            plan.predicate_name,
            scope,
            zero_copy,
            empty,
            owners,
            coalesce=True,
        )
        var payloads = numeric_views(
            right.copy() if plan.value_side else left.copy(),
            plan.value_name,
            scope,
            zero_copy,
            empty,
            owners,
            coalesce=True,
        )
        if len(predicates) != 1 or len(payloads) != 1:
            return None
        ref predicate = predicates[0]
        ref payload = payloads[0]
        var filter_descriptor = tuple_descriptor(
            DataType.INT32,
            predicate.tag,
            predicate.nullable,
            predicate.bit_offset,
            predicate.value_bit_offset,
            predicate.rows,
        )
        var payload_descriptor = tuple_descriptor(
            DataType.INT32,
            payload.tag,
            payload.nullable,
            payload.bit_offset,
            payload.value_bit_offset,
            payload.rows,
        )
        var keys = JoinInputs()
        keys.bind_pair(
            left.column(plan.keys.left_keys[0]),
            right.column(plan.keys.right_keys[0]),
            0,
            scope,
            zero_copy,
            empty,
        )
        var probe_codes = ctx.enqueue_create_buffer[DType.uint64](2 * probes)
        var build_codes = ctx.enqueue_create_buffer[DType.uint64](2 * builds)
        var unused_lut = ctx.enqueue_create_buffer[DType.uint64](1)
        var fault = ctx.enqueue_create_buffer[DType.uint32](1)
        var tickets = ctx.enqueue_create_buffer[DType.uint32](probes)
        var counts = ctx.enqueue_create_buffer[DType.uint32](probes)
        var partials = ctx.enqueue_create_buffer[DType.int64](2 * blocks)
        var result = ctx.enqueue_create_buffer[DType.int64](2)
        timings.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var hashed: Bool
        var host = List[Int64]()
        var status = List[UInt32](length=1, fill=UInt32.max)
        try:
            ctx.enqueue_memset(fault, UInt32(0))
            for window in keys.windows:
                ref view = window.view
                ctx.enqueue_function[encode_join_field](
                    view.values,
                    view.bits,
                    unused_lut,
                    window.descriptor,
                    UInt32.max,
                    UInt32(0),
                    UInt32(view.rows),
                    UInt32(window.base),
                    UInt32(builds if window.build else probes),
                    UInt32(0),
                    build_codes.copy() if window.build else probe_codes.copy(),
                    fault,
                    grid_dim=(view.rows + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
            hashed = _probe_unique_keys(
                ctx,
                scope,
                probe_codes,
                build_codes,
                tickets,
                counts,
                probes,
                builds,
            )
            if hashed:
                ctx.enqueue_function[filtered_join_partials](
                    tickets,
                    UInt32(probes),
                    UInt32(builds),
                    predicate.values,
                    predicate.bits,
                    filter_descriptor,
                    UInt32(plan.predicate_side),
                    payload.values,
                    payload.bits,
                    payload_descriptor,
                    UInt32(plan.value_side),
                    plan.reduction.low,
                    plan.reduction.high,
                    partials,
                    fault,
                    grid_dim=blocks,
                    block_dim=BLOCK_SIZE,
                )
                ctx.enqueue_function[finish_join_partials](
                    partials,
                    UInt32(blocks),
                    result,
                    grid_dim=1,
                    block_dim=BLOCK_SIZE,
                )
                scope.record_launches(2)
                ctx.enqueue_copy(status.unsafe_ptr(), fault)
                host = scope.read_control(result)
                scope.record_download(20)
            else:
                # The table may have been rejected before it submitted a command.
                scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                predicates^,
                payloads^,
                owners^,
                keys^,
                probe_codes^,
                build_codes^,
                unused_lut^,
                fault^,
                tickets^,
                counts^,
                partials^,
                result^,
                reserved^,
                status^,
            )
            raise error^
        _ = (
            predicates^,
            payloads^,
            owners^,
            keys^,
            probe_codes^,
            build_codes^,
            unused_lut^,
            fault^,
            tickets^,
            counts^,
            partials^,
            result^,
            reserved^,
        )
        scope.mark_success()
        if not hashed:
            return None
        timings.kernel_ns = Int(perf_counter_ns()) - started
        if status[0] & JOIN_INVALID_RANGE:
            raise Error("Metal resident join has an invalid build ticket")
        if host[1] < 0 or host[1] > Int64(probes):
            raise Error("Metal resident join sum returned an invalid count")
        started = Int(perf_counter_ns())
        var finished = _finish_sum(plan.reduction, host[0], host[1])
        timings.finish_ns = Int(perf_counter_ns()) - started
        return Optional((finished^, timings^))
