"""Membership joins over two resident integer inputs, returning preserved rows."""

from std.bit import next_power_of_two
from std.collections import Dict
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.join_type import (
    JOIN_ANTI,
    JOIN_RIGHT_ANTI,
    JOIN_RIGHT_SEMI,
    JOIN_SEMI,
)
from dataframe.planning.model import JOIN, SCAN_FRAME
from .accelerator.faults import data_fault
from .accelerator.gpu.erased_input import NumericView, numeric_views
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.semijoin import (
    MAX_MEMBERSHIP_SLOTS,
    build_membership,
    probe_membership,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .row_selection import compact_row_flags, gather_row_tickets
from .row_selection_layout import gather_layout, gather_supported


@fieldwise_init
struct SemiJoinPlan(Copyable, Movable):
    var build_slot: Int
    var probe_slot: Int
    var build_name: String
    var probe_name: String
    var dtype: DataType
    var anti: Bool
    var flipped: Bool


def _native_key(series: Series) -> Bool:
    # Obtaining a pointer to a repeating buffer expands its whole logical
    # owner. Check both buffers before sampling or binding any input.
    comptime for D in [DType.int32, DType.int64]:
        if series.dtype() == DataType.of(D):
            for chunk in series.chunks():
                if not chunk._data.isa[Column[Scalar[D]]]():
                    return False
                ref column = chunk._data[Column[Scalar[D]]]
                if column._data.repeats() or column._bits.repeats():
                    return False
            return True
    return False


def _check_bitmap(part: NumericView) raises:
    if part.nullable and (
        part.bit_offset < 0 or part.rows > Int(UInt32.max) - part.bit_offset
    ):
        raise Error("Metal membership join validity offset exceeds UInt32")


def plan_semijoin(region: LazyFrame) raises -> Optional[SemiJoinPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 3
        or nodes[0].kind != SCAN_FRAME
        or nodes[1].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].source_failure
        or nodes[0].scan_projection()
        or nodes[1].scan_projection()
    ):
        return None
    ref node = nodes[2]
    if (
        node.kind != JOIN
        or node.left != 0
        or node.right != 1
        or node.how
        not in [JOIN_SEMI, JOIN_ANTI, JOIN_RIGHT_SEMI, JOIN_RIGHT_ANTI]
        or len(node.names) != 1
        or len(node.right_keys) != 1
        or node.join_validate != 0
    ):
        return None
    var flipped = node.how == JOIN_RIGHT_SEMI or node.how == JOIN_RIGHT_ANTI
    var probe_slot = nodes[1 if flipped else 0].source_slot()
    var build_slot = nodes[0 if flipped else 1].source_slot()
    ref probe = region._plan._frames[probe_slot]
    ref build = region._plan._frames[build_slot]
    var probe_name = (
        node.right_keys[0].copy() if flipped else node.names[0].copy()
    )
    var build_name = (
        node.names[0].copy() if flipped else node.right_keys[0].copy()
    )
    if (
        probe.height() > Int(Int32.max)
        or build.height() > Int(Int32.max)
        or probe_name not in probe.columns()
        or build_name not in build.columns()
        or not gather_supported(probe, probe.columns())
    ):
        return None
    var dtype = probe.column(probe_name).dtype()
    if (
        dtype != DataType.INT32 and dtype != DataType.INT64
    ) or dtype != build.column(build_name).dtype():
        return None
    if not _native_key(build.column(build_name)) or not _native_key(
        probe.column(probe_name)
    ):
        return None
    return SemiJoinPlan(
        build_slot,
        probe_slot,
        build_name^,
        probe_name^,
        dtype,
        node.how == JOIN_ANTI or node.how == JOIN_RIGHT_ANTI,
        flipped,
    )


def semijoin_key(plan: SemiJoinPlan) -> String:
    return (
        String("integer_membership_join:v1:anti=")
        + String(Int(plan.anti))
        + ":preserve_right="
        + String(Int(plan.flipped))
        + ":key="
        + plan.dtype.name()
        + ":anchor=physical_left:nulls=never:validate=m:m"
    )


def _sample_kept(
    build: Series, probe: Series, plan: SemiJoinPlan
) raises -> String:
    # An exact bounded build set makes sampled probe membership informative;
    # sampling just the build could make a dense match look sparse. The
    # execution limit is independent of whether we can price the result.
    if len(build) > 4096 or not len(probe) or not len(build):
        return String()
    var keys = Dict[Int64, Bool]()
    var wide = plan.dtype == DataType.INT64
    for row in range(len(build)):
        var value = build.get(row)
        if not value.is_null():
            keys[value.int64() if wide else Int64(value.int32())] = True
    var sample = min(256, len(probe))
    var kept = 0
    for i in range(sample):
        var value = probe.get((2 * i + 1) * len(probe) // (2 * sample))
        var hit = False
        if not value.is_null():
            var key = value.int64() if wide else Int64(value.int32())
            hit = key in keys
        kept += Int(hit != plan.anti)
    return (
        ":build_distinct="
        + String(len(keys))
        + ":kept_sixteenths="
        + String((16 * kept + sample // 2) // sample)
    )


def semijoin_layout_keys(
    region: LazyFrame, plan: SemiJoinPlan
) raises -> Tuple[String, String]:
    ref build = region._plan._frames[plan.build_slot]
    ref probe = region._plan._frames[plan.probe_slot]
    if not _native_key(build.column(plan.build_name)) or not _native_key(
        probe.column(plan.probe_name)
    ):
        return (String(), String())
    var selectivity = _sample_kept(
        build.column(plan.build_name), probe.column(plan.probe_name), plan
    )
    if not selectivity:
        return (String(), String())
    var bk = gather_layout(build, [plan.build_name.copy()])
    var pk = gather_layout(probe, [plan.probe_name.copy()])
    var out = gather_layout(probe, probe.columns())
    if not bk[0] or not pk[0] or not out[0]:
        return (String(), String())
    var right = probe.height() if plan.flipped else build.height()
    var key = semijoin_key(plan) + ":right_rows=" + String(right) + selectivity
    return (
        key + ":build" + bk[0] + ":probe" + pk[0] + ":payload" + out[0],
        key + ":build" + bk[1] + ":probe" + pk[1] + ":payload" + out[1],
    )


def execute_semijoin(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal semi/anti joins require an Apple compilation target")
    else:
        var matched = plan_semijoin(region)
        if not matched:
            raise Error("Unsupported Metal semi/anti join")
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var plan = matched.take()
        ref build = region._plan._frames[plan.build_slot]
        ref probe = region._plan._frames[plan.probe_slot]
        var timings = HandoffTimings()
        var started = Int(perf_counter_ns())
        if not probe.height() or not build.height():
            var answer = probe.copy() if plan.anti else probe.clear()
            timings.finish_ns = Int(perf_counter_ns()) - started
            return (answer^, timings^)
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var capacity = min(
            MAX_MEMBERSHIP_SLOTS, next_power_of_two(2 * build.height())
        )
        var reservation = _NativeReservation(
            scope,
            checked_add(
                checked_mul(12, capacity),
                checked_add(checked_mul(4, probe.height()), 13),
            ),
        )
        var owners = List[NativeColumnAny]()
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var left = numeric_views(
            probe,
            plan.probe_name,
            scope,
            zero_copy,
            empty,
            owners,
            coalesce=True,
        )
        var right = numeric_views(
            build,
            plan.build_name,
            scope,
            zero_copy,
            empty,
            owners,
            coalesce=True,
        )
        var table = ctx.enqueue_create_buffer[DType.uint32](capacity)
        var keys = ctx.enqueue_create_buffer[DType.int64](capacity)
        var flags = ctx.enqueue_create_buffer[DType.uint32](probe.height())
        var control = ctx.enqueue_create_buffer[DType.uint32](3)
        var status = List[UInt32](length=3, fill=UInt32.max)
        var tickets = List[UInt32]()
        var build_blocks = 0
        var probe_blocks = 0
        timings.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_memset(table, UInt32(0))
            ctx.enqueue_memset(control, UInt32(0))
            var base = 0
            for part in right:
                _check_bitmap(part)
                var grid = (part.rows + 255) // 256
                ctx.enqueue_function[build_membership](
                    part.values,
                    part.bits,
                    UInt32(part.tag),
                    UInt32(part.nullable),
                    UInt32(part.bit_offset),
                    UInt32(part.rows),
                    UInt32(base),
                    UInt32(capacity - 1),
                    table,
                    keys,
                    control,
                    grid_dim=grid,
                    block_dim=256,
                )
                scope.record_launches(1)
                build_blocks += grid
                base += part.rows
            if base != build.height():
                raise Error("Metal join build windows do not cover their input")
            base = 0
            for part in left:
                _check_bitmap(part)
                var grid = (part.rows + 255) // 256
                ctx.enqueue_function[probe_membership](
                    part.values,
                    part.bits,
                    UInt32(part.tag),
                    UInt32(part.nullable),
                    UInt32(part.bit_offset),
                    UInt32(part.rows),
                    UInt32(base),
                    UInt32(capacity - 1),
                    UInt32(plan.anti),
                    table,
                    keys,
                    flags,
                    control,
                    grid_dim=grid,
                    block_dim=256,
                )
                scope.record_launches(1)
                probe_blocks += grid
                base += part.rows
            if base != probe.height():
                raise Error("Metal join probe windows do not cover their input")
            ctx.enqueue_copy(status.unsafe_ptr(), control)
            scope.record_download(12)
            tickets = compact_row_flags(ctx, scope, flags, probe.height())
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                owners^,
                left^,
                right^,
                table^,
                keys^,
                flags^,
                control^,
                status^,
                reservation^,
            )
            raise error^
        _ = (
            owners^,
            left^,
            right^,
            table^,
            keys^,
            flags^,
            control^,
            reservation^,
        )
        timings.kernel_ns = Int(perf_counter_ns()) - started
        if status[1] != UInt32(build_blocks) or status[2] != UInt32(
            probe_blocks
        ):
            raise Error("Metal membership join did not complete")
        if status[0]:
            raise data_fault("membership join exceeded bounded hash capacity")
        started = Int(perf_counter_ns())
        var answer = gather_row_tickets(probe, tickets, ordered=True)
        timings.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (answer^, timings^)
