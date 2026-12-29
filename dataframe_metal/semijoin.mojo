"""Integer hash and sorted tuple membership joins, returning preserved rows."""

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
    probe_sorted_membership,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .equijoin_inputs import JoinInputs, _JoinLabels, _encode_join_windows
from .equijoin_plan import _key_supported, needs_join_labels
from .ticket_sort import sort_tickets, ticket_capacity
from .row_selection import compact_row_flags, gather_row_tickets
from .row_selection_layout import (
    gather_layout,
    gather_supported,
    row_scan_frame,
)


@fieldwise_init
struct SemiJoinPlan(Copyable, Movable):
    var build_scan: Int
    var probe_scan: Int
    var build_keys: List[String]
    var probe_keys: List[String]
    var dtypes: List[DataType]
    var anti: Bool
    var flipped: Bool

    def hashed(self) -> Bool:
        return len(self.dtypes) == 1 and self.dtypes[0] in [
            DataType.INT32,
            DataType.INT64,
        ]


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
    ):
        return None
    ref node = nodes[2]
    if (
        node.kind != JOIN
        or node.left not in [0, 1]
        or node.right != 1 - node.left
        or node.how
        not in [JOIN_SEMI, JOIN_ANTI, JOIN_RIGHT_SEMI, JOIN_RIGHT_ANTI]
        or not node.names
        or len(node.names) != len(node.right_keys)
        or len(node.names) > Int(UInt32.max) // 2
        or node.join_validate != 0
    ):
        return None
    var flipped = node.how == JOIN_RIGHT_SEMI or node.how == JOIN_RIGHT_ANTI
    var probe_scan = node.right if flipped else node.left
    var build_scan = node.left if flipped else node.right
    var probe = row_scan_frame(region, probe_scan)
    var build = row_scan_frame(region, build_scan)
    var probe_keys = node.right_keys.copy() if flipped else node.names.copy()
    var build_keys = node.names.copy() if flipped else node.right_keys.copy()
    var probe_names = probe.columns()
    var build_names = build.columns()
    if (
        probe.height() > Int(Int32.max)
        or build.height() > Int(Int32.max)
        or not gather_supported(probe, probe_names)
    ):
        return None
    var dtypes = List[DataType]()
    var seen = List[String]()
    for i in range(len(probe_keys)):
        if (
            probe_keys[i] not in probe_names
            or build_keys[i] not in build_names
            or node.names[i] in seen
        ):
            return None
        seen.append(node.names[i].copy())
        var a = probe.column(probe_keys[i])
        var b = build.column(build_keys[i])
        if (
            a.dtype() != b.dtype()
            or not _key_supported(a)
            or not _key_supported(b)
        ):
            return None
        dtypes.append(a.dtype())
    return SemiJoinPlan(
        build_scan,
        probe_scan,
        build_keys^,
        probe_keys^,
        dtypes^,
        node.how == JOIN_ANTI or node.how == JOIN_RIGHT_ANTI,
        flipped,
    )


def semijoin_key(plan: SemiJoinPlan) -> String:
    if not plan.hashed():
        var key = (
            String("sorted_membership_join:v1:anti=")
            + String(Int(plan.anti))
            + ":preserve_right="
            + String(Int(plan.flipped))
        )
        for dtype in plan.dtypes:
            key += ":key=" + dtype.name()
        return key + ":nulls=never:validate=m:m"
    return (
        String("integer_membership_join:v1:anti=")
        + String(Int(plan.anti))
        + ":preserve_right="
        + String(Int(plan.flipped))
        + ":key="
        + plan.dtypes[0].name()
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
    var wide = plan.dtypes[0] == DataType.INT64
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
    # Hash calibration samples one exact integer domain. The sorted route
    # has different build, lookup and comparison costs.
    if not plan.hashed() or plan.probe_scan != Int(plan.flipped):
        return (String(), String())
    var build = row_scan_frame(region, plan.build_scan)
    var probe = row_scan_frame(region, plan.probe_scan)
    if not _native_key(build.column(plan.build_keys[0])) or not _native_key(
        probe.column(plan.probe_keys[0])
    ):
        return (String(), String())
    var selectivity = _sample_kept(
        build.column(plan.build_keys[0]), probe.column(plan.probe_keys[0]), plan
    )
    if not selectivity:
        return (String(), String())
    var bk = gather_layout(build, [plan.build_keys[0].copy()])
    var pk = gather_layout(probe, [plan.probe_keys[0].copy()])
    var out = gather_layout(probe, probe.columns())
    if not bk[0] or not pk[0] or not out[0]:
        return (String(), String())
    var right = probe.height() if plan.flipped else build.height()
    var key = semijoin_key(plan) + ":right_rows=" + String(right) + selectivity
    return (
        key + ":build" + bk[0] + ":probe" + pk[0] + ":payload" + out[0],
        key + ":build" + bk[1] + ":probe" + pk[1] + ":payload" + out[1],
    )


def _sorted_membership(
    probe: DataFrame,
    build: DataFrame,
    plan: SemiJoinPlan,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> List[UInt32]:
    comptime if not METAL_TARGET:
        raise Error("Metal membership requires an Apple compilation target")
    else:
        var ctx = scope.context()
        var started = Int(perf_counter_ns())
        var p = probe.height()
        var b = build.height()
        var fields = len(plan.probe_keys)
        var planes = checked_mul(2, fields)
        var capacity = ticket_capacity(b, b)
        # A pair of dictionary-backed columns needs a complete translation
        # table. For plain text, intern only the build and look up each
        # probe window independently in that fixed domain.
        var labels = List[Optional[_JoinLabels]]()
        var complete = False
        for k in range(fields):
            if plan.dtypes[k] == DataType.STRING:
                if needs_join_labels(
                    probe.column(plan.probe_keys[k])
                ) or needs_join_labels(build.column(plan.build_keys[k])):
                    labels.append(Optional(_JoinLabels()))
                    continue
                complete = True
            labels.append(None)
        var limit = scope.info()[2]
        var width = p
        if not complete:
            width = min(p, 262144)
            if limit >= 0:
                # Each field needs two code planes and at most eight
                # native bytes plus a sliced bitmap. Include both ticket
                # buffers on the build and flags, scan and output tickets
                # on the probe. The remaining words cover control and LUT.
                var row_bytes = checked_mul(26, fields)
                var fixed_bytes = checked_add(25, checked_mul(row_bytes + 8, b))
                var probe_bytes = row_bytes + 12
                _ = scope.check(checked_add(fixed_bytes, probe_bytes))
                width = min(width, (limit - fixed_bytes) // probe_bytes)
        var mapped = zero_copy and limit < 0
        # Reserve both code arrays, two build ticket buffers, one flag per
        # probe, two control words and the dummy bitmap before any dispatch.
        var codes = checked_mul(checked_mul(planes, checked_add(width, b)), 8)
        var scratch = checked_add(
            checked_mul(8, capacity), checked_mul(4, width)
        )
        var fixed = _NativeReservation(
            scope, checked_add(checked_add(codes, scratch), 9)
        )
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var inputs = JoinInputs()
        for k in range(fields):
            var left = probe.column(plan.probe_keys[k]).slice(0, width)
            var right = build.column(plan.build_keys[k])
            if labels[k]:
                ref domain = labels[k].value()
                right = domain.encode(right)
                left = domain.encode(left, probe_only=True)
            inputs.bind_pair(
                left,
                right,
                k,
                scope,
                mapped,
                empty,
            )
        var words = max(1, len(inputs.lut))
        var mapping = _NativeReservation(scope, checked_mul(words, 8))
        var lut = ctx.enqueue_create_buffer[DType.uint64](words)
        var probe_codes = ctx.enqueue_create_buffer[DType.uint64](
            planes * width
        )
        var build_codes = ctx.enqueue_create_buffer[DType.uint64](planes * b)
        var first = ctx.enqueue_create_buffer[DType.uint32](capacity)
        var second = ctx.enqueue_create_buffer[DType.uint32](capacity)
        var flags = ctx.enqueue_create_buffer[DType.uint32](width)
        var control = ctx.enqueue_create_buffer[DType.uint32](2)
        var status = List[UInt32](length=2, fill=UInt32.max)
        var tickets = List[UInt32]()
        try:
            ctx.enqueue_memset(control, UInt32(0))
            if inputs.lut:
                scope.enqueue_upload(ctx, lut, inputs.lut.unsafe_ptr())
            timings.upload_ns = Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            _encode_join_windows(
                ctx,
                scope,
                inputs.windows,
                lut,
                probe_codes,
                build_codes,
                control,
                width,
                b,
            )
            var order = sort_tickets(
                ctx, scope, build_codes, b, planes, b, first, second
            )
            var submitted = 0
            for base in range(0, p, width):
                var n = min(width, p - base)
                if base:
                    # The previous compaction synchronized the queue. Its
                    # native owners can now be released, including the build.
                    timings.kernel_ns += Int(perf_counter_ns()) - started
                    started = Int(perf_counter_ns())
                    inputs = JoinInputs()
                    for k in range(fields):
                        var part = probe.column(plan.probe_keys[k]).slice(
                            base, n
                        )
                        if labels[k]:
                            part = (
                                labels[k].value().encode(part, probe_only=True)
                            )
                        inputs._bind(
                            part,
                            k,
                            False,
                            0,
                            scope,
                            mapped,
                            empty,
                        )
                    timings.upload_ns += Int(perf_counter_ns()) - started
                    started = Int(perf_counter_ns())
                    _encode_join_windows(
                        ctx,
                        scope,
                        inputs.windows,
                        lut,
                        probe_codes,
                        build_codes,
                        control,
                        n,
                        b,
                    )
                var blocks = (n + 255) // 256
                ctx.enqueue_function[probe_sorted_membership](
                    probe_codes,
                    build_codes,
                    order,
                    UInt32(n),
                    UInt32(b),
                    UInt32(fields),
                    UInt32(plan.anti),
                    flags,
                    control,
                    grid_dim=blocks,
                    block_dim=256,
                )
                scope.record_launches()
                submitted += blocks
                scope.enqueue_download(ctx, control, status.unsafe_ptr())
                var local = compact_row_flags(ctx, scope, flags, n)
                if status[1] != UInt32(submitted):
                    raise Error("Metal tuple membership did not complete")
                if status[0]:
                    raise data_fault(
                        "invalid dictionary code in Metal membership join"
                    )
                if not base:
                    tickets = local^
                else:
                    for ticket in local:
                        tickets.append(UInt32(base) + ticket)
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                inputs^,
                empty^,
                lut^,
                probe_codes^,
                build_codes^,
                first^,
                second^,
                flags^,
                control^,
                status^,
                mapping^,
                fixed^,
            )
            raise error^
        _ = (
            inputs^,
            empty^,
            lut^,
            probe_codes^,
            build_codes^,
            first^,
            second^,
            flags^,
            control^,
            mapping^,
            fixed^,
        )
        timings.kernel_ns += Int(perf_counter_ns()) - started
        return tickets^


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
        var build = row_scan_frame(region, plan.build_scan)
        var probe = row_scan_frame(region, plan.probe_scan)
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
        if not plan.hashed():
            var selected = _sorted_membership(
                probe, build, plan, scope, zero_copy, timings
            )
            started = Int(perf_counter_ns())
            var answer = gather_row_tickets(probe, selected, ordered=True)
            timings.finish_ns = Int(perf_counter_ns()) - started
            scope.mark_success()
            return (answer^, timings^)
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
            plan.probe_keys[0],
            scope,
            zero_copy,
            empty,
            owners,
            coalesce=True,
        )
        var right = numeric_views(
            build,
            plan.build_keys[0],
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
