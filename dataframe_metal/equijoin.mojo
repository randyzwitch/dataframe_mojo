"""Materialized integer, floating-point and coded-string equality joins on Metal."""

from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from dataframe import DataFrame, LazyFrame, Series
from dataframe.kernels.gather import take_parallel
from dataframe.parallel import worker_count
from dataframe.join_type import JOIN_INNER, JOIN_LEFT, JOIN_RIGHT
from dataframe.planning.model import AGG
from dataframe.vector.selection_batches import SelectionBatch, SelectionBatches
from dataframe.joins.validate import check_side_unique, key_columns
from .accelerator.faults import data_fault
from .accelerator.gpu.equijoin import (
    encode_join_field,
    locate_join_ranges,
    emit_join_pairs,
    emit_single_outer_build_tickets,
    insert_unique_join_keys,
    probe_unique_join_keys,
    emit_unique_inner_join_pairs,
    JOIN_CODE_OUT_OF_DOMAIN,
    JOIN_INVALID_RANGE,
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
from .accelerator.gpu.target import METAL_TARGET, MetalContext
from .accelerator.gpu.typed_storage import _NativeReservation
from .equijoin_inputs import JoinInputs, JoinWindow
from .equijoin_plan import EquiJoinPlan, equijoin_key, plan_equijoin
from .row_selection import gather_row_tickets
from .row_selection_layout import row_scan_frame
from .ticket_sort import sort_tickets, ticket_capacity
from .equijoin_cost import equijoin_layout_keys
from .selection_group_plan import SelectionGroupPlan, plan_selection_group
from .selection_group_reduce import (
    execute_selection_group,
    grouped_selection_column_supported,
)


comptime JOIN_PAIRS_PER_THREAD = 4


def _scan_join_output(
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
        ctx.enqueue_function[scan_join_counts](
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
    if status[0] & JOIN_INVALID_RANGE:
        raise Error("Incomplete Metal equijoin range")
    if total[0] >= UInt64(UInt32.max):
        raise data_fault("equijoin output exceeds UInt32 ticket capacity")
    if outer and total[0] < UInt64(probes):
        raise Error("Incomplete outer equijoin tickets")
    return Int(total[0])


def _download_outer_build(
    ctx: MetalContext,
    scope: Scope,
    tickets: DeviceBuffer[DType.uint32],
    probes: Int,
    nbuild: Int,
) raises -> List[UInt32]:
    var bytes = checked_mul(probes, 4)
    var build = List[UInt32](length=probes, fill=UInt32.max - 1)
    try:
        ctx.enqueue_copy(build.unsafe_ptr(), tickets)
        scope.synchronize()
        scope.record_download(bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = build^
        raise error^
    for ticket in build:
        if ticket != UInt32.max and Int(ticket) >= nbuild:
            raise Error("Invalid build equijoin ticket")
    return build^


def _emit_single_outer_build(
    ctx: MetalContext,
    scope: Scope,
    starts: DeviceBuffer[DType.uint32],
    sorted_build: DeviceBuffer[DType.uint32],
    probes: Int,
    nbuild: Int,
) raises -> List[UInt32]:
    var reserved = _NativeReservation(scope, checked_mul(probes, 4))
    var tickets = ctx.enqueue_create_buffer[DType.uint32](probes)
    try:
        # Leave an invalid ticket if any output lane fails to write.
        ctx.enqueue_memset(tickets, UInt32.max - 1)
        ctx.enqueue_function[emit_single_outer_build_tickets](
            starts,
            sorted_build,
            UInt32(probes),
            tickets,
            grid_dim=(probes + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        return _download_outer_build(ctx, scope, tickets, probes, nbuild)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (tickets^, reserved^)
        raise error^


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
) raises -> Tuple[List[UInt32], List[UInt32], Bool]:
    if not total:
        return (List[UInt32](), List[UInt32](), False)
    var bytes = checked_mul(total, 8)
    var reserved = _NativeReservation(scope, bytes)
    var a = ctx.enqueue_create_buffer[DType.uint32](total)
    var b = ctx.enqueue_create_buffer[DType.uint32](total)
    var probe = List[UInt32](length=total, fill=UInt32.max)
    var build = List[UInt32](length=total, fill=UInt32.max)
    try:
        ctx.enqueue_memset(a, UInt32.max)
        if sorted_build:
            var workers = (
                total + JOIN_PAIRS_PER_THREAD - 1
            ) // JOIN_PAIRS_PER_THREAD
            ctx.enqueue_function[emit_join_pairs[JOIN_PAIRS_PER_THREAD]](
                starts,
                ends,
                sorted_build.value(),
                UInt32(probes),
                UInt32(total),
                a,
                b,
                grid_dim=(workers + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[emit_unique_inner_join_pairs](
                starts,
                ends,
                UInt32(probes),
                a,
                b,
                grid_dim=(probes + 255) // 256,
                block_dim=256,
            )
        scope.record_launches(1)
        ctx.enqueue_copy(probe.unsafe_ptr(), a)
        ctx.enqueue_copy(build.unsafe_ptr(), b)
        scope.synchronize()
        scope.record_download(bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (a^, b^, reserved^, probe^, build^)
        raise error^
    _ = (a^, b^, reserved^)
    var last_row = -1
    var last_build = -1
    for pos in range(total):
        var row = Int(probe[pos])
        if row >= probes or row < last_row or (outer and row > last_row + 1):
            raise Error("Invalid preserved equijoin ticket")
        if row != last_row:
            last_row = row
            last_build = -1
        var ticket = Int(build[pos])
        if ticket == Int(UInt32.max):
            if not outer or last_build != -1:
                raise Error("Invalid null equijoin ticket")
        elif ticket >= nbuild or ticket <= last_build:
            raise Error("Invalid build equijoin ticket")
        last_build = ticket
    if outer and last_row != probes - 1:
        raise Error("Incomplete outer equijoin tickets")
    return (probe^, build^, False)


def _encode_join_windows(
    ctx: MetalContext,
    scope: Scope,
    windows: List[JoinWindow],
    lut: DeviceBuffer[DType.uint64],
    probe_codes: DeviceBuffer[DType.uint64],
    build_codes: DeviceBuffer[DType.uint64],
    fault: DeviceBuffer[DType.uint32],
    probes: Int,
    builds: Int,
    *,
    build_only: Bool = False,
) raises:
    for window in windows:
        if build_only and not window.build:
            continue
        ref v = window.view
        var output = build_codes.copy() if window.build else probe_codes.copy()
        ctx.enqueue_function[encode_join_field](
            v.values,
            v.bits,
            lut,
            window.descriptor,
            window.domain,
            window.lookup,
            UInt32(v.rows),
            UInt32(window.base),
            UInt32(builds if window.build else probes),
            UInt32(window.field),
            output,
            fault,
            grid_dim=(v.rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)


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


def _probe_unique_keys(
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
) raises -> Bool:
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
        return False
    var bytes = checked_add(checked_mul(slots, 4), 4)
    var live, _, limit = scope.info()
    if limit >= 0 and bytes > limit - live:
        return False
    var reserved = _NativeReservation(scope, bytes)
    var table = ctx.enqueue_create_buffer[DType.uint32](slots)
    var fallback = ctx.enqueue_create_buffer[DType.uint32](1)
    var status = List[UInt32](length=1, fill=UInt32.max)
    try:
        ctx.enqueue_memset(table, UInt32(0))
        ctx.enqueue_memset(fallback, UInt32(0))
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
                fallback,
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
                fallback,
                UInt32(slots - 1),
                tickets,
                counts,
            )
        ctx.enqueue_copy(status.unsafe_ptr(), fallback)
        scope.synchronize()
        scope.record_download(4)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (table^, fallback^, reserved^, status^)
        raise error^
    _ = (table^, fallback^, reserved^)
    return not status[0]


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
) raises -> Tuple[List[UInt32], List[UInt32], Bool]:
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
                List[UInt32](),
                _emit_single_outer_build(ctx, scope, starts, order, p, b),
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
        )
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (first^, second^, reserved^)
        raise error^


def _pairs(
    probe: DataFrame,
    build: DataFrame,
    probe_keys: List[String],
    build_keys: List[String],
    scope: Scope,
    zero_copy: Bool,
    outer: Bool,
    mut timings: HandoffTimings,
) raises -> Tuple[List[UInt32], List[UInt32], Bool]:
    comptime if not METAL_TARGET:
        raise Error("Metal equijoins require an Apple compilation target")
    else:
        var p = probe.height()
        var b = build.height()
        var fields = len(probe_keys)
        var planes = checked_mul(2, fields)
        var use_hash = (
            fields == 1 and build.column(build_keys[0]).dtype().is_integer()
        )
        var key_count = checked_mul(planes, checked_add(p, b))
        var bytes = checked_add(checked_mul(key_count, 8), checked_mul(p, 8))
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
                zero_copy,
                empty,
            )
        var lut_words = max(1, len(inputs.lut))
        var lut_res = _NativeReservation(scope, checked_mul(lut_words, 8))
        var lut = ctx.enqueue_create_buffer[DType.uint64](lut_words)
        var probe_codes = ctx.enqueue_create_buffer[DType.uint64](planes * p)
        var build_codes = ctx.enqueue_create_buffer[DType.uint64](planes * b)
        var starts = ctx.enqueue_create_buffer[DType.uint32](p)
        var counts = ctx.enqueue_create_buffer[DType.uint32](p)
        var fault = ctx.enqueue_create_buffer[DType.uint32](1)
        timings.upload_ns += Int(perf_counter_ns()) - t
        t = Int(perf_counter_ns())
        var result: Tuple[List[UInt32], List[UInt32], Bool]
        try:
            ctx.enqueue_memset(fault, UInt32(0))
            if inputs.lut:
                ctx.enqueue_copy(lut, inputs.lut.unsafe_ptr())
                scope.record_upload(8 * len(inputs.lut))
            if use_hash and _probe_unique_keys(
                ctx,
                scope,
                inputs.windows,
                build_codes,
                lut,
                empty,
                fault,
                starts,
                counts,
                p,
                b,
            ):
                if outer:
                    result = (
                        List[UInt32](),
                        _download_outer_build(ctx, scope, starts, p, b),
                        True,
                    )
                else:
                    var total = _scan_join_output(
                        ctx, scope, starts, counts, fault, p, b, False
                    )
                    result = _emit(
                        ctx, scope, starts, counts, None, p, b, total, False
                    )
            else:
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
                    starts,
                    counts,
                    fault,
                    p,
                    b,
                    fields,
                    outer,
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
    source: DataFrame, names: List[String], rows: List[UInt32]
) raises -> List[Series]:
    if not names:
        return List[Series]()
    var frame = source.select(names)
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
) raises -> Tuple[List[UInt32], List[UInt32], Bool]:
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
    var a = List[UInt32]()
    var b = List[UInt32]()
    var identity = False
    if left.height() and right.height():
        t = Int(perf_counter_ns())
        _ = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - t
        var pairs: Tuple[List[UInt32], List[UInt32], Bool]
        if flipped:
            pairs = _pairs(
                right,
                left,
                plan.right_keys,
                plan.left_keys,
                scope,
                zero_copy,
                True,
                timings,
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
                timings,
            )
        identity = pairs[2]
        swap(a, pairs[0])
        swap(b, pairs[1])
        if flipped:
            swap(a, b)
    elif outer:
        identity = True
        if flipped:
            a = List[UInt32](length=right.height(), fill=UInt32.max)
        else:
            b = List[UInt32](length=left.height(), fill=UInt32.max)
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
        var pairs = _join_rows(region, plan, left, right, zero_copy, timings)
        ref a = pairs[0]
        ref b = pairs[1]
        var t = Int(perf_counter_ns())
        var columns = left.select(plan.left_output)._columns.copy() if pairs[
            2
        ] and plan.how == JOIN_LEFT else _gather(left, plan.left_output, a)
        var extra = right.select(plan.right_output)._columns.copy() if pairs[
            2
        ] and plan.how == JOIN_RIGHT else _gather(right, plan.right_output, b)
        for i in range(len(extra)):
            columns.append(extra[i].rename(plan.right_names[i]))
        var result = DataFrame(columns^, height=max(len(a), len(b)))
        timings.finish_ns = Int(perf_counter_ns()) - t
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
    var pairs = _join_rows(
        region, planned.join_plan, left, right, zero_copy, timings
    )
    var rows = len(pairs[0])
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
    var a = List[UInt32]()
    var b = List[UInt32]()
    swap(a, pairs[0])
    swap(b, pairs[1])
    batch.rows.append(a^)
    batch.rows.append(b^)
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
