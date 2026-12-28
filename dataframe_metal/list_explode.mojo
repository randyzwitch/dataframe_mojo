"""Direct bounded Metal explode of one List or Array column."""
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    ListColumn,
    Series,
    col,
    lit,
)
from dataframe.expr import COL, EXPR_EXPLODE
from dataframe.lazy import SCAN_FRAME, SELECT, FILTER, EXPLODE
from dataframe.planning.properties import _same_expr
from .accelerator.gpu.equijoin import JOIN_SCAN_BLOCK
from .accelerator.gpu.gather_values import gather_values
from .accelerator.gpu.list_explode import explode_spans, explode_tickets
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .equijoin import _scan_join_output
from .row_filter_plan import _physical_predicate_buffers
from .row_selection import gather_row_tickets
from .row_selection_layout import row_scan_frame, gather_supported


# The output is bounded by the physical child span plus one placeholder
# per parent. Both bounds also keep ticket arithmetic inside UInt32.
comptime _MAX_SPAN = 1_048_576


@fieldwise_init
struct ListExplodePlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var flags: UInt32
    var rows: Int
    var first: Int
    var children: Int
    var payload: List[String]
    var position: Int


def _frame_flags(
    region: LazyFrame, name: String, dtype: DataType
) raises -> Int:
    # LazyFrame.explode lowers nondefault options into a filter directly
    # below EXPLODE. Fuse only those exact predicates into the span counts.
    if len(region._plan._nodes) == 2:
        return 3
    ref predicate_node = region._plan._nodes[1]
    if (
        predicate_node.kind != FILTER
        or predicate_node.left != 0
        or len(predicate_node.exprs) != 1
    ):
        return -1
    var source = col(name)
    if _same_expr(predicate_node.exprs[0], source.is_not_null()):
        return 1
    var count = source.arr().len() if dtype.is_array() else source.list().len()
    var nonempty = count > lit(0)
    if _same_expr(predicate_node.exprs[0], nonempty):
        return 0
    if _same_expr(predicate_node.exprs[0], source.is_null() | nonempty):
        return 2
    return -1


def plan_list_explode(region: LazyFrame) raises -> Optional[ListExplodePlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) not in [2, 3]
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[len(nodes) - 1]
    if root.left != len(nodes) - 2 or root.right >= 0:
        return None
    var name = String()
    var output = String()
    var flags = 3
    if root.kind == EXPLODE and len(root.names) == 1:
        name = root.names[0].copy()
        output = name.copy()
    elif len(nodes) == 2 and root.kind == SELECT and len(root.exprs) == 1:
        ref expr = root.exprs[0]
        # The list and array namespaces both lower directly to EXPR_EXPLODE.
        if (
            len(expr._nodes) != 2
            or expr._nodes[0].op != COL
            or expr._nodes[1].op != EXPR_EXPLODE
            or expr._nodes[1].left != 0
            or expr._nodes[1].right >= 0
            or expr._nodes[1].integer < 0
            or expr._nodes[1].integer > 3
        ):
            return None
        name = expr._nodes[0].text.copy()
        output = expr._name.copy()
        flags = Int(expr._nodes[1].integer)
    else:
        return None
    var frame = row_scan_frame(region, 0)
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    if (
        not source.dtype().is_list_like()
        or source.is_chunked()
        or len(source) > _MAX_SPAN
        or not source._data.isa[ListColumn]()
    ):
        return None
    var payload = List[String]()
    var position = -1
    if root.kind == EXPLODE:
        flags = _frame_flags(region, name, source.dtype())
        if flags < 0:
            return None
        position = frame._index(name)
        for other in frame.columns():
            if other != name:
                payload.append(other.copy())
        if not gather_supported(frame, payload):
            return None
    ref lists = source._data[ListColumn]
    if lists._offsets.repeats() or lists._bits.repeats():
        return None
    var first = lists._start(0)
    var count = lists._start(len(lists)) - first
    if count > _MAX_SPAN:
        return None
    var child = lists.child()
    var dtype = source.dtype().inner()
    if (
        dtype not in [DataType.INT32, DataType.INT64, DataType.FLOAT32]
        or child.dtype() != dtype
    ):
        return None
    if count:
        for part in child.slice(first, count).chunks():
            if len(part) and not _physical_predicate_buffers(part):
                return None
    return ListExplodePlan(
        name^,
        output^,
        dtype,
        UInt32(flags),
        len(source),
        first,
        count,
        payload^,
        position,
    )


def _explode[
    V: DType
](
    scope: Scope,
    lists: ListColumn,
    plan: ListExplodePlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
    mut parents: List[UInt32],
) raises -> Series:
    var started = Int(perf_counter_ns())
    var rows = plan.rows
    var ctx = scope.context()
    var nullable = len(lists._bits[]) != 0
    var bit = lists._offset % 8
    var bitmap = (bit + rows + 7) // 8 if nullable else 1
    var owned = (rows + 1) * 8 + bitmap + rows * 8 + 4
    var reservation = _NativeReservation(scope, owned, owned=owned)
    var child = lists.child().slice(plan.first, plan.children)
    # The gather requires a bound values buffer even if all tickets are null.
    if not plan.children:
        child = Series("item", Column[Scalar[V]]([Scalar[V](0)]))
    var input = _place[V](scope, child, zero_copy)
    var offsets = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var bits = ctx.enqueue_create_buffer[DType.uint8](bitmap)
    var starts = ctx.enqueue_create_buffer[DType.uint32](rows)
    var ends = ctx.enqueue_create_buffer[DType.uint32](rows)
    var fault = ctx.enqueue_create_buffer[DType.uint32](1)
    var total = 0
    try:
        scope.enqueue_upload(
            ctx,
            offsets,
            lists._offsets[].span().unsafe_ptr().unsafe_offset(lists._offset),
        )
        if nullable:
            scope.enqueue_upload(
                ctx,
                bits,
                lists._bits[]
                .span()
                .unsafe_ptr()
                .unsafe_offset(lists._offset // 8),
            )
        ctx.enqueue_memset(fault, UInt32(0))
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[explode_spans](
            offsets,
            bits,
            UInt32(bit),
            UInt32(nullable),
            UInt32(rows),
            UInt32(plan.children),
            plan.flags,
            starts,
            ends,
            grid_dim=(rows + JOIN_SCAN_BLOCK - 1) // JOIN_SCAN_BLOCK,
            block_dim=JOIN_SCAN_BLOCK,
        )
        scope.record_launches(1)
        # A parent describes a contiguous range, exactly the checked scan
        # contract used for join ranges. Only its scalar total comes back.
        total = _scan_join_output(
            ctx, scope, starts, ends, fault, rows, plan.children + 1, False
        )
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            child^,
            offsets^,
            bits^,
            starts^,
            ends^,
            fault^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    if total > plan.children + rows:
        raise Error("Invalid Metal explode size")
    if not total:
        return Series(plan.output.copy(), Column[Scalar[V]](List[Scalar[V]]()))

    started = Int(perf_counter_ns())
    var bytes = total * (size_of[Scalar[V]]() + 1)
    var packed = (total + 7) // 8
    var device = 4 * total + packed + bytes + Int(not input.has_validity())
    var staging = bytes + total + packed
    if plan.payload:
        device += 4 * total
        staging += 4 * total
    var output_reservation = _NativeReservation(
        scope, device + staging, owned=device, staging=staging
    )
    var tickets = ctx.enqueue_create_buffer[DType.uint32](total)
    var ticket_bits = ctx.enqueue_create_buffer[DType.uint8](packed)
    # Without payloads the completed scan fault word is an unused binding.
    var parent_rows = fault.copy()
    if plan.payload:
        parent_rows = ctx.enqueue_create_buffer[DType.uint32](total)
        parents = List[UInt32](length=total, fill=0)
    var output = ctx.enqueue_create_buffer[V](total)
    var output_bits = ctx.enqueue_create_buffer[DType.uint8](total)
    var validity = input.validity()
    var child_bits = validity.take() if validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var values = List[Scalar[V]](length=total, fill=0)
    var valid = List[UInt8](length=total, fill=0)
    try:
        ctx.enqueue_function[explode_tickets](
            starts,
            ends,
            UInt32(rows),
            UInt32(plan.children),
            UInt32(total),
            tickets,
            ticket_bits,
            parent_rows,
            UInt32(Bool(plan.payload)),
            grid_dim=(packed + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_function[gather_values[V, DType.uint32]](
            input.values(),
            UInt32(input.value_offset),
            child_bits,
            UInt32(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(plan.children),
            tickets,
            UInt32(0),
            ticket_bits,
            UInt32(0),
            UInt32(1),
            UInt32(total),
            output,
            output_bits,
            grid_dim=(total + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        if plan.payload:
            scope.enqueue_download(ctx, parent_rows, parents.unsafe_ptr())
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.enqueue_download(ctx, output_bits, valid.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            child^,
            starts^,
            ends^,
            tickets^,
            ticket_bits^,
            parent_rows^,
            child_bits^,
            output^,
            output_bits^,
            values^,
            valid^,
            reservation^,
            output_reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var present = List[Bool](capacity=total)
    for flag in valid:
        if flag > 1:
            raise Error("Invalid Metal explode ticket")
        present.append(flag != 0)
    var result = Series(
        plan.output.copy(), Column[Scalar[V]](values^, present^)
    )
    _ = (
        input^,
        child^,
        offsets^,
        bits^,
        starts^,
        ends^,
        fault^,
        tickets^,
        ticket_bits^,
        parent_rows^,
        child_bits^,
        output^,
        output_bits^,
        valid^,
        reservation^,
        output_reservation^,
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_list_explode(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal list explode requires an Apple compilation target")
    else:
        var offered = plan_list_explode(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: expected direct list explode"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        ref lists = source._data[ListColumn]
        var times = HandoffTimings()
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        comptime types: Array[DType, 3] = [
            DType.int32,
            DType.int64,
            DType.float32,
        ]
        comptime for i in range(len(types)):
            comptime V = types[i]
            if plan.dtype == DataType.of(V):
                var result: Series
                var parents = List[UInt32]()
                if not plan.rows:
                    result = Series(
                        plan.output.copy(), Column[Scalar[V]](List[Scalar[V]]())
                    )
                else:
                    result = _explode[V](
                        scope, lists, plan, zero_copy, times, parents
                    )
                if plan.payload:
                    started = Int(perf_counter_ns())
                    # Repeated parents are valid gather tickets, but not a
                    # strictly increasing filter selection.
                    var repeated = gather_row_tickets(
                        frame.select(plan.payload), parents, False
                    )
                    var expanded = repeated.insert_column(plan.position, result)
                    times.finish_ns += Int(perf_counter_ns()) - started
                    scope.mark_success()
                    return (expanded^, times^)
                scope.mark_success()
                return (DataFrame([result^]), times^)
        raise Error("Metal unsupported list child dtype")
