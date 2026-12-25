"""Bounded repeat_by with Metal expansion of nullable integer children."""
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import Column, DataFrame, DataType, LazyFrame, ListColumn, Series
from dataframe.expr import COL, LIT_INT, REPEAT_BY, literal_int128
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.repeat_values import expand_repeated
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


comptime MAX_REPEAT = 1_048_576


@fieldwise_init
struct RepeatPlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var ends: List[Int64]
    var bits: List[UInt8]
    var total: Int
    var literal: Bool


def plan_repeat(region: LazyFrame) raises -> Optional[RepeatPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return None
    ref expression = nodes[1].exprs[0]
    ref tree = expression._nodes
    if (
        len(tree) != 3
        or tree[0].op != COL
        or tree[1].op not in [COL, LIT_INT]
        or tree[2].op != REPEAT_BY
        or tree[2].left != 0
        or tree[2].right != 1
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() > MAX_REPEAT or tree[0].text not in frame.columns():
        return None
    var source = frame.column(tree[0].text)
    if (
        source.dtype() not in [DataType.INT32, DataType.INT64]
        or source.is_chunked()
        or (len(source) and not _physical_predicate_buffers(source))
    ):
        return None
    var literal = tree[1].op == LIT_INT
    var times = 0
    var counts = source.copy()
    if literal:
        var n = literal_int128(tree[1])
        if n < 0 or n > Int128(MAX_REPEAT):
            return None
        times = Int(n)
    else:
        if tree[1].text not in frame.columns():
            return None
        counts = frame.column(tree[1].text)
        if counts.dtype() != DataType.INT32 or counts.is_chunked():
            return None
    var total = 0
    var ends = List[Int64](capacity=frame.height() + 1)
    ends.append(0)
    var bits = List[UInt8]()
    if not literal and counts.null_count():
        bits = List[UInt8](length=(frame.height() + 7) // 8, fill=0)
    for row in range(frame.height()):
        if not literal:
            var value = counts.get(row)
            if value.is_null():
                ends.append(Int64(total))
                continue
            times = Int(value.int32())
            if bits:
                bits[row // 8] |= UInt8(1) << UInt8(row % 8)
        # Decline invalid inputs before submission so CPU reports the first
        # negative count, with the same exception and source row as usual.
        if times < 0 or times > MAX_REPEAT - total:
            return None
        total += times
        ends.append(Int64(total))
    return RepeatPlan(
        tree[0].text.copy(),
        expression._name.copy(),
        source.dtype(),
        ends^,
        bits^,
        total,
        literal,
    )


def _repeat_children[
    V: DType
](
    scope: Scope, source: Series, plan: RepeatPlan, mut times: HandoffTimings
) raises -> Series:
    if not plan.total:
        return Series("item", Column[Scalar[V]](List[Scalar[V]]()))
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var footprint = len(plan.ends) * 8 + 1
    var table = _NativeReservation(scope, footprint, owned=footprint)
    var input = _place[V](scope, source, scope.info()[2] < 0)
    var validity = input.validity()
    var bits = validity.take() if validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var ends = ctx.enqueue_create_buffer[DType.int64](len(plan.ends))
    var info = scope.info()
    comptime bytes = size_of[Scalar[V]]() + 1
    comptime per_row = 2 * bytes + 2
    var rows = min(plan.total, 65536)
    if info[2] >= 0:
        _ = scope.check(per_row)
        rows = min(rows, (info[2] - info[0]) // per_row)
    var reservation = _NativeReservation(
        scope, rows * per_row, owned=rows * bytes, staging=rows * (bytes + 2)
    )
    var values = ctx.enqueue_create_buffer[V](rows)
    var flags = ctx.enqueue_create_buffer[DType.uint8](rows)
    var child = List[Scalar[V]](length=plan.total, fill=0)
    var present = List[Bool](capacity=plan.total)
    var valid = List[UInt8](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        scope.enqueue_upload(ctx, ends, plan.ends.unsafe_ptr())
        for first in range(0, plan.total, rows):
            var count = min(rows, plan.total - first)
            ctx.enqueue_function[expand_repeated[V]](
                input.values(),
                UInt32(input.value_offset),
                bits,
                UInt32(input.validity_bit_offset),
                UInt32(input.has_validity()),
                ends,
                UInt32(len(source)),
                UInt32(first),
                UInt32(count),
                values,
                flags,
                grid_dim=(count + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            ctx.enqueue_copy(
                child.unsafe_ptr().unsafe_offset(first),
                values.create_sub_buffer[V](0, count),
            )
            ctx.enqueue_copy(
                valid.unsafe_ptr(),
                flags.create_sub_buffer[DType.uint8](0, count),
            )
            scope.synchronize()
            scope.record_download(count * bytes)
            for i in range(count):
                present.append(valid[i] != 0)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            bits^,
            ends^,
            table^,
            reservation^,
            values^,
            flags^,
            child^,
            valid^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    _ = (input^, bits^, ends^, table^, reservation^, values^, flags^, valid^)
    return Series("item", Column[Scalar[V]](child^, present))


def execute_repeat(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("repeat_by requires Metal")
    else:
        var offered = plan_repeat(region)
        if not offered:
            raise Error("Unsupported Metal repeat_by input or count")
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var child: Series
        if plan.dtype == DataType.INT32:
            child = _repeat_children[DType.int32](scope, source, plan, times)
        else:
            child = _repeat_children[DType.int64](scope, source, plan, times)
        var name = plan.output.copy()
        var ends = List[Int64]()
        var bits = List[UInt8]()
        swap(ends, plan.ends)
        swap(bits, plan.bits)
        var output = Series(name, ListColumn(ends^, child^, bits^))
        scope.mark_success()
        return (DataFrame([output^]), times^)
