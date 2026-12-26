"""Materialize one bit count on a native signed or unsigned integer column."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.column import _copy_validity
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.expr import COL
from .accelerator.gpu.integer_bits import count_bits, COUNTS
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .row_selection_layout import row_scan_frame

comptime WIDTHS: Array[DType, 8] = [
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
]


@fieldwise_init
struct CountPlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var op: Int


def plan_bit_counts(region: LazyFrame) raises -> Optional[CountPlan]:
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
    ref expr = nodes[1].exprs[0]
    if (
        len(expr._nodes) != 2
        or expr._nodes[0].op != COL
        or expr._nodes[1].left != 0
    ):
        return None
    var op = expr._nodes[1].op
    if op not in materialize[COUNTS]():
        return None
    ref name = expr._nodes[0].text
    var frame = row_scan_frame(region, 0)
    if name not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    comptime for j in range(len(WIDTHS)):
        comptime D = WIDTHS[j]
        if dtype == DataType.of(D):
            for chunk in source.chunks():
                if not len(chunk):
                    continue
                if not chunk._data.isa[Column[Scalar[D]]]():
                    return None
                ref c = chunk._data[Column[Scalar[D]]]
                if c._data.repeats() or c._bits.repeats():
                    return None
            return CountPlan(name.copy(), expr._name.copy(), dtype, op)
    return None


def _counts[
    D: DType
](
    scope: Scope,
    part: Series,
    plan: CountPlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var rows = len(part)
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var bytes = checked_mul(rows, 4)
    var reservation = _NativeReservation(
        scope, 2 * bytes, owned=bytes, staging=bytes
    )
    var input = _place[D](scope, part, zero_copy)
    var output = ctx.enqueue_create_buffer[DType.uint32](rows)
    var counts = List[UInt32](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[count_bits[D]](
            input.values().create_sub_buffer[D](input.value_offset, rows),
            UInt32(rows),
            Int32(plan.op),
            output,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, counts.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (reservation^, input^, output^, counts^)
        raise error^
    _ = (reservation^, input^, output^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    ref c = part._data[Column[Scalar[D]]]
    var bits = _copy_validity(c._bits[], c._offset, rows)
    var result = Series(plan.output, Column[UInt32](values=counts^, bits=bits^))
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_bit_counts(
    region: LazyFrame, plan: CountPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Bit counts require Metal")
    else:
        var source = row_scan_frame(region, 0).column(plan.source)
        if not len(source):
            return (
                DataFrame([Series.full_null(plan.output, DataType.UINT32, 0)]),
                HandoffTimings(),
            )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var parts = List[Series]()
        comptime for j in range(len(WIDTHS)):
            comptime D = WIDTHS[j]
            if plan.dtype == DataType.of(D):
                for part in source.chunks():
                    if len(part):
                        parts.append(
                            _counts[D](scope, part, plan, zero_copy, times)
                        )
        var result = DataFrame([Series._from_chunks(parts)])
        scope.mark_success()
        return (result^, times^)
