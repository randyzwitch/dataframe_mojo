"""Metal register indices and ranks for Int32 approximate cardinality."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, APPROX_N_UNIQUE
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.kernels.approx_distinct import CardinalitySketch
from .accelerator.gpu.approx_distinct import register_entries
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct SketchPlan(Copyable, Movable):
    var source: String
    var output: String


@no_inline
def plan_approx_distinct(region: LazyFrame) raises -> Optional[SketchPlan]:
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
    ref args = expr._nodes
    if len(args) != 2 or args[1].op != APPROX_N_UNIQUE or args[1].left != 0:
        return None
    if args[0].op != COL:
        return None
    ref name = args[0].text
    var frame = row_scan_frame(region, 0)
    if name not in frame.columns() or frame.height() > 1048576:
        return None
    var source = frame.column(name)
    if source.dtype() != DataType.INT32:
        return None
    comptime D = DType.int32
    for chunk in source.chunks():
        if len(chunk):
            if not chunk._data.isa[Column[Scalar[D]]]():
                return None
            ref c = chunk._data[Column[Scalar[D]]]
            if c._data.repeats() or c._bits.repeats():
                return None
    return SketchPlan(name.copy(), expr._name.copy())


def _reduce(
    scope: Scope,
    source: Series,
    plan: SketchPlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    comptime D = DType.int32
    var ctx = scope.context()
    var sketch = CardinalitySketch()
    for part in source.chunks():
        var rows = len(part)
        if not rows:
            continue
        var started = Int(perf_counter_ns())
        var bytes = checked_mul(rows, 4)
        var input = _place[D](scope, part, zero_copy)
        var reservation = _NativeReservation(
            scope, 2 * bytes + 1, owned=bytes + 1, staging=bytes
        )
        var validity = input.validity()
        var bits = validity.take() if validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
        var output = ctx.enqueue_create_buffer[DType.uint32](rows)
        var values = List[UInt32](length=rows, fill=0)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[register_entries](
                input.values().create_sub_buffer[D](input.value_offset, rows),
                bits,
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(rows),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, values.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (reservation^, input^, bits^, output^, values^)
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for entry in values:
            sketch._set(Int(entry >> 8), UInt8(entry & 255))
        _ = (reservation^, input^, bits^, output^, values^)
        times.finish_ns += Int(perf_counter_ns()) - started
    return Series(plan.output, Column[UInt32]([UInt32(sketch.estimate())]))


def execute_approx_distinct(
    region: LazyFrame, plan: SketchPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Approximate distinct counts require Metal")
    else:
        var source = row_scan_frame(region, 0).column(plan.source)
        if not len(source):
            return (
                DataFrame([Series(plan.output, Column[UInt32]([0]))]),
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
        var reduced = _reduce(scope, source, plan, zero_copy, times)
        scope.mark_success()
        return (DataFrame([reduced^]), times^)
