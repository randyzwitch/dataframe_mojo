"""Ungrouped Int32 interpolation from a pair of device validity scans."""
from max.gpu.host import DeviceBuffer
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, INTERPOLATE
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.kernels.binary import _validity_bytes
from dataframe.window import _rounded_product
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.row_rolling import ROW_BLOCK
from .accelerator.gpu.cumulative_extrema import load_valid_positions
from .accelerator.gpu.interpolation import nearest_positions
from .row_rolling_plan import _native_input
from .row_rolling_reduce import _level_sizes, _scan_levels
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct InterpolationPlan(Copyable, Movable):
    var source: String
    var output: String
    var nearest: Bool


def plan_interpolation(region: LazyFrame) raises -> Optional[InterpolationPlan]:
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
        len(tree) != 2
        or tree[0].op != COL
        or tree[1].op != INTERPOLATE
        or tree[1].left != 0
        or tree[1].right >= 0
        or tree[1].text not in ["linear", "nearest"]
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref name = tree[0].text
    if frame.height() >= Int(Int32.max) or name not in frame.columns():
        return None
    var source = frame.column(name)
    if source.dtype() != DataType.INT32 or not _native_input[DType.int32](
        source
    ):
        return None
    return InterpolationPlan(
        name.copy(), expression._name.copy(), tree[1].text == "nearest"
    )


def _finish[
    D: DType
](
    source: Series,
    name: String,
    forward: List[UInt32],
    backward: List[UInt32],
) raises -> Series:
    # Metal has no Float64 arithmetic. Keep the source payload on the host
    # and reuse the CPU's separate multiply and add, with no gap search here.
    var flat = source.rechunk()
    ref column = flat._data[Column[Int32]]
    var n = len(source)
    var valid = List[Bool](length=n, fill=False)
    var result = List[Scalar[D]](length=n, fill=0)
    for i in range(n):
        var left = Int(forward[i]) - 1
        if left < 0:
            continue
        comptime if D == DType.int32:
            # The device already selected the nearest non-null row.
            result[i] = column._get(left).cast[D]()
        else:
            var reverse = Int(backward[n - 1 - i])
            if not reverse:
                continue
            var right = n - reverse
            var low = Float64(column._get(left))
            if left == right:
                result[i] = low.cast[D]()
            else:
                var slope = (Float64(column._get(right)) - low) / Float64(
                    right - left
                )
                result[i] = (
                    low + _rounded_product(Float64(i - left), slope)
                ).cast[D]()
        valid[i] = True
    return Series(name, Column[Scalar[D]](result^, valid))


def _interpolate(
    scope: Scope,
    source: Series,
    plan: InterpolationPlan,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var n = len(source)
    var sizes, words = _level_sizes(n)
    var count = (n + 7) // 8
    # Both inclusive scans retain their row positions, but only the live
    # scan needs tile totals. All launches use one ordered device queue.
    var owned = checked_add(count, checked_mul(checked_add(n, words), 4))
    var staging = checked_add(count, checked_mul(n, 4 if plan.nearest else 8))
    if source.is_chunked():
        staging = checked_add(staging, checked_add(checked_mul(n, 4), count))
    var reservation = _NativeReservation(
        scope, checked_add(owned, staging), owned=owned, staging=staging
    )
    var ctx = scope.context()
    var bitmap = _validity_bytes(source, n)
    var bits = ctx.enqueue_create_buffer[DType.uint8](count)
    var left = ctx.enqueue_create_buffer[DType.uint32](n)
    var right = ctx.enqueue_create_buffer[DType.uint32](n)
    var levels = List[DeviceBuffer[DType.uint32]]()
    levels.append(left.copy())
    for i in range(1, len(sizes)):
        levels.append(ctx.enqueue_create_buffer[DType.uint32](sizes[i]))
    var forward = List[UInt32](unsafe_uninit_length=n)
    var backward = List[UInt32](unsafe_uninit_length=0 if plan.nearest else n)
    try:
        scope.enqueue_upload(ctx, bits, bitmap.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for direction in range(2):
            if direction:
                levels[0] = right.copy()
            ctx.enqueue_function[load_valid_positions](
                bits,
                levels[0],
                UInt32(n),
                UInt32(direction),
                grid_dim=sizes[1],
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
            _scan_levels[DType.uint32](scope, levels, sizes, False)
        if plan.nearest:
            ctx.enqueue_function[nearest_positions](
                left,
                right,
                UInt32(n),
                grid_dim=sizes[1],
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
        else:
            scope.enqueue_download(ctx, right, backward.unsafe_ptr())
        scope.enqueue_download(ctx, left, forward.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            bitmap^,
            bits^,
            levels^,
            left^,
            right^,
            forward^,
            backward^,
            reservation^,
        )
        raise error^
    _ = (bitmap^, bits^, levels^, left^, right^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var result: Series
    if plan.nearest:
        result = _finish[DType.int32](source, plan.output, forward, backward)
    else:
        result = _finish[DType.float64](source, plan.output, forward, backward)
    _ = (forward^, backward^, reservation^)
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_interpolation(
    region: LazyFrame, plan: InterpolationPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal interpolation requires an Apple compilation target")
    else:
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        var times = HandoffTimings()
        if not len(source):
            var dtype = DataType.INT32 if plan.nearest else DataType.FLOAT64
            return (
                DataFrame([Series.full_null(plan.output, dtype, 0)]),
                times^,
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var result = _interpolate(scope, source, plan, times)
        scope.mark_success()
        return (DataFrame([result^]), times^)
