"""Metal tickets and exact host finish for monotonic-coordinate interpolation."""
from max.gpu.host import DeviceBuffer
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, INTERPOLATE_BY
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.kernels.binary import _validity_bytes, validity
from dataframe.window import _as_float, _axis_difference, _rounded_product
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
from .row_rolling_plan import _native_input
from .row_rolling_reduce import _level_sizes, _scan_levels
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct InterpolateByPlan(Copyable, Movable):
    var source: String
    var axis: String
    var output: String
    var axis_dtype: DataType


def plan_interpolate_by(
    region: LazyFrame,
) raises -> Optional[InterpolateByPlan]:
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
    ref tree = expr._nodes
    if (
        len(tree) != 3
        or tree[0].op != COL
        or tree[1].op != COL
        or tree[2].op != INTERPOLATE_BY
        or tree[2].left != 0
        or tree[2].right != 1
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return None
    if (
        tree[0].text not in frame.columns()
        or tree[1].text not in frame.columns()
    ):
        return None
    var source = frame.column(tree[0].text)
    var axis = frame.column(tree[1].text)
    if source.dtype() not in [
        DataType.INT32,
        DataType.INT64,
        DataType.FLOAT32,
        DataType.FLOAT64,
    ]:
        return None
    if axis.dtype() not in [DataType.INT32, DataType.INT64]:
        return None
    if axis.n_chunks() != 1 or axis.null_count() != 0:
        return None
    if axis.dtype() == DataType.INT32:
        if not _native_input[DType.int32](axis):
            return None
        ref values = axis._data[Column[Int32]]
        for i in range(1, len(values)):
            if values._get(i) < values._get(i - 1):
                return None
    else:
        if not _native_input[DType.int64](axis):
            return None
        ref values = axis._data[Column[Int64]]
        for i in range(1, len(values)):
            if values._get(i) < values._get(i - 1):
                return None
    return InterpolateByPlan(
        tree[0].text.copy(),
        tree[1].text.copy(),
        expr._name.copy(),
        axis.dtype(),
    )


def _finish_interpolate_by[
    D: DType
](
    source: Series,
    axis: Column[Scalar[D]],
    output: String,
    forward: List[UInt32],
    backward: List[UInt32],
) raises -> Series:
    var floats = _as_float(source).rechunk()
    ref values = floats._data[Column[Float64]]
    var valid = validity(source)
    var out = List[Float64](length=len(source), fill=0)
    var out_valid = valid.copy()
    var n = len(source)
    for row in range(n):
        if valid[row]:
            out[row] = values._get(row)
            continue
        var left = Int(forward[row]) - 1
        var reverse = Int(backward[n - 1 - row])
        if left < 0 or reverse == 0:
            continue
        var right = n - reverse
        var low = values._get(left)
        var slope = (values._get(right) - low) / _axis_difference[D](
            axis._get(right), axis._get(left)
        )
        var offset = _axis_difference[D](axis._get(row), axis._get(left))
        out[row] = low + _rounded_product(offset, slope)
        out_valid[row] = True
    return Series(output, Column[Float64](out^, out_valid))


def _ticket_scans(
    scope: Scope, source: Series
) raises -> Tuple[List[UInt32], List[UInt32], HandoffTimings]:
    var times = HandoffTimings()
    var n = len(source)
    var sizes, words = _level_sizes(n)
    var count = (n + 7) // 8
    var owned = checked_add(count, checked_mul(checked_add(n, words), 4))
    var staging = checked_add(count, checked_mul(n, 8))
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
    var backward = List[UInt32](unsafe_uninit_length=n)
    var started = Int(perf_counter_ns())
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
        scope.enqueue_download(ctx, left, forward.unsafe_ptr())
        scope.enqueue_download(ctx, right, backward.unsafe_ptr())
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
    times.kernel_ns = Int(perf_counter_ns()) - started
    _ = (bitmap^, bits^, levels^, left^, right^, reservation^)
    return (forward^, backward^, times^)


def execute_interpolate_by(
    region: LazyFrame, plan: InterpolateByPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal interpolate_by requires an Apple compilation target")
    else:
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        var axis = frame.column(plan.axis)
        var times = HandoffTimings()
        if not len(source):
            return (
                DataFrame([Series.full_null(plan.output, DataType.FLOAT64, 0)]),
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
        var forward, backward, scanned = _ticket_scans(scope, source)
        times.upload_ns += scanned.upload_ns
        times.kernel_ns += scanned.kernel_ns
        started = Int(perf_counter_ns())
        var result: Series
        if plan.axis_dtype == DataType.INT32:
            result = _finish_interpolate_by[DType.int32](
                source,
                axis._data[Column[Int32]],
                plan.output,
                forward,
                backward,
            )
        else:
            result = _finish_interpolate_by[DType.int64](
                source,
                axis._data[Column[Int64]],
                plan.output,
                forward,
                backward,
            )
        _ = (forward^, backward^)
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (DataFrame([result^]), times^)
