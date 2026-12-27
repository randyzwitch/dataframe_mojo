"""Direct Float32 and Int32 is_close with host checks at rounding boundaries."""
from std.math import isnan, isinf
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.boolean import BoolColumn
from dataframe.expr import COL, IS_CLOSE, _bits_float
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.close_columns import close_columns
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_rolling_plan import row_rolling_frame, _native_input


@fieldwise_init
struct ClosePlan(Copyable, Movable):
    var left: String
    var right: String
    var output: String
    var dtype: DataType
    var absolute: Float64
    var relative: Float64
    var nans_equal: Bool


def plan_close(region: LazyFrame) raises -> Optional[ClosePlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[1]
    if root.kind != SELECT or root.left != 0 or len(root.exprs) != 1:
        return None
    ref expr = root.exprs[0]
    ref tree = expr._nodes
    if len(tree) != 3 or tree[0].op != COL or tree[1].op != COL:
        return None
    ref op = tree[2]
    if op.op != IS_CLOSE or op.left != 0 or op.right != 1:
        return None
    var relative = _bits_float(op.text)
    if not (
        op.floating >= 0
        and op.floating <= 3.4e38
        and relative >= 0
        and relative < 1
    ):
        return None
    var frame = row_rolling_frame(region)
    if (
        frame.height() >= Int(Int32.max)
        or tree[0].text not in frame.columns()
        or tree[1].text not in frame.columns()
    ):
        return None
    var x = frame.column(tree[0].text)
    var y = frame.column(tree[1].text)
    if x.dtype() != y.dtype() or x.is_chunked() or y.is_chunked():
        return None
    comptime TYPES: Array[DType, 2] = [DType.float32, DType.int32]
    comptime for i in range(len(TYPES)):
        comptime D = TYPES[i]
        if (
            x.dtype() == DataType.of(D)
            and _native_input[D](x)
            and _native_input[D](y)
        ):
            return ClosePlan(
                tree[0].text.copy(),
                tree[1].text.copy(),
                expr._name.copy(),
                x.dtype(),
                op.floating,
                relative,
                Bool(op.integer),
            )
    return None


def _check_row(a: Float64, b: Float64, plan: ClosePlan) -> Bool:
    if isnan(a) or isnan(b):
        return plan.nans_equal and isnan(a) and isnan(b)
    if a == b:
        return True
    if isinf(a) or isinf(b):
        return False
    return abs(a - b) <= max(plan.absolute, plan.relative * max(abs(a), abs(b)))


def execute_close(
    region: LazyFrame, plan: ClosePlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal is_close requires an Apple compilation target")
    else:
        if plan.dtype == DataType.INT32:
            return _compare[DType.int32](region, plan, zero_copy)
        return _compare[DType.float32](region, plan, zero_copy)


def _compare[
    D: DType
](region: LazyFrame, plan: ClosePlan, zero_copy: Bool) raises -> Tuple[
    DataFrame, HandoffTimings
]:
    var frame = row_rolling_frame(region)
    var rows = frame.height()
    var values = List[Bool](length=rows, fill=False)
    var valid = List[Bool](length=rows, fill=False)
    var times = HandoffTimings()
    if not rows:
        return (
            DataFrame([Series(plan.output, BoolColumn(values, valid))]),
            times^,
        )
    var left_series = frame.column(plan.left)
    var right_series = frame.column(plan.right)
    ref left = left_series._data[Column[Scalar[D]]]
    ref right = right_series._data[Column[Scalar[D]]]
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var x = _place[D](scope, left_series, zero_copy)
    var y = _place[D](scope, right_series, zero_copy)
    var xb = x.validity()
    var yb = y.validity()
    var dummy = _NativeReservation(scope, 1)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var xbits = xb.take() if xb else empty.copy()
    var ybits = yb.take() if yb else empty.copy()
    times.upload_ns = Int(perf_counter_ns()) - started
    var memory = scope.info()
    # One byte per row for the device result and one for staging.
    var tile = min(rows, 65_536)
    if memory[2] >= 0:
        _ = scope.check(2)
        tile = max(1, min(tile, (memory[2] - memory[0]) // 2))
    for first in range(0, rows, tile):
        var size = min(tile, rows - first)
        var bytes = size
        var reservation = _NativeReservation(
            scope, bytes * 2, owned=bytes, staging=bytes
        )
        var output = ctx.enqueue_create_buffer[DType.uint8](size)
        var words = List[UInt8](unsafe_uninit_length=size)
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[close_columns[D]](
                x.values(),
                xbits,
                y.values(),
                ybits,
                UInt64(x.value_offset),
                UInt64(x.validity_bit_offset),
                UInt32(x.has_validity()),
                UInt64(y.value_offset),
                UInt64(y.validity_bit_offset),
                UInt32(y.has_validity()),
                Float32(plan.absolute),
                Float32(plan.relative),
                UInt32(first),
                UInt32(size),
                output,
                grid_dim=(size + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            scope.enqueue_download(ctx, output, words.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                x^,
                y^,
                xb^,
                yb^,
                xbits^,
                ybits^,
                empty^,
                dummy^,
                output^,
                words^,
                reservation^,
            )
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for lane in range(size):
            var code = words[lane]
            var row = first + lane
            valid[row] = code != 2
            if code == 3:
                values[row] = _check_row(
                    Float64(left._get(row)), Float64(right._get(row)), plan
                )
            else:
                values[row] = code == 1
        _ = (output^, words^, reservation^)
        times.finish_ns += Int(perf_counter_ns()) - started
    _ = (x^, y^, xb^, yb^, xbits^, ybits^, empty^, dummy^)
    scope.mark_success()
    return (
        DataFrame([Series(plan.output.copy(), BoolColumn(values, valid))]),
        times^,
    )
