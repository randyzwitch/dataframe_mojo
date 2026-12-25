"""Materialize a two-column Float32 arctan2 expression on Metal."""
from std.ffi import external_call
from std.memory import bitcast
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, ARCTAN2
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.angles import angles
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


def plan_angles(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return False
    ref tree = nodes[1].exprs[0]._nodes
    if (
        len(tree) != 3
        or tree[2].op != ARCTAN2
        or tree[2].left != 0
        or tree[2].right != 1
        or tree[0].op != COL
        or tree[1].op != COL
    ):
        return False
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return False
    for i in range(2):
        if tree[i].text not in frame.columns():
            return False
        var s = frame.column(tree[i].text)
        if (
            s.dtype() != DataType.FLOAT32
            or s.is_chunked()
            or not _native_input[DType.float32](s)
        ):
            return False
    return True


def execute_angles(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("arctan2 requires Metal")
    else:
        if not plan_angles(region):
            raise Error("Unsupported Metal arctan2")
        var frame = row_scan_frame(region, 0)
        ref expr = region._plan._nodes[1].exprs[0]
        var times = HandoffTimings()
        var rows = frame.height()
        if not rows:
            return (
                DataFrame([Series(expr._name, Column[Float32]([]))]),
                times^,
            )
        var ys = frame.column(expr._nodes[0].text)
        var xs = frame.column(expr._nodes[1].text)
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var y = _place[DType.float32](scope, ys, zero_copy)
        var x = _place[DType.float32](scope, xs, zero_copy)
        var yb = y.validity()
        var xb = x.validity()
        var dummy = _NativeReservation(scope, 1)
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var ybits = yb.take() if yb else empty.copy()
        var xbits = xb.take() if xb else empty.copy()
        times.upload_ns = Int(perf_counter_ns()) - started
        var memory = scope.info()
        var tile = min(65536, rows)
        if memory[2] >= 0:
            _ = scope.check(8)
            tile = max(1, min(tile, (memory[2] - memory[0]) // 8))
        var values = List[Float32](length=rows, fill=0)
        var valid = List[Bool](length=rows, fill=False)
        for first in range(0, rows, tile):
            var n = min(tile, rows - first)
            var reserved = _NativeReservation(
                scope, 8 * n, owned=4 * n, staging=4 * n
            )
            var out = ctx.enqueue_create_buffer[DType.uint32](n)
            var bits = List[UInt32](length=n, fill=0)
            started = Int(perf_counter_ns())
            try:
                ctx.enqueue_function[angles](
                    y.values(),
                    x.values(),
                    ybits,
                    xbits,
                    UInt64(y.value_offset),
                    UInt64(x.value_offset),
                    UInt64(y.validity_bit_offset),
                    UInt64(x.validity_bit_offset),
                    UInt32(y.has_validity()),
                    UInt32(x.has_validity()),
                    UInt32(first),
                    UInt32(n),
                    out,
                    grid_dim=(n + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
                scope.enqueue_download(ctx, out, bits.unsafe_ptr())
                scope.synchronize()
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (
                    out^,
                    reserved^,
                    bits^,
                    empty^,
                    dummy^,
                    x^,
                    y^,
                    xbits^,
                    ybits^,
                )
                raise error^
            times.kernel_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            for i in range(n):
                var row = first + i
                var word = bits[i]
                if word == 0xFFFF_FFFF:
                    continue
                valid[row] = True
                if word == 0x7FFF_FFFF:
                    values[row] = external_call["atan2f", Float32](
                        ys._data[Column[Float32]]._get(row),
                        xs._data[Column[Float32]]._get(row),
                    )
                else:
                    values[row] = bitcast[DType.float32](word)
            _ = (reserved^, out^, bits^)
            times.finish_ns += Int(perf_counter_ns()) - started
        _ = (empty^, dummy^, x^, y^, xbits^, ybits^)
        scope.mark_success()
        return (
            DataFrame([Series(expr._name, Column[Float32](values^, valid))]),
            times^,
        )
