"""Bounded Int32 rolling covariance and correlation with exact cross products."""
from std.memory import bitcast
from std.math import sqrt
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.row_rolling import rolling_pair_int32
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_pair_plan import plan_row_pair
from .row_rolling_plan import row_rolling_frame


def execute_row_pair(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal rolling pair requires an Apple compilation target")
    else:
        var matched = plan_row_pair(region)
        if not matched:
            raise Error("Unsupported Metal rolling pair shape")
        ref plan = matched.value()
        var frame = row_rolling_frame(region)
        var rows = frame.height()
        var values = List[Float64](length=rows, fill=0)
        var valid = List[Bool](length=rows, fill=False)
        var times = HandoffTimings()
        if not rows:
            return (
                DataFrame(
                    [Series(plan.output, Column[Float64](values^, valid))]
                ),
                times^,
            )
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var x = _place[DType.int32](scope, frame.column(plan.left), zero_copy)
        var y = _place[DType.int32](scope, frame.column(plan.right), zero_copy)
        var xb = x.validity()
        var yb = y.validity()
        var dummy = _NativeReservation(scope, 1)
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var xbits = xb.take() if xb else empty.copy()
        var ybits = yb.take() if yb else empty.copy()
        times.upload_ns = Int(perf_counter_ns()) - started
        var memory = scope.info()
        # Fourteen Int32 words per result row, both device and host staging.
        var tile = min(rows, (1024 * 1024) // 56)
        if memory[2] >= 0:
            _ = scope.check(112)
            tile = max(1, min(tile, (memory[2] - memory[0]) // 112))
        # Carry complete-pair moments across staging tiles.
        var running = List[Int128](length=6, fill=0)
        for first in range(0, rows, tile):
            var size = min(tile, rows - first)
            var bytes = size * 56
            var reservation = _NativeReservation(
                scope, bytes * 2, owned=bytes, staging=bytes
            )
            var output = ctx.enqueue_create_buffer[DType.uint32](size * 14)
            var words = List[UInt32](unsafe_uninit_length=size * 14)
            started = Int(perf_counter_ns())
            try:
                ctx.enqueue_function[rolling_pair_int32](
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
                    UInt32(min(plan.window, max(rows, 1025))),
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
                var at = lane * 14
                var count = Int128(words[at + 10])
                var sx = Int128(
                    bitcast[DType.int64](
                        UInt64(words[at]) | (UInt64(words[at + 1]) << 32)
                    )
                )
                var sy = Int128(
                    bitcast[DType.int64](
                        UInt64(words[at + 2]) | (UInt64(words[at + 3]) << 32)
                    )
                )
                var sxx = (Int128(words[at + 11]) << 64) + Int128(
                    UInt64(words[at + 4]) | (UInt64(words[at + 5]) << 32)
                )
                var syy = (Int128(words[at + 12]) << 64) + Int128(
                    UInt64(words[at + 6]) | (UInt64(words[at + 7]) << 32)
                )
                var cross_high = Int128(bitcast[DType.int32](words[at + 13]))
                var sxy = (cross_high << 64) + Int128(
                    UInt64(words[at + 8]) | (UInt64(words[at + 9]) << 32)
                )
                if plan.window > 1024:
                    running[0] += Int128(bitcast[DType.int32](words[at + 10]))
                    running[1] += sx
                    running[2] += sy
                    running[3] += Int128(bitcast[DType.int64](UInt64(sxx)))
                    running[4] += Int128(bitcast[DType.int64](UInt64(syy)))
                    running[5] += Int128(bitcast[DType.int64](UInt64(sxy)))
                    count = running[0]
                    sx = running[1]
                    sy = running[2]
                    sxx = running[3]
                    syy = running[4]
                    sxy = running[5]
                var acceptable = count >= Int128(plan.needed) and count > 0
                acceptable = acceptable and (
                    count >= 2 if plan.correlation else True
                )
                if not acceptable:
                    continue
                var covariance = count * sxy - sx * sy
                var result: Float64
                if plan.correlation:
                    var vx = count * sxx - sx * sx
                    var vy = count * syy - sy * sy
                    if vx == 0 or vy == 0:
                        result = Float64(0) / Float64(0)
                    else:
                        result = Float64(covariance) / sqrt(
                            Float64(vx) * Float64(vy)
                        )
                else:
                    # The numerator still carries a factor of n. Follow CPU
                    # IEEE division for zero or negative degrees of freedom.
                    var denominator = count * (count - Int128(plan.ddof))
                    result = Float64(covariance) / Float64(denominator)
                values[first + lane] = result
                valid[first + lane] = True
            _ = (output^, words^, reservation^)
            times.finish_ns += Int(perf_counter_ns()) - started
        _ = (x^, y^, xb^, yb^, xbits^, ybits^, empty^, dummy^)
        scope.mark_success()
        return (
            DataFrame(
                [Series(plan.output.copy(), Column[Float64](values^, valid))]
            ),
            times^,
        )
