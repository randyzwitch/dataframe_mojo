"""Bounded direct execution for sorted Int32 temporal rolling windows."""
from std.time import perf_counter_ns
from std.math import sqrt
from std.memory import bitcast
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    ROLLING_SUM_BY,
    ROLLING_MEAN_BY,
    ROLLING_MIN_BY,
    ROLLING_MAX_BY,
    ROLLING_STD_BY,
    ROLLING_VAR_BY,
)
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.rolling_by import rolling_int32_by
from .rolling_by_plan import RollingByPlan, plan_rolling_by
from .row_selection_layout import row_scan_frame


def execute_rolling_by(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal rolling-by requires an Apple target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var accepted = plan_rolling_by(region)
        if not accepted:
            raise Error("Metal unsupported rolling-by projection")
        var plan = accepted.take()
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        var index = frame.column(plan.index).with_dtype(DataType.INT64)
        var rows = plan.rows
        var mean_mode = plan.op == ROLLING_MEAN_BY
        var min_mode = plan.op == ROLLING_MIN_BY
        var max_mode = plan.op == ROLLING_MAX_BY
        var extrema_mode = min_mode or max_mode
        var moments_mode = (
            plan.op == ROLLING_STD_BY or plan.op == ROLLING_VAR_BY
        )
        var output_dtype = (
            DataType.INT32 if extrema_mode else DataType.FLOAT64 if (
                mean_mode or moments_mode
            ) else DataType.INT64
        )
        var times = HandoffTimings()
        if not rows:
            return (
                DataFrame([Series.full_null(plan.output, output_dtype, 0)]),
                times^,
            )
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        # Variance and standard deviation add two square-sum limbs to
        # the same result allocation. Other reductions retain 12 bytes/row.
        var words = rows * (3 if moments_mode else 1)
        var bytes = checked_mul(rows, 28 if moments_mode else 12)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
        )
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var input = _place[DType.int32](scope, source, zero_copy)
        var ticks = _place[DType.int64](scope, index, zero_copy)
        var sums = ctx.enqueue_create_buffer[DType.int64](words)
        var counts = ctx.enqueue_create_buffer[DType.uint32](rows)
        var totals = List[Int64](length=words, fill=0)
        var sizes = List[UInt32](length=rows, fill=0)
        var input_bits = input.validity()
        var bitmap = (
            input_bits.take() if input_bits else ctx.enqueue_create_buffer[
                DType.uint8
            ](1)
        )
        times.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[rolling_int32_by](
                input.values(),
                bitmap,
                ticks.values(),
                Int64(ticks.value_offset),
                plan.offset,
                UInt32(plan.closed_left),
                UInt32(plan.closed_right),
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(rows),
                UInt32(extrema_mode),
                UInt32(max_mode),
                UInt32(moments_mode),
                sums,
                counts,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            scope.enqueue_download(ctx, sums, totals.unsafe_ptr())
            scope.enqueue_download(ctx, counts, sizes.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                input^,
                ticks^,
                sums^,
                counts^,
                bitmap^,
                totals^,
                sizes^,
                reservation^,
            )
            raise error^
        times.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var valid = List[Bool](capacity=rows)
        for count in sizes:
            var enough = Int(count) >= plan.min_samples
            var nonempty = count != 0 or plan.op == ROLLING_SUM_BY
            var degrees = Int(count) > plan.ddof if moments_mode else True
            valid.append(enough and nonempty and degrees)
        var result: Series
        if mean_mode:
            var means = List[Float64](length=rows, fill=0)
            for row in range(rows):
                if valid[row]:
                    means[row] = Float64(totals[row]) / Float64(sizes[row])
            result = Series(plan.output, Column[Float64](means^, valid))
        elif extrema_mode:
            var extreme_values = List[Int32](capacity=rows)
            for v in totals:
                extreme_values.append(Int32(v))
            result = Series(plan.output, Column[Int32](extreme_values^, valid))
        elif moments_mode:
            var moments = List[Float64](length=rows, fill=0)
            for row in range(rows):
                if valid[row]:
                    var count = Int128(sizes[row])
                    # With at most 4096 Int32 inputs, even n*sum(x*x)
                    # is bounded by 2^86. Cancel in Int128 before conversion.
                    var squares = (
                        Int128(totals[2 * rows + row]) << 64
                    ) | Int128(bitcast[DType.uint64](totals[rows + row]))
                    var centered = count * squares - Int128(
                        totals[row]
                    ) * Int128(totals[row])
                    var denominator = count * (count - Int128(plan.ddof))
                    var variance = (
                        centered.cast[DType.float64]()
                        / denominator.cast[DType.float64]()
                    )
                    moments[row] = (
                        sqrt(variance) if plan.op
                        == ROLLING_STD_BY else variance
                    )
            result = Series(plan.output, Column[Float64](moments^, valid))
        else:
            result = Series(plan.output, Column[Int64](totals^, valid))
        _ = (
            input^,
            ticks^,
            sums^,
            counts^,
            bitmap^,
            sizes^,
            reservation^,
        )
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (DataFrame([result^], height=rows), times^)
