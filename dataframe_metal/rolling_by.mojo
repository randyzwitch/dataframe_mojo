"""Execute time-based reductions and order statistics on sorted clocks."""
from std.time import perf_counter_ns
from std.math import sqrt
from std.memory import bitcast
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.window_quantile import _positions
from dataframe.expr import (
    rolling_options,
    ROLLING_SUM_BY,
    ROLLING_MEAN_BY,
    ROLLING_MIN_BY,
    ROLLING_MAX_BY,
    ROLLING_STD_BY,
    ROLLING_VAR_BY,
    ROLLING_QUANTILE_BY,
    ROLLING_RANK_BY,
)
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.rolling_by import (
    rolling_int32_by,
    rolling_int32_quantile_by,
    rolling_int32_rank_by,
)
from .rolling_extrema_plan import RollingExtremaPlan, order_output
from .window_index import indexed_window
from .accelerator.gpu.short_window import SHORT_WINDOW
from .window_tiles import short_window_order, tree_extrema
from .rolling_clock import place_clock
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
        var quantile_mode = plan.op == ROLLING_QUANTILE_BY
        var rank_mode = plan.op == ROLLING_RANK_BY
        var output_dtype = (
            source.dtype() if extrema_mode else DataType.UINT32 if (
                rank_mode and plan.method != 0
            ) else DataType.FLOAT64 if (
                mean_mode
                or moments_mode
                or quantile_mode
                or (rank_mode and plan.method == 0)
            ) else DataType.INT64
        )
        if quantile_mode:
            output_dtype = order_output(source.dtype())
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
        if plan.tree_width:
            var began = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - began
            var result = tree_extrema(
                scope,
                source,
                plan.output,
                min_mode,
                plan.min_samples,
                plan.tree_width,
                plan.preceding,
                plan.following,
                zero_copy,
                times,
                clock=index^,
                offset=plan.offset,
                calendar=plan.calendar,
                closed_left=plan.closed_left,
                closed_right=plan.closed_right,
            )
            scope.mark_success()
            return (DataFrame([result^]), times^)
        if plan.order_width:
            var options = rolling_options(
                region._plan._nodes[1].exprs[0]._nodes[2]
            )
            var order = RollingExtremaPlan(
                plan.source.copy(),
                plan.output.copy(),
                plan.order_width,
                plan.min_samples,
                False,
                False,
                plan.quantile,
                options.method.copy() if quantile_mode else String(),
                options.rank_method.copy() if rank_mode else String(),
                source.dtype(),
                options.seed.copy(),
            )
            var before = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - before
            if plan.order_width <= SHORT_WINDOW:
                var local = short_window_order(
                    scope,
                    source,
                    order,
                    plan.preceding,
                    plan.following,
                    zero_copy,
                    times,
                    clock=index^,
                    offset=plan.offset,
                    calendar=plan.calendar,
                    closed_left=plan.closed_left,
                    closed_right=plan.closed_right,
                )
                scope.mark_success()
                return (DataFrame([local^]), times^)
            before = Int(perf_counter_ns())
            var clock = place_clock(scope, index, zero_copy, plan.calendar)
            times.upload_ns = Int(perf_counter_ns()) - before
            var field = indexed_window(
                scope,
                source,
                order,
                zero_copy,
                times,
                clock=clock^,
                shift=plan.offset,
                closed_left=plan.closed_left,
                closed_right=plan.closed_right,
            )
            scope.mark_success()
            return (DataFrame([field^]), times^)
        var words = rows * (3 if moments_mode else 1)
        var bytes = checked_mul(rows, 28 if moments_mode else 12)
        var device = bytes + 1
        var staging = bytes
        if rank_mode:
            device = checked_mul(rows, 144) + 1
            staging = checked_mul(rows, 16)
        elif quantile_mode:
            # Scratch, two selected Int32 values, counts, rank table and
            # dummy validity. Download only the selected pair and counts.
            device = checked_mul(rows, 140) + 65
            staging = checked_mul(rows, 12) + 64
        var reservation = _NativeReservation(
            scope, device + staging, owned=device, staging=staging
        )
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var input = _place[DType.int32](scope, source, zero_copy)
        var ticks = place_clock(scope, index, zero_copy, plan.calendar)
        var counts = ctx.enqueue_create_buffer[DType.uint32](rows)
        var sizes = List[UInt32](length=rows, fill=0)
        var input_bits = input.validity()
        var bitmap = (
            input_bits.take() if input_bits else ctx.enqueue_create_buffer[
                DType.uint8
            ](1)
        )
        times.upload_ns = Int(perf_counter_ns()) - started
        if quantile_mode:
            started = Int(perf_counter_ns())
            var scratch = ctx.enqueue_create_buffer[DType.int32](rows * 32)
            var quantile_output = ctx.enqueue_create_buffer[DType.int32](
                2 * rows
            )
            var pairs = List[Int32](length=2 * rows, fill=0)
            var ranks = List[UInt8](capacity=64)
            for n in range(1, 33):
                var rank = _positions(n, plan.quantile, plan.method)
                ranks.append(UInt8(rank[0]))
                ranks.append(UInt8(max(rank[0], rank[1])))
            var lookup = ctx.enqueue_create_buffer[DType.uint8](64)
            try:
                ctx.enqueue_copy(lookup, ranks.unsafe_ptr())
                scope.record_upload(64)
                times.upload_ns += Int(perf_counter_ns()) - started
                started = Int(perf_counter_ns())
                ctx.enqueue_function[rolling_int32_quantile_by](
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
                    lookup,
                    scratch,
                    quantile_output,
                    counts,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
                scope.enqueue_download(ctx, quantile_output, pairs.unsafe_ptr())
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
                    lookup^,
                    ranks^,
                    counts^,
                    bitmap^,
                    sizes^,
                    scratch^,
                    quantile_output^,
                    pairs^,
                    reservation^,
                )
                raise error^
            times.kernel_ns = Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            var valid = List[Bool](capacity=rows)
            var quantile_values = List[Float64](length=rows, fill=0)
            for i in range(rows):
                var n = Int(sizes[i])
                valid.append(n >= plan.min_samples and n != 0)
                if valid[i]:
                    var weight = _positions(n, plan.quantile, plan.method)[2]
                    var low = Float64(pairs[2 * i])
                    var high = Float64(pairs[2 * i + 1])
                    quantile_values[i] = weight * (high - low) + low
            var result = Series(
                plan.output, Column[Float64](quantile_values^, valid)
            )
            _ = (
                input^,
                ticks^,
                lookup^,
                ranks^,
                counts^,
                bitmap^,
                sizes^,
                scratch^,
                quantile_output^,
                reservation^,
            )
            times.finish_ns += Int(perf_counter_ns()) - started
            scope.mark_success()
            return (DataFrame([result^], height=rows), times^)
        if rank_mode:
            started = Int(perf_counter_ns())
            var scratch = ctx.enqueue_create_buffer[DType.int32](rows * 32)
            var rank_output = ctx.enqueue_create_buffer[DType.int32](rows * 3)
            var rank_counts = List[Int32](length=rows * 3, fill=0)
            try:
                ctx.enqueue_function[rolling_int32_rank_by](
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
                    scratch,
                    rank_output,
                    counts,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
                scope.enqueue_download(
                    ctx, rank_output, rank_counts.unsafe_ptr()
                )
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
                    counts^,
                    bitmap^,
                    sizes^,
                    scratch^,
                    rank_output^,
                    rank_counts^,
                    reservation^,
                )
                raise error^
            times.kernel_ns = Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            var valid = List[Bool](capacity=rows)
            for row in range(rows):
                valid.append(
                    Int(sizes[row]) >= plan.min_samples
                    and rank_counts[3 * row] >= 0
                )
            var result: Series
            if plan.method == 0:
                var ranks = List[Float64](length=rows, fill=0)
                for row in range(rows):
                    if valid[row]:
                        var less = rank_counts[3 * row]
                        var equal = rank_counts[3 * row + 1]
                        ranks[row] = Float64(less) + Float64(equal + 1) / 2
                result = Series(plan.output, Column[Float64](ranks^, valid))
            else:
                var ranks = List[UInt32](length=rows, fill=0)
                for row in range(rows):
                    if valid[row]:
                        var less = UInt32(rank_counts[3 * row])
                        var equal = UInt32(rank_counts[3 * row + 1])
                        var dense_less = UInt32(rank_counts[3 * row + 2])
                        if plan.method == 1:
                            ranks[row] = less + 1
                        elif plan.method == 2:
                            ranks[row] = less + equal
                        else:
                            ranks[row] = dense_less + 1
                result = Series(plan.output, Column[UInt32](ranks^, valid))
            _ = (
                input^,
                ticks^,
                counts^,
                bitmap^,
                sizes^,
                scratch^,
                rank_output^,
                reservation^,
            )
            times.finish_ns += Int(perf_counter_ns()) - started
            scope.mark_success()
            return (DataFrame([result^], height=rows), times^)
        var sums = ctx.enqueue_create_buffer[DType.int64](words)
        var totals = List[Int64](length=words, fill=0)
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
