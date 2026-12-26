"""Host placement and result finishing for rolling extrema and order statistics."""
from std.time import perf_counter_ns
from std.sys import size_of
from .accelerator.gpu.target import MetalContext
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.rolling_extrema import (
    rolling_extrema,
    rolling_order,
    rolling_order_tile,
)
from dataframe.window_quantile import (
    _positions,
    _method_code,
    _join,
    rank_method_code,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .rolling_extrema_plan import (
    RollingExtremaPlan,
    plan_rolling_extrema,
    order_output,
)
from .window_index import indexed_window
from .extrema_scan import scan_extrema
from .accelerator.gpu.short_window import SHORT_WINDOW
from .window_tiles import short_window_order, tree_extrema
from .row_rolling_plan import ROW_INTEGER_TYPES
from .row_selection_layout import row_scan_frame


def _run[
    dtype: DType
](
    ctx: MetalContext,
    scope: Scope,
    source: Series,
    plan: RollingExtremaPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    if plan.uses_edges():
        return scan_extrema[dtype](scope, source, plan, zero_copy, timings)
    var started = Int(perf_counter_ns())
    var input = _place[dtype](scope, source, zero_copy)
    var rows = input.length
    var order = Bool(plan.method) or Bool(plan.rank)
    var slots = 2 if order else 1
    var bytes = checked_mul(rows, slots * size_of[Scalar[dtype]]() + 1)
    var picks = List[UInt64](length=4, fill=0)
    var rank = UInt32(0)
    var method = 0
    if plan.rank:
        rank = UInt32(rank_method_code(plan.rank) + 1)
    elif plan.method:
        method = _method_code(plan.method)
        # For q in [0,1], every interpolation rule advances its lower
        # rank by zero or one as the count increases. Encode the steps
        # instead of a four-bit absolute position for every possible count.
        var previous = 0
        for count in range(2, plan.width + 1):
            var start = _positions(count, plan.quantile, method)[0]
            if start != previous:
                if start != previous + 1:
                    raise Error("Invalid rolling quantile rank step")
                var bit = count - 2
                picks[bit // 64] |= UInt64(1) << UInt64(bit % 64)
            previous = start
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
    )
    var output_values = ctx.enqueue_create_buffer[dtype](rows * slots)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](rows)
    var input_validity = input.validity()
    var bits = (
        input_validity.take() if input_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var values = List[Scalar[dtype]](length=rows * slots, fill=0)
    var valid_bytes = List[UInt8](length=rows, fill=0)
    try:
        if order:
            comptime if dtype == DType.int32:
                if plan.width <= 64:
                    ctx.enqueue_function[rolling_order](
                        input.values(),
                        bits,
                        UInt64(input.value_offset),
                        UInt64(input.validity_bit_offset),
                        UInt32(input.has_validity()),
                        UInt32(rows),
                        UInt32(plan.width),
                        UInt32(plan.needed),
                        UInt32(plan.center),
                        picks[0],
                        rank,
                        output_values,
                        output_validity,
                        grid_dim=(rows + 255) // 256,
                        block_dim=256,
                    )
                else:
                    ctx.enqueue_function[rolling_order_tile](
                        input.values(),
                        bits,
                        UInt64(input.value_offset),
                        UInt64(input.validity_bit_offset),
                        UInt32(input.has_validity()),
                        UInt32(rows),
                        UInt32(plan.width),
                        UInt32(plan.needed),
                        UInt32(plan.center),
                        picks[0],
                        picks[1],
                        picks[2],
                        picks[3],
                        rank,
                        output_values,
                        output_validity,
                        grid_dim=rows,
                        block_dim=256,
                    )
            else:
                raise Error("Expected Int32 for rolling order statistics")
        else:
            ctx.enqueue_function[rolling_extrema[dtype]](
                input.values(),
                bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(rows),
                UInt32(plan.width),
                UInt32(plan.needed),
                UInt32(plan.center),
                UInt32(plan.minimum),
                output_values,
                output_validity,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches(1)
        ctx.enqueue_copy(values.unsafe_ptr(), output_values)
        ctx.enqueue_copy(valid_bytes.unsafe_ptr(), output_validity)
        scope.synchronize()
        scope.record_download(bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            output_values^,
            output_validity^,
            bits^,
            values^,
            valid_bytes^,
            reservation^,
        )
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](length=rows, fill=False)
    for row in range(rows):
        valid[row] = valid_bytes[row] != 0
    var result: Series
    if plan.rank and plan.rank != "average":
        var ranks = List[UInt32](length=rows, fill=0)
        for i in range(rows):
            ranks[i] = UInt32(values[2 * i])
        result = Series(plan.output, Column[UInt32](ranks^, valid))
    elif order:
        var floats = List[Float64](length=rows, fill=0)
        for i in range(rows):
            if not valid[i]:
                continue
            var low = Float64(values[2 * i])
            if plan.rank:
                floats[i] = low / 2
                continue
            var pair = _positions(Int(valid_bytes[i]), plan.quantile, method)
            floats[i] = low
            if pair[1] > pair[0]:
                floats[i] = _join[DType.float64, False](
                    low, Float64(values[2 * i + 1]), pair[2], method
                )
        result = Series(plan.output, Column[Float64](floats^, valid))
    else:
        result = Series(plan.output, Column[Scalar[dtype]](values^, valid))
    _ = (
        input^,
        output_values^,
        output_validity^,
        bits^,
        valid_bytes^,
        reservation^,
    )
    timings.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_rolling_extrema(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal rolling extrema require an Apple compilation target")
    else:
        var accepted = plan_rolling_extrema(region)
        if not accepted:
            raise Error(
                "Metal unsupported [rolling]: expected one supported fixed-row window"
            )
        var plan = accepted.take()
        var frame = row_scan_frame(region, 0)
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var source = frame.column(plan.column)
        if not len(source):
            if plan.method:
                return (
                    DataFrame(
                        [
                            Series.full_null(
                                plan.output, order_output(source.dtype()), 0
                            )
                        ]
                    ),
                    times^,
                )
            if plan.rank == "average":
                return (
                    DataFrame(
                        [Series(plan.output, Column[Float64](List[Float64]()))]
                    ),
                    times^,
                )
            if plan.rank:
                return (
                    DataFrame(
                        [Series(plan.output, Column[UInt32](List[UInt32]()))]
                    ),
                    times^,
                )
            return (DataFrame([source.rename(plan.output)]), times^)
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        if plan.uses_tree():
            var after = (plan.width + 1) // 2 if plan.center else 1
            var result = tree_extrema(
                scope,
                source,
                plan.output,
                plan.minimum,
                plan.needed,
                plan.width,
                plan.width - after,
                after - 1,
                zero_copy,
                times,
                center=plan.center,
            )
            scope.mark_success()
            return (DataFrame([result^]), times^)
        if plan.uses_order_keys():
            if plan.width <= SHORT_WINDOW:
                var after = (plan.width + 1) // 2 if plan.center else 1
                var local = short_window_order(
                    scope,
                    source,
                    plan,
                    plan.width - after,
                    after - 1,
                    zero_copy,
                    times,
                )
                scope.mark_success()
                return (DataFrame([local^]), times^)
            var field = indexed_window(scope, source, plan, zero_copy, times)
            scope.mark_success()
            return (DataFrame([field^]), times^)
        var result = Optional[Series]()
        comptime for i in range(len(ROW_INTEGER_TYPES)):
            comptime D = ROW_INTEGER_TYPES[i]
            if source.dtype() == DataType.of(D):
                result = _run[D](ctx, scope, source, plan, zero_copy, times)
        scope.mark_success()
        return (DataFrame([result.take()]), times^)
