"""Host placement and result finishing for standalone rolling integer extrema."""
from std.time import perf_counter_ns
from std.sys import size_of
from .accelerator.gpu.target import MetalContext
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.rolling_extrema import rolling_extrema
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .rolling_extrema_plan import RollingExtremaPlan, plan_rolling_extrema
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
    var started = Int(perf_counter_ns())
    var input = _place[dtype](scope, source, zero_copy)
    var rows = input.length
    var bytes = checked_mul(rows, size_of[Scalar[dtype]]() + 1)
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
    )
    var output_values = ctx.enqueue_create_buffer[dtype](rows)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](rows)
    var input_validity = input.validity()
    var bits = (
        input_validity.take() if input_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var values = List[Scalar[dtype]](length=rows, fill=0)
    var valid_bytes = List[UInt8](length=rows, fill=0)
    try:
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
    var result = Series(plan.output, Column[Scalar[dtype]](values^, valid))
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
                "Metal unsupported [rolling]: expected one integer rolling min/max"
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
            return (DataFrame([source.rename(plan.output)]), times^)
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var result = Optional[Series]()
        comptime for i in range(len(ROW_INTEGER_TYPES)):
            comptime D = ROW_INTEGER_TYPES[i]
            if source.dtype() == DataType.of(D):
                result = _run[D](ctx, scope, source, plan, zero_copy, times)
        scope.mark_success()
        return (DataFrame([result.take()]), times^)
