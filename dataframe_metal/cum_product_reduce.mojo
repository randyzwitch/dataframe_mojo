"""Execute a direct checked Int64 cumulative-product projection on Metal."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.faults import data_fault
from .accelerator.gpu.cum_product import cum_product, run_carries, RUN
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .cum_product_plan import CumProductPlan, plan_cum_product
from .row_selection_layout import row_scan_frame


def execute_cum_product(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal cumulative products require an Apple compilation target"
        )
    else:
        var offered = plan_cum_product(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: cumulative product was not accepted"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var timings = HandoffTimings()
        if plan.rows == 0:
            return (
                DataFrame([Series.full_null(plan.output, DataType.INT64, 0)]),
                timings^,
            )
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var parts = List[Series]()
        var source = frame.column(plan.column)
        var window = 65536
        var budget = scope.info()[2]
        if budget >= 0:
            window = min(window, max(1, (budget - 27) // 40))
        var carry = Int64(1)
        for offset in range(0, plan.rows, window):
            var rows = min(window, plan.rows - offset)
            var start = plan.rows - offset - rows if plan.reverse else offset
            var part = source.slice(start, rows)
            if plan.dtype == DataType.INT32:
                parts.append(
                    _tile[DType.int32](
                        scope, part, plan, zero_copy, carry, timings
                    )
                )
            else:
                parts.append(
                    _tile[DType.int64](
                        scope, part, plan, zero_copy, carry, timings
                    )
                )
        if plan.reverse:
            parts.reverse()
        var result = Series._from_chunks(parts)
        scope.mark_success()
        return (DataFrame([result^], height=plan.rows), timings^)


def _tile[
    D: DType
](
    scope: Scope,
    part: Series,
    plan: CumProductPlan,
    zero_copy: Bool,
    mut carry: Int64,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var rows = len(part)
    var runs = (rows + RUN - 1) // RUN
    var owned = 9 * rows + 9 * runs + 9
    var staging = 9 * rows + runs + 8
    var reservation = _NativeReservation(
        scope, owned + staging, owned=owned, staging=staging
    )
    var input = _place[D](scope, part, zero_copy)
    var existing = input.validity()
    var bits = existing.take() if existing else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var output = ctx.enqueue_create_buffer[DType.int64](rows)
    var validity = ctx.enqueue_create_buffer[DType.uint8](rows)
    var carries = ctx.enqueue_create_buffer[DType.int64](runs)
    var last = ctx.enqueue_create_buffer[DType.int64](1)
    var status = ctx.enqueue_create_buffer[DType.uint8](runs)
    var values = List[Int64](unsafe_uninit_length=rows)
    var valid_bytes = List[UInt8](unsafe_uninit_length=rows)
    var states = List[UInt8](unsafe_uninit_length=runs)
    var end = List[Int64](length=1, fill=0)
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        comptime for phase in range(2):
            comptime if phase == 1:
                ctx.enqueue_function[run_carries](
                    carries, UInt32(runs), carry, last, grid_dim=1, block_dim=1
                )
                scope.record_launches(1)
            ctx.enqueue_function[cum_product[D, phase == 1]](
                input.values(),
                bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(rows),
                UInt32(plan.reverse),
                output,
                validity,
                carries,
                status,
                grid_dim=(runs + 127) // 128,
                block_dim=128,
            )
            scope.record_launches(1)
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.enqueue_download(ctx, validity, valid_bytes.unsafe_ptr())
        scope.enqueue_download(ctx, status, states.unsafe_ptr())
        scope.enqueue_download(ctx, last, end.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            bits^,
            output^,
            validity^,
            carries^,
            last^,
            status^,
            values^,
            valid_bytes^,
            states^,
            end^,
            reservation^,
        )
        raise error^
    _ = (input^, bits^, output^, validity^, carries^, last^, status^)
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    for fault in states:
        if fault:
            raise data_fault("Int64 product overflow")
    carry = end[0]
    var valid = List[Bool](capacity=rows)
    for bit in valid_bytes:
        valid.append(bit != 0)
    _ = (reservation^, valid_bytes^, states^, end^)
    var result = Series(plan.output, Column[Int64](values^, valid))
    timings.finish_ns += Int(perf_counter_ns()) - started
    return result^
