"""Execute direct Int32 peak projections on Metal."""
from std.time import perf_counter_ns
from dataframe import DataFrame, LazyFrame, Series
from dataframe.storage.boolean import BoolColumn
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.peak_mask import peak_mask_int32
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .peak_plan import PeakPlan, plan_peak
from .row_selection_layout import row_scan_frame


def execute_peak(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal peak masks require an Apple compilation target")
    else:
        var offered = plan_peak(region)
        if not offered:
            raise Error("Metal unsupported [handoff]: peak was not accepted")
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.column)
        if not plan.rows:
            var empty = Series(plan.output.copy(), BoolColumn(List[Bool]()))
            return (DataFrame([empty^], height=0), HandoffTimings())
        var timings = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var input = _place[DType.int32](scope, source, zero_copy)
        var bytes = checked_mul(plan.rows, 2)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
        )
        var output_values = ctx.enqueue_create_buffer[DType.uint8](plan.rows)
        var output_validity = ctx.enqueue_create_buffer[DType.uint8](plan.rows)
        var input_validity = input.validity()
        var bits = input_validity.take() if input_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](
            1
        )
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var values = List[UInt8](length=plan.rows, fill=0)
        var valid_bytes = List[UInt8](length=plan.rows, fill=0)
        try:
            ctx.enqueue_function[peak_mask_int32](
                input.values(),
                bits,
                output_values,
                output_validity,
                UInt32(plan.rows),
                Int64(input.value_offset),
                Int64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(plan.maximum),
                grid_dim=(plan.rows + 255) // 256,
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
        var bool_values = List[Bool](length=plan.rows, fill=False)
        var validity = List[Bool](length=plan.rows, fill=False)
        var any_null = False
        for row in range(plan.rows):
            bool_values[row] = values[row] != 0
            validity[row] = valid_bytes[row] != 0
            any_null = any_null or not validity[row]
        var result = Series(
            plan.output.copy(), BoolColumn(bool_values, validity)
        ) if any_null else Series(plan.output.copy(), BoolColumn(bool_values))
        var output = DataFrame([result^], height=plan.rows)
        _ = (
            input^,
            output_values^,
            output_validity^,
            bits^,
            values^,
            valid_bytes^,
            reservation^,
        )
        scope.mark_success()
        timings.finish_ns += Int(perf_counter_ns()) - started
        return (output^, timings^)
