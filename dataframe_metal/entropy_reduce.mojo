"""Execute direct Int32 entropy projections on Metal."""
from std.time import perf_counter_ns
from dataframe import DataFrame, LazyFrame, Series
from dataframe import Column
from std.math import log
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.entropy_sum import entropy_sum_int32
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .entropy_plan import EntropyPlan, plan_entropy
from .row_selection_layout import row_scan_frame


def execute_entropy(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal entropy masks require an Apple compilation target")
    else:
        var offered = plan_entropy(region)
        if not offered:
            raise Error("Metal unsupported [handoff]: entropy was not accepted")
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.column)
        if not plan.rows:
            var empty = Series(plan.output.copy(), Column[Float64]([0.0]))
            return (DataFrame([empty^], height=1), HandoffTimings())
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
        var lanes = (plan.rows + 63) // 64
        var bytes = checked_mul(lanes, 8)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2) + 1, owned=bytes + 1, staging=bytes
        )
        var output_values = ctx.enqueue_create_buffer[DType.int64](lanes)
        var input_validity = input.validity()
        var bits = input_validity.take() if input_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](
            1
        )
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var values = List[Int64](length=lanes, fill=0)
        try:
            ctx.enqueue_function[entropy_sum_int32](
                input.values(),
                bits,
                output_values,
                UInt32(plan.rows),
                Int64(input.value_offset),
                Int64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                grid_dim=(lanes + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            ctx.enqueue_copy(values.unsafe_ptr(), output_values)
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
                bits^,
                values^,
                reservation^,
            )
            raise error^
        timings.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var total = Float64(0)
        for partial in values:
            total += Float64(partial)
        # Preserve CPU accumulation order for binary64 logarithms.
        var terms = Float64(0)
        var positive = 0
        for part in source.chunks():
            if not len(part):
                continue
            var column = part.int32()
            for i in range(len(part)):
                if not column.is_null(i):
                    var x = Float64(column._get(i))
                    if x > 0:
                        terms += x * log(x)
                        positive += 1
        var h = Float64(0)
        if positive > 1:
            h = log(total) - terms / total
        var result = Series(
            plan.output.copy(), Column[Float64]([h / log(plan.base)])
        )
        var output = DataFrame([result^], height=1)
        _ = (
            input^,
            output_values^,
            bits^,
            values^,
            reservation^,
        )
        scope.mark_success()
        timings.finish_ns += Int(perf_counter_ns()) - started
        return (output^, timings^)
