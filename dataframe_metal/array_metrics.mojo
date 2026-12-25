"""Host placement and accounted execution for fixed-width array metrics."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.gpu.query_scope import Scope, checked_mul, checked_add, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.array_metrics import array_metric_rows
from .array_metrics_plan import ArrayMetricPlan, plan_array_metrics
from .row_selection_layout import row_scan_frame


def execute_array_metrics(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal array metrics require an Apple target")
    else:
        var accepted = plan_array_metrics(region)
        if not accepted:
            raise Error("Metal unsupported [array metrics]: expected direct fixed Float32 arrays")
        var plan = accepted.take()
        var frame = row_scan_frame(region, 0)
        var left_array = frame.column(plan.left).list_column()
        var right_array = frame.column(plan.right).list_column()
        var rows = frame.height()
        var left_child = left_array.child()
        var right_child = right_array.child()
        var left_start = left_array._start(0) if rows else 0
        var right_start = right_array._start(0) if rows else 0
        var left_values = left_child.slice(left_start, rows * plan.width)
        var right_values = right_child.slice(right_start, rows * plan.width)
        var valid_rows = List[UInt8](length=rows, fill=0)
        for i in range(rows):
            valid_rows[i] = UInt8(left_array._valid(i) and right_array._valid(i))
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var output_series: Series
        if rows == 0:
            output_series = Series(plan.output.copy(), Column[Float32]())
        else:
            var ctx = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            var reservation_bytes = checked_mul(rows, 10)
            var reservation = _NativeReservation(
                scope,
                checked_mul(reservation_bytes, 2),
                owned=reservation_bytes,
                staging=reservation_bytes,
            )
            var left_native = _place[DType.float32](scope, left_values, zero_copy)
            var right_native = _place[DType.float32](scope, right_values, zero_copy)
            var row_valid = ctx.enqueue_create_buffer[DType.uint8](rows)
            ctx.enqueue_copy(row_valid, valid_rows.unsafe_ptr())
            scope.record_upload(rows)
            var output = ctx.enqueue_create_buffer[DType.float32](rows)
            var output_valid = ctx.enqueue_create_buffer[DType.uint8](rows)
            var values = List[Float32](length=rows, fill=0)
            var flags = List[UInt8](length=rows, fill=0)
            started = Int(perf_counter_ns())
            ctx.enqueue_function[array_metric_rows](
                left_native.values(),
                right_native.values(),
                row_valid,
                UInt64(left_native.value_offset),
                UInt64(right_native.value_offset),
                UInt32(rows),
                UInt32(plan.width),
                UInt32(plan.kind),
                output,
                output_valid,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            ctx.enqueue_copy(values.unsafe_ptr(), output)
            ctx.enqueue_copy(flags.unsafe_ptr(), output_valid)
            scope.synchronize()
            scope.record_download(rows * 5)
            var valid = List[Bool](length=rows, fill=False)
            for i in range(rows):
                valid[i] = flags[i] != 0
            output_series = Series(
                plan.output.copy(), Column[Float32](values^, valid)
            )
            times.kernel_ns += Int(perf_counter_ns()) - started
            _ = (
                left_native^,
                right_native^,
                row_valid^,
                output^,
                output_valid^,
                flags^,
                reservation^,
            )
            scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (DataFrame([output_series^], height=rows), times^)
