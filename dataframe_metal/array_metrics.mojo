"""Host placement and accounted execution for fixed-width array metrics."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, LazyFrame, Series
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.array_metrics import array_metric_rows
from .array_metrics_plan import plan_array_metrics
from .accelerator.faults import data_fault
from .row_selection_layout import row_scan_frame


def execute_array_metrics(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal array metrics require an Apple target")
    else:
        var accepted = plan_array_metrics(region)
        if not accepted:
            raise Error(
                "Metal unsupported [array metrics]: expected direct fixed Float32 arrays"
            )
        var plan = accepted.take()
        var frame = row_scan_frame(region, 0)
        var left_array = frame.column(plan.left).list_column()
        var right_array = frame.column(plan.right).list_column()
        var rows = frame.height()
        var times = HandoffTimings()
        if not rows:
            return (
                DataFrame(
                    [
                        Series(
                            plan.output.copy(), Column[Float32](List[Float32]())
                        )
                    ]
                ),
                times^,
            )
        var left_values = left_array.child().slice(
            left_array._start(0), rows * plan.width
        )
        var right_values = right_array.child().slice(
            right_array._start(0), rows * plan.width
        )
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var bytes = checked_mul(rows, 5)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
        )
        var left_native = _place[DType.float32](scope, left_values, zero_copy)
        var right_native = _place[DType.float32](scope, right_values, zero_copy)
        var output = ctx.enqueue_create_buffer[DType.float32](rows)
        var status = ctx.enqueue_create_buffer[DType.uint8](rows)
        var values = List[Float32](length=rows, fill=0)
        var flags = List[UInt8](length=rows, fill=0)
        times.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[array_metric_rows](
                left_native.values(),
                right_native.values(),
                UInt64(left_native.value_offset),
                UInt64(right_native.value_offset),
                UInt32(rows),
                UInt32(plan.width),
                UInt32(plan.kind),
                output,
                status,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            ctx.enqueue_copy(values.unsafe_ptr(), output)
            ctx.enqueue_copy(flags.unsafe_ptr(), status)
            scope.synchronize()
            scope.record_download(bytes)
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                left_native^,
                right_native^,
                output^,
                status^,
                values^,
                flags^,
                reservation^,
            )
            raise error^
        times.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var valid = List[Bool](capacity=rows)
        for i in range(rows):
            var present = left_array._valid(i) and right_array._valid(i)
            if present and flags[i] != 1:
                raise data_fault("array metrics need checked CPU evaluation")
            valid.append(present)
        var result = Series(plan.output.copy(), Column[Float32](values^, valid))
        _ = (
            left_native^,
            right_native^,
            output^,
            status^,
            flags^,
            reservation^,
        )
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (DataFrame([result^], height=rows), times^)
