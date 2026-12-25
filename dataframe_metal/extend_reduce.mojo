"""Extend Int32 payloads and validity on Metal."""
from std.time import perf_counter_ns
from .accelerator.gpu.target import MetalContext
from dataframe import (
    StringColumn,
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
)
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.extend_values import extend_values
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import (
    _NativeReservation,
)
from .extend_plan import ExtendPlan, plan_extend
from .row_selection_layout import row_scan_frame


def _extend_column(
    ctx: MetalContext,
    scope: Scope,
    source: Series,
    plan: ExtendPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var rows = plan.rows
    var bytes = checked_mul(rows, 5)
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2) + 6, owned=bytes + 6, staging=bytes
    )
    # Empty inputs need a nonzero binding even though every lane fills.
    var binding = source.copy()
    # For strings the kernel extends row indices with a literal sentinel.
    if source.dtype() == DataType.STRING:
        var indices = List[Int32](capacity=len(source))
        var validity = List[Bool](capacity=len(source))
        for index in range(len(source)):
            indices.append(Int32(index))
            validity.append(source._data[StringColumn]._valid(index))
        binding = Series(plan.source, Column[Int32](indices^, validity))
    if not len(source):
        binding = Series(plan.source, Column[Int32]([0]))
    # Mapped values and validity borrow the generated index column through
    # synchronization, including when a later command fails.
    var input = _place[DType.int32](scope, binding, zero_copy)
    var output_values = ctx.enqueue_create_buffer[DType.int32](rows)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](rows)
    var input_validity = input.validity()
    var bits = (
        input_validity.take() if input_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    timings.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var values = List[Scalar[DType.int32]](length=rows, fill=0)
    var valid_bytes = List[UInt8](length=rows, fill=0)
    try:
        ctx.enqueue_function[extend_values](
            input.values(),
            bits,
            output_values,
            output_validity,
            UInt32(rows),
            UInt32(len(source)),
            Int64(input.value_offset),
            Int64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            plan.fill,
            plan.valid,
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
            binding^,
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
        if valid_bytes[row] > 1:
            raise Error("Invalid extension validity byte")
        valid[row] = valid_bytes[row] != 0
    var result: Series
    if source.dtype() == DataType.STRING:
        var strings = List[String](capacity=rows)
        for row in range(rows):
            if not valid[row]:
                strings.append(String())
            elif values[row] == plan.fill:
                strings.append(plan.literal.copy())
            else:
                strings.append(source.get(Int(values[row])).string())
        result = Series(plan.output, Column[String](strings^, valid))
    else:
        result = Series(
            plan.output, Column[Scalar[DType.int32]](values^, valid)
        )
    _ = (
        binding^,
        input^,
        output_values^,
        output_validity^,
        bits^,
        valid_bytes^,
        reservation^,
    )
    timings.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_extend(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal extensions require an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var offered = plan_extend(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: extension was not accepted"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        if not plan.rows:
            return (
                DataFrame([frame.column(plan.source).rename(plan.output)]),
                HandoffTimings(),
            )
        var timings = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        var source = frame.column(plan.source)
        var result = _extend_column(
            ctx, scope, source, plan, zero_copy, timings
        )
        scope.mark_success()
        return (DataFrame([result^]), timings^)
