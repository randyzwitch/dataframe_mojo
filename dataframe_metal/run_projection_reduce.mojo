"""Bounded native integer run-label and run-length projection execution."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.nested import StructColumn
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.run_projection import run_boundaries
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection import compact_row_flags
from .row_selection_layout import row_scan_frame
from .run_projection_plan import plan_run_projection


def _run_starts[
    D: DType
](
    scope: Scope, source: Series, zero_copy: Bool, mut times: HandoffTimings
) raises -> List[Int]:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    var starts = List[Int]()
    var rows = len(source)
    var tile = min(rows, 16384)
    var memory = scope.info()
    if memory[2] >= 0:
        # One preceding element, validity, input staging, boundary flags,
        # block counts and worst-case tickets. Under a limit use a copy
        # so a page-aligned mapping cannot consume the scratch space.
        tile = max(1, min(tile, (memory[2] - memory[0] - 32) // 32))
    for first in range(0, rows, tile):
        started = Int(perf_counter_ns())
        var size = min(tile, rows - first)
        var halo = Int(first > 0)
        var window = source.slice(first - halo, size + halo)
        var input = _place[D](scope, window, zero_copy and memory[2] < 0)
        var bytes = size * 4
        var reservation = _NativeReservation(scope, bytes + 1, owned=bytes + 1)
        var flags = ctx.enqueue_create_buffer[DType.uint32](size)
        var validity = input.validity()
        var bits = validity.take() if validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[run_boundaries[D]](
                input.values(),
                bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(halo),
                UInt32(size),
                flags,
                grid_dim=(size + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            var compacted = compact_row_flags(ctx, scope, flags, size)
            for ticket in compacted:
                starts.append(first + Int(ticket))
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (input^, bits^, flags^, reservation^)
            raise error^
        _ = (input^, bits^, flags^, reservation^)
        times.kernel_ns += Int(perf_counter_ns()) - started
    return starts^


def execute_run_projection(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal run projections require an Apple compilation target")
    else:
        var matched = plan_run_projection(region)
        if not matched:
            raise Error("Unsupported Metal run projection")
        ref plan = matched.value()
        var frame = row_scan_frame(region, 0)
        var rows = frame.height()
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var starts = List[Int]()
        if rows:
            if plan.dtype == DataType.INT32:
                starts = _run_starts[DType.int32](
                    scope, frame.column(plan.source), zero_copy, times
                )
            else:
                starts = _run_starts[DType.int64](
                    scope, frame.column(plan.source), zero_copy, times
                )
        var finish = Int(perf_counter_ns())
        var result: Series
        if plan.rle:
            var lengths = List[UInt32](capacity=len(starts))
            for i in range(len(starts)):
                var end = starts[i + 1] if i + 1 < len(starts) else rows
                lengths.append(UInt32(end - starts[i]))
            var values = frame.column(plan.source).take(starts).rename("value")
            result = Series(
                plan.output.copy(),
                StructColumn(
                    [Series("len", Column[UInt32](lengths^)), values^]
                ),
            )
        else:
            var ids = List[UInt32](length=rows, fill=0)
            var run = UInt32(0)
            var boundary = 0
            for row in range(rows):
                if boundary < len(starts) and starts[boundary] == row:
                    if row > 0:
                        run += 1
                    boundary += 1
                ids[row] = run
            result = Series(plan.output.copy(), Column[UInt32](ids^))
        var result_frame = frame.with_column(
            result^
        ) if plan.with_columns else DataFrame([result^])
        times.finish_ns += Int(perf_counter_ns()) - finish
        scope.mark_success()
        return (result_frame^, times^)
