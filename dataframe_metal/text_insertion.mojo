"""Bounded UTF-8 insertion search with one packed byte arena."""
from .accelerator.gpu.text_insertion import insert_utf8
from std.time import perf_counter_ns
from dataframe import Series, Column, StringColumn
from .accelerator.gpu.target import MetalContext
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .search_sorted_plan import SearchSortedPlan


def search_text(
    ctx: MetalContext,
    scope: Scope,
    source: Series,
    targets: Series,
    plan: SearchSortedPlan,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var rows = len(targets)
    var fixed = 4 * (len(source) + 2 * rows + 1)
    var size = fixed + plan.arena_bytes
    var reservation = _NativeReservation(
        scope, size * 2, owned=size, staging=size
    )
    var offsets = List[UInt32](capacity=len(source) + rows + 1)
    offsets.append(0)
    var data = List[UInt8](capacity=plan.arena_bytes)
    for column in [source.copy(), targets.copy()]:
        for part in column.chunks():
            if not len(part):
                continue
            ref raw = part._data[StringColumn]
            for i in range(len(part)):
                var present = raw._valid(i)
                data.append(UInt8(present))
                if present:
                    data.extend(raw._row_bytes(i))
                offsets.append(UInt32(len(data)))
    if len(data) != plan.arena_bytes:
        raise Error("Inconsistent Metal string search input")
    var nulls = source.null_count()
    var last = nulls > 0 and data[0] != 0
    var hi = len(source) - nulls if last else len(source)
    var null_at = (hi if last else 0) + (nulls if plan.side == 2 else 0)
    var starts = ctx.enqueue_create_buffer[DType.uint32](len(offsets))
    var arena = ctx.enqueue_create_buffer[DType.uint8](len(data))
    var output = ctx.enqueue_create_buffer[DType.uint32](rows)
    var host = List[UInt32](length=rows, fill=0)
    try:
        scope.enqueue_upload(ctx, starts, offsets.unsafe_ptr())
        scope.enqueue_upload(ctx, arena, data.unsafe_ptr())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[insert_utf8](
            starts,
            arena,
            UInt32(len(source)),
            UInt32(rows),
            UInt32(0 if last else nulls),
            UInt32(hi),
            UInt32(null_at),
            UInt32(plan.side == 2),
            UInt32(plan.descending),
            output,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (starts^, arena^, output^, offsets^, data^, host^, reservation^)
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    _ = (starts^, arena^, output^, offsets^, data^, reservation^)
    return Series(plan.output, Column[UInt32](host^))
