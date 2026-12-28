"""Schedule two directional tile scans per level, then one query per row."""
from std.sys import size_of
from std.time import perf_counter_ns
from dataframe import Series, Column
from .rolling_extrema_plan import RollingExtremaPlan
from .accelerator.gpu.extrema_scan import (
    TILE,
    level_rows,
    tile_extrema,
    rolling_edges,
)
from .accelerator.gpu.query_scope import Scope, checked_mul
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings


def scan_extrema[
    D: DType
](
    scope: Scope,
    source: Series,
    plan: RollingExtremaPlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var input = _place[D](scope, source, zero_copy)
    var rows = input.length
    var n = rows
    var width = plan.width
    var slots = 2 * n
    while min(n, width) > TILE:
        n = level_rows(n, width)
        width = (width + TILE - 1) // TILE
        slots += 2 * n
    var scratch = checked_mul(slots, size_of[Scalar[D]]() + 4)
    var result = checked_mul(rows, size_of[Scalar[D]]() + 1)
    var owned = 1 + scratch + result
    var hold = _NativeReservation(
        scope, owned + result, owned=owned, staging=result
    )
    var keys = ctx.enqueue_create_buffer[D](slots)
    var counts = ctx.enqueue_create_buffer[DType.uint32](slots)
    var output = ctx.enqueue_create_buffer[D](rows)
    var valid = ctx.enqueue_create_buffer[DType.uint8](rows)
    var mask = input.validity()
    var bits = mask.take() if mask else ctx.enqueue_create_buffer[DType.uint8](
        1
    )
    var values = List[Scalar[D]](length=rows, fill=0)
    var flags = List[UInt8](length=rows, fill=0)
    var base = 0
    var previous = 0
    var prev_n = 0
    var prev_width = 0
    n = rows
    width = plan.width
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        while base < slots:
            var tiles = level_rows(n, width)
            ctx.enqueue_function[tile_extrema[D]](
                input.values(),
                bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(n),
                UInt32(width),
                UInt32(plan.minimum),
                UInt64(base),
                UInt64(previous),
                UInt32(prev_n),
                UInt32(prev_width),
                keys,
                counts,
                grid_dim=tiles * 2,
                block_dim=TILE,
            )
            scope.record_launches()
            previous = base
            prev_width = width
            prev_n = n
            base += 2 * n
            n = tiles
            width = (width + TILE - 1) // TILE
        ctx.enqueue_function[rolling_edges[D]](
            keys,
            counts,
            UInt32(rows),
            UInt32(plan.width),
            UInt32(plan.needed),
            UInt32(plan.center),
            UInt32(plan.minimum),
            output,
            valid,
            grid_dim=(rows + TILE - 1) // TILE,
            block_dim=TILE,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.enqueue_download(ctx, valid, flags.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            bits^,
            keys^,
            counts^,
            output^,
            valid^,
            values^,
            flags^,
            hold^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var present = List[Bool](length=rows, fill=False)
    for i in range(rows):
        present[i] = flags[i] != 0
    _ = (input^, bits^, keys^, counts^, output^, valid^, flags^, hold^)
    var field = Series(plan.output, Column[Scalar[D]](values^, present))
    times.finish_ns += Int(perf_counter_ns()) - started
    return field^
