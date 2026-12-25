"""Build one wavelet matrix on Metal for all overlapping Int32 windows."""
from std.memory import bitcast
from std.time import perf_counter_ns
from dataframe import Column, Series
from dataframe.window_quantile import (
    _positions,
    _method_code,
    _join,
    rank_method_code,
)
from .accelerator.gpu.query_scope import Scope, checked_mul
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.row_selection import TICKET_BLOCK, scan_ticket_counts
from .accelerator.gpu.window_index import (
    INDEX_LEVELS,
    INDEX_MIN,
    INDEX_MAX,
    INDEX_DENSE,
    dense_codes,
    dense_events,
    partition_window_keys,
    read_window_order,
)
from .accelerator.gpu.typed_storage import _NativeReservation
from .ticket_sort import sort_tickets
from .rolling_extrema_plan import RollingExtremaPlan


def indexed_window(
    scope: Scope,
    source: Series,
    plan: RollingExtremaPlan,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var input = _place[DType.int32](scope, source, zero_copy)
    var rows = input.length
    var indexed = 3 * rows if plan.rank == "dense" else rows
    var blocks = (indexed + TICKET_BLOCK - 1) // TICKET_BLOCK
    var output_blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
    var words = (indexed + 31) // 32
    var directory_size = checked_mul(INDEX_LEVELS, 2 * words + 1)
    var lookup = min(rows, plan.width) + 1 if plan.method else 1
    var device = 1 + checked_mul(
        4, 3 * rows + 2 * indexed + blocks + 2 + directory_size + lookup
    )
    var staging = checked_mul(4, 3 * rows + lookup)
    var hold = _NativeReservation(
        scope, device + staging, owned=device, staging=staging
    )
    var picks = List[UInt32](length=lookup, fill=0)
    var rank = UInt32(0)
    var method = 0
    if plan.rank:
        rank = UInt32(rank_method_code(plan.rank) + 1)
    elif not plan.method:
        rank = INDEX_MIN if plan.minimum else INDEX_MAX
    else:
        method = _method_code(plan.method)
        for count in range(1, lookup):
            picks[count] = UInt32(_positions(count, plan.quantile, method)[0])
    var positions = ctx.enqueue_create_buffer[DType.uint32](lookup)
    var directory = ctx.enqueue_create_buffer[DType.uint32](directory_size)
    var current = ctx.enqueue_create_buffer[DType.uint32](indexed)
    var next_keys = ctx.enqueue_create_buffer[DType.uint32](indexed)
    var counts = ctx.enqueue_create_buffer[DType.uint32](blocks + 2)
    var result = ctx.enqueue_create_buffer[DType.uint32](3 * rows)
    var host = List[UInt32](length=3 * rows, fill=0)
    var validity = input.validity()
    var bits = validity.take() if validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var values = input.values()
    try:
        scope.enqueue_upload(ctx, positions, picks.unsafe_ptr())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if rank == INDEX_DENSE:
            # Use the two partition buffers as sort scratch, then recycle
            # the three output words per row after the event masks are read.
            ctx.enqueue_function[dense_codes](
                values,
                bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(rows),
                result,
                grid_dim=output_blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            var order = sort_tickets[DType.uint32](
                ctx, scope, result, rows, 2, rows, current, next_keys
            )
            ctx.enqueue_function[dense_events](
                result,
                order,
                UInt32(rows),
                UInt32(plan.width),
                grid_dim=output_blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
        for level in range(INDEX_LEVELS):
            ctx.enqueue_function[partition_window_keys[False]](
                values,
                bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(indexed),
                UInt32(level),
                UInt32(rows),
                result,
                current,
                next_keys,
                counts,
                directory,
                grid_dim=blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            ctx.enqueue_function[scan_ticket_counts](
                counts,
                UInt32(indexed),
                grid_dim=1,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            ctx.enqueue_function[partition_window_keys[True]](
                values,
                bits,
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(indexed),
                UInt32(level),
                UInt32(rows),
                result,
                current,
                next_keys,
                counts,
                directory,
                grid_dim=blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            swap(current, next_keys)
        ctx.enqueue_memset(result, UInt32(0))
        ctx.enqueue_function[read_window_order](
            values,
            UInt64(input.value_offset),
            directory,
            positions,
            UInt32(rows),
            UInt32(plan.width),
            UInt32(plan.needed),
            UInt32(plan.center),
            rank,
            result,
            grid_dim=output_blocks,
            block_dim=TICKET_BLOCK,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, result, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            values^,
            bits^,
            input^,
            positions^,
            picks^,
            current^,
            next_keys^,
            counts^,
            directory^,
            result^,
            host^,
            hold^,
        )
        raise error^
    _ = (
        values^,
        bits^,
        input^,
        positions^,
        picks^,
        current^,
        next_keys^,
        counts^,
        directory^,
        result^,
    )
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](length=rows, fill=False)
    var extrema = rank == INDEX_MIN or rank == INDEX_MAX
    var integers = List[Int32](length=rows if extrema else 0, fill=0)
    var numeric = rank == 0 or rank == 1
    var floats = List[Float64](length=rows if numeric else 0, fill=0)
    var ranks = List[UInt32](length=0 if numeric or extrema else rows, fill=0)
    for i in range(rows):
        var count = Int(host[3 * i])
        if count == 0:
            continue
        if count > min(rows, plan.width) or count < plan.needed:
            raise Error("Invalid Metal rolling observation count")
        valid[i] = True
        var a = host[3 * i + 1]
        var b = host[3 * i + 2]
        if extrema:
            integers[i] = bitcast[DType.int32](a)
        elif rank:
            if a == 0 or b < a or Int(b) > count:
                raise Error("Invalid Metal rolling rank range")
            if rank == 1:
                floats[i] = (Float64(a) + Float64(b)) / 2
            else:
                ranks[i] = a if rank == 2 else b
        else:
            var pair = _positions(count, plan.quantile, method)
            floats[i] = Float64(bitcast[DType.int32](a))
            if pair[1] > pair[0]:
                floats[i] = _join[DType.float64, False](
                    floats[i], Float64(bitcast[DType.int32](b)), pair[2], method
                )
    _ = (host^, hold^)
    var output: Series
    if extrema:
        output = Series(plan.output, Column[Int32](integers^, valid))
    elif numeric:
        output = Series(plan.output, Column[Float64](floats^, valid))
    else:
        output = Series(plan.output, Column[UInt32](ranks^, valid))
    timings.finish_ns += Int(perf_counter_ns()) - started
    return output^
