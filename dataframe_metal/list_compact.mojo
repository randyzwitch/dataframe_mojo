"""Count valid children, size the exact output, then compact each list on Metal."""
from .list_reverse_plan import ListReversePlan
from dataframe.storage.boolean import BoolColumn
from .list_elements import boolean_elements
from std.time import perf_counter_ns
from dataframe import Column, ListColumn, Series
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.list_compact import (
    COMPACT_WIDTH,
    list_valid_counts,
    list_scatter_valid,
)


def compact_list_children(
    scope: Scope,
    column: ListColumn,
    mut offsets: List[Int64],
    zero_copy: Bool,
    mut times: HandoffTimings,
    plan: ListReversePlan,
) raises -> Series:
    # The caller has already handled windows containing no children.
    var mode = UInt32(2) if plan.evaluate else UInt32(plan.predicate)
    var started = Int(perf_counter_ns())
    var rows = len(column)
    var first = column._start(0)
    var length = column._end(rows - 1) - first
    var child = column.child()
    var source = child.slice(first, length)
    var span = _place[DType.int32](scope, source, zero_copy)
    var metadata = checked_mul(rows + 1, 8)
    var counts_bytes = checked_mul(rows, 4)
    var owned = checked_add(metadata, Int(not span.has_validity()))
    var reservation = _NativeReservation(
        scope, checked_add(owned, metadata), owned=owned, staging=metadata
    )
    var count_reservation = _NativeReservation(
        scope,
        checked_mul(counts_bytes, 2),
        owned=counts_bytes,
        staging=counts_bytes,
    )
    var ctx = scope.context()
    var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var counts = ctx.enqueue_create_buffer[DType.uint32](rows)
    var validity = span.validity()
    var bits = validity.take() if validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var host = List[UInt32](length=rows, fill=0)
    try:
        scope.enqueue_upload(
            ctx,
            starts,
            column._offsets[].span().unsafe_ptr().unsafe_offset(column._offset),
        )
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[list_valid_counts](
            span.values(),
            UInt64(span.value_offset),
            mode,
            Int32(plan.offset),
            starts,
            bits,
            UInt64(span.validity_bit_offset),
            UInt32(span.has_validity()),
            counts,
            grid_dim=rows,
            block_dim=COMPACT_WIDTH,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, counts, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            source^,
            span^,
            bits^,
            starts^,
            counts^,
            host^,
            reservation^,
            count_reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var total = 0
    for row in range(rows):
        if column._valid(row):
            var kept = Int(host[row])
            if kept > column._end(row) - column._start(row):
                raise Error("Invalid Metal list compact count")
            total = checked_add(total, kept)
        offsets[row + 1] = Int64(total)
    if not total:
        times.finish_ns += Int(perf_counter_ns()) - started
        if plan.evaluate:
            return Series("item", BoolColumn(List[Bool]()))
        return Series("item", Column[Int32]([]))
    # The first fence completed. Release the count buffer and staging copy
    # before preflighting the separately sized value and offset buffers.
    _ = (counts^, host^, count_reservation^)
    var bytes = checked_mul(total, 4)
    var device = checked_add(metadata, bytes)
    var extra = _NativeReservation(
        scope, checked_add(device, bytes), owned=device, staging=bytes
    )
    var positions = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var output = ctx.enqueue_create_buffer[DType.int32](total)
    var values = List[Int32](length=total, fill=0)
    times.finish_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        scope.enqueue_upload(ctx, positions, offsets.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[list_scatter_valid](
            mode,
            Int32(plan.offset),
            starts,
            positions,
            span.values(),
            bits,
            UInt64(span.value_offset),
            UInt64(span.validity_bit_offset),
            UInt32(span.has_validity()),
            output,
            grid_dim=rows,
            block_dim=COMPACT_WIDTH,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            source^,
            span^,
            bits^,
            starts^,
            positions^,
            output^,
            values^,
            reservation^,
            extra^,
        )
        raise error^
    _ = (
        source^,
        span^,
        bits^,
        starts^,
        positions^,
        output^,
        reservation^,
        extra^,
    )
    times.kernel_ns += Int(perf_counter_ns()) - started
    if plan.evaluate:
        return boolean_elements(column, values)
    return Series("item", Column[Int32](values^))
