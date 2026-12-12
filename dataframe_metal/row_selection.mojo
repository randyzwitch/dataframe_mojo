"""Stable row-ticket compaction and final materialization of selected rows."""
from max.gpu.host import DeviceBuffer, DeviceContext
from dataframe import DataFrame, Series
from dataframe.kernels.gather import take_parallel, take_sorted_chunked
from dataframe.parallel import configured_workers, worker_count
from .accelerator.gpu.query_scope import Scope, checked_mul
from .accelerator.gpu.row_selection import (
    TICKET_BLOCK,
    row_flag_counts,
    scatter_row_flags,
)
from .accelerator.gpu.typed_storage import _NativeReservation


def gather_row_tickets(
    frame: DataFrame, tickets: List[UInt32], ordered: Bool
) raises -> DataFrame:
    return gather_row_tickets(frame, Span(tickets), ordered)


def gather_row_tickets(
    frame: DataFrame, tickets: Span[UInt32, _], ordered: Bool
) raises -> DataFrame:
    """Gather in ticket order. Source-ordered tickets must be strictly increasing."""
    if not tickets:
        return frame.clear()
    if ordered and len(tickets) == frame.height():
        # A full, strictly ascending selection must be the identity. Validate
        # it directly without building an output-sized second index buffer.
        for i in range(len(tickets)):
            if Int(tickets[i]) != i:
                raise Error(
                    "Metal output row ticket is outside its bounds or order"
                )
        return frame.copy()
    var indices = List[Int](capacity=len(tickets))
    var previous = -1
    for ticket in tickets:
        var row = Int(ticket)
        if row >= frame.height() or (ordered and row <= previous):
            raise Error(
                "Metal output row ticket is outside its bounds or order"
            )
        indices.append(row)
        previous = row
    if not ordered:
        var workers = worker_count(len(indices))
        # Dense results can amortize rechunking across their output rows.
        # Sparse tickets still select from the original chunk owners.
        if workers > 1 and len(indices) >= frame.height():
            var columns = take_parallel(frame._columns, indices^, workers)
            return DataFrame(columns^, height=len(tickets))
        var ranked = List[Series](capacity=frame.width())
        for column in frame._columns:
            if column.is_chunked() and not column.is_constant():
                # Take within each owner, then permute only the selected rows.
                ranked.append(column._take_from_chunks(indices))
            else:
                ranked.append(column.take(indices))
        return DataFrame(ranked^, height=len(tickets))
    var columns = take_sorted_chunked(
        frame._columns, indices^, configured_workers()
    )
    return DataFrame(columns^, height=len(tickets))


def compact_row_flags(
    ctx: DeviceContext,
    scope: Scope,
    flags: DeviceBuffer[DType.uint32],
    rows: Int,
) raises -> List[UInt32]:
    """Compact nonzero input flags; only block counts and selected tickets are downloaded."""
    if rows < 0 or rows > Int(UInt32.max) or rows > len(flags):
        raise Error("Metal row flags do not cover the logical input")
    if rows == 0:
        return List[UInt32]()
    var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
    var block_bytes = checked_mul(4, blocks)
    var block_reservation = _NativeReservation(scope, block_bytes)
    var counts = ctx.enqueue_create_buffer[DType.uint32](blocks)
    var starts = List[UInt32](length=blocks, fill=0)
    try:
        ctx.enqueue_function[row_flag_counts](
            flags, counts, UInt32(rows), grid_dim=blocks, block_dim=TICKET_BLOCK
        )
        scope.record_launches(1)
        ctx.enqueue_copy(starts.unsafe_ptr(), counts)
        scope.synchronize()
        scope.record_download(block_bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (starts^, counts^, block_reservation^)
        raise error^
    var total = 0
    for i in range(blocks):
        var count = Int(starts[i])
        if count > min(TICKET_BLOCK, rows - i * TICKET_BLOCK):
            raise Error("Invalid Metal selection block count")
        starts[i] = UInt32(total)
        total += count
    if total == 0:
        return List[UInt32]()
    var ticket_bytes = checked_mul(4, total)
    var ticket_reservation = _NativeReservation(scope, ticket_bytes)
    var output = ctx.enqueue_create_buffer[DType.uint32](total)
    var tickets = List[UInt32](length=total, fill=0)
    try:
        ctx.enqueue_copy(counts, starts.unsafe_ptr())
        scope.record_upload(block_bytes)
        ctx.enqueue_function[scatter_row_flags](
            flags,
            counts,
            output,
            UInt32(rows),
            grid_dim=blocks,
            block_dim=TICKET_BLOCK,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(tickets.unsafe_ptr(), output)
        scope.synchronize()
        scope.record_download(ticket_bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            counts^,
            block_reservation^,
            starts^,
            output^,
            ticket_reservation^,
            tickets^,
        )
        raise error^
    _ = (counts^, block_reservation^, starts^, output^, ticket_reservation^)
    return tickets^
