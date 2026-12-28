"""Stable row-ticket compaction and final materialization of selected rows."""
from max.gpu.host import DeviceBuffer, DeviceContext
from dataframe import DataFrame
from dataframe.kernels.compact_gather import take_compact
from .accelerator.gpu.query_scope import Scope, checked_mul
from .accelerator.gpu.row_selection import (
    TICKET_BLOCK,
    row_flag_counts,
    scan_ticket_counts,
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
    var previous = -1
    for ticket in tickets:
        var row = Int(ticket)
        if row >= frame.height() or (ordered and row <= previous):
            raise Error(
                "Metal output row ticket is outside its bounds or order"
            )
        previous = row
    var columns = take_compact(frame._columns, tickets, ordered)
    return DataFrame(columns^, height=len(tickets))


def compact_row_flags[
    packed: Bool = False
](
    ctx: DeviceContext,
    scope: Scope,
    flags: DeviceBuffer[DType.uint32],
    rows: Int,
    *,
    device_scan: Optional[Bool] = None,
) raises -> List[UInt32]:
    """Compact nonzero input flags; read back the selected count or block counts before tickets."""
    if (
        rows < 0
        or rows > Int(UInt32.max)
        or rows > len(flags) * (32 if packed else 1)
    ):
        raise Error("Metal row flags do not cover the logical input")
    if rows == 0:
        return List[UInt32]()
    var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
    var block_bytes = checked_mul(4, blocks)
    # One extra launch costs more than the CPU scan for short selections.
    # Reuse the count allocation for offsets only on large inputs when
    # even a full output fits with the two additional result words.
    var memory = scope.info()
    var use_device = device_scan.or_else(blocks >= 16384) and (
        memory[2] < 0
        or memory[2] - memory[0] >= block_bytes + 8 + checked_mul(4, rows)
    )
    var words = blocks
    if use_device:
        words += 2
    var block_reservation = _NativeReservation(scope, checked_mul(4, words))
    var counts = ctx.enqueue_create_buffer[DType.uint32](words)
    var starts = List[UInt32](length=2 if use_device else blocks, fill=0)
    try:
        ctx.enqueue_function[row_flag_counts[packed]](
            flags, counts, UInt32(rows), grid_dim=blocks, block_dim=TICKET_BLOCK
        )
        scope.record_launches(1)
        if use_device:
            ctx.enqueue_function[scan_ticket_counts](
                counts, UInt32(rows), grid_dim=1, block_dim=TICKET_BLOCK
            )
            scope.record_launches(1)
            ctx.enqueue_copy(
                starts.unsafe_ptr(),
                counts.create_sub_buffer[DType.uint32](blocks, 2),
            )
        else:
            ctx.enqueue_copy(starts.unsafe_ptr(), counts)
        scope.synchronize()
        scope.record_download(4 * len(starts))
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (starts^, counts^, block_reservation^)
        raise error^
    var total = 0
    if use_device:
        total = Int(starts[0])
        if starts[1] != 0 or total > rows:
            raise Error("Invalid Metal selection block count")
    else:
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
        if not use_device:
            ctx.enqueue_copy(counts, starts.unsafe_ptr())
            scope.record_upload(block_bytes)
        ctx.enqueue_function[scatter_row_flags[packed]](
            flags,
            counts,
            output,
            UInt32(rows),
            UInt32(0),
            UInt32(total),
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
