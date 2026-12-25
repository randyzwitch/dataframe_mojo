"""Submit a stable indirect sort of resident comparison planes."""
from max.gpu.host import DeviceBuffer
from .accelerator.gpu.lexicographic_sort import (
    SORT_TILE,
    merge_ticket_runs,
    sort_ticket_tiles,
)
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.target import METAL_TARGET, MetalContext


comptime MERGE_TICKETS_PER_THREAD = 8


def _retained(rows: Int, width: Int, limit: Int) -> Int:
    # Full source runs keep min(width, limit) tickets; a final short run
    # keeps only the rows that really exist. This is always <= rows.
    return (rows // width) * min(width, limit) + min(rows % width, limit)


def ticket_capacity(rows: Int, limit: Int) -> Int:
    return _retained(rows, SORT_TILE, limit)


def sort_tickets[
    C: DType = DType.uint64
](
    ctx: MetalContext,
    scope: Scope,
    codes: DeviceBuffer[C],
    rows: Int,
    planes: Int,
    limit: Int,
    first: DeviceBuffer[DType.uint32],
    second: DeviceBuffer[DType.uint32],
) raises -> DeviceBuffer[DType.uint32]:
    """Enqueue the sort; the caller retains inputs and both scratch owners until sync."""
    comptime if not METAL_TARGET:
        raise Error("Metal ticket sort requires an Apple compilation target")
    else:
        if (
            rows < 1
            or rows > Int(UInt32.max)
            or planes < 1
            or planes > Int(UInt32.max)
            or limit < 1
            or limit > rows
            or len(codes) // rows < planes
            or len(first) < ticket_capacity(rows, limit)
            or len(second) < ticket_capacity(rows, limit)
        ):
            raise Error("Invalid Metal ticket sort geometry")
        var width = SORT_TILE
        var current = first.copy()
        var next = second.copy()
        ctx.enqueue_function[sort_ticket_tiles[C]](
            codes,
            UInt32(rows),
            UInt32(planes),
            UInt32(min(width, limit)),
            current,
            grid_dim=(rows + width - 1) // width,
            block_dim=SORT_TILE,
        )
        scope.record_launches(1)
        while width < rows:
            var count = _retained(rows, 2 * width, limit)
            var stride = min(2 * width, limit)
            var workers = (
                count
                // stride
                * (
                    (stride + MERGE_TICKETS_PER_THREAD - 1)
                    // MERGE_TICKETS_PER_THREAD
                )
                + (count % stride + MERGE_TICKETS_PER_THREAD - 1)
                // MERGE_TICKETS_PER_THREAD
            )
            ctx.enqueue_function[
                merge_ticket_runs[MERGE_TICKETS_PER_THREAD, C]
            ](
                codes,
                current,
                UInt32(rows),
                UInt32(planes),
                UInt32(width),
                UInt32(limit),
                UInt32(count),
                next,
                grid_dim=(workers + SORT_TILE - 1) // SORT_TILE,
                block_dim=SORT_TILE,
            )
            scope.record_launches(1)
            swap(current, next)
            width *= 2
        return current^
