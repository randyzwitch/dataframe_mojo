"""Block counts and stable scatter for device-produced selection flags."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block
from std.memory import Pointer

comptime TICKET_BLOCK = 256
comptime ReadWords = Pointer[UInt32, UntrackedOrigin[mut=False]]
comptime WriteWords = Pointer[UInt32, MutUntrackedOrigin]


def row_flag_counts(flags: ReadWords, counts: WriteWords, rows: UInt32):
    var row = global_idx.x
    var selected = UInt32(0)
    if row < Int(rows):
        selected = UInt32(flags[unsafe_offset=row] != 0)
    var count = block.sum[block_size=TICKET_BLOCK, broadcast=False](selected)
    if thread_idx.x == 0:
        counts[unsafe_offset=block_idx.x] = count


def scatter_row_flags(
    flags: ReadWords, starts: ReadWords, tickets: WriteWords, rows: UInt32
):
    var row = global_idx.x
    var selected = UInt32(0)
    if row < Int(rows):
        selected = UInt32(flags[unsafe_offset=row] != 0)
    var index = block.prefix_sum[block_size=TICKET_BLOCK, exclusive=True](
        selected
    )
    if selected != 0:
        tickets[
            unsafe_offset=Int(starts[unsafe_offset=block_idx.x] + index)
        ] = UInt32(row)
