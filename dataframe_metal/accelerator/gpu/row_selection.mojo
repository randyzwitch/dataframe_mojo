"""Block counts and stable scatter for device-produced selection flags."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block
from std.bit import pop_count
from std.memory import Pointer

comptime TICKET_BLOCK = 256
comptime ReadWords = Pointer[UInt32, UntrackedOrigin[mut=False]]
comptime WriteWords = Pointer[UInt32, MutUntrackedOrigin]


def row_flag_counts[
    packed: Bool = False
](flags: ReadWords, counts: WriteWords, rows: UInt32):
    var row = global_idx.x
    var selected = UInt32(0)
    comptime if packed:
        var word = block_idx.x * (TICKET_BLOCK // 32) + thread_idx.x
        var first = word * 32
        if thread_idx.x < TICKET_BLOCK // 32 and first < Int(rows):
            var bits = flags[unsafe_offset=word]
            if first + 32 > Int(rows):
                bits &= UInt32.max >> UInt32(first + 32 - Int(rows))
            selected = pop_count(bits)
    else:
        if row < Int(rows):
            selected = UInt32(flags[unsafe_offset=row] != 0)
    var count = block.sum[block_size=TICKET_BLOCK, broadcast=False](selected)
    if thread_idx.x == 0:
        counts[unsafe_offset=block_idx.x] = count


def scatter_row_flags[
    packed: Bool = False
](flags: ReadWords, starts: ReadWords, tickets: WriteWords, rows: UInt32):
    var row = global_idx.x
    var selected = UInt32(0)
    if row < Int(rows):
        comptime if packed:
            selected = (flags[unsafe_offset=row // 32] >> UInt32(row % 32)) & 1
        else:
            selected = UInt32(flags[unsafe_offset=row] != 0)
    var index = block.prefix_sum[block_size=TICKET_BLOCK, exclusive=True](
        selected
    )
    if selected != 0:
        tickets[
            unsafe_offset=Int(starts[unsafe_offset=block_idx.x] + index)
        ] = UInt32(row)
