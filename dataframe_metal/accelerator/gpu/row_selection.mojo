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
](
    flags: ReadWords,
    starts: ReadWords,
    tickets: WriteWords,
    rows: UInt32,
    first: UInt32,
    capacity: UInt32,
):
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
        var rank = starts[unsafe_offset=block_idx.x] + index
        if rank >= first and rank - first < capacity:
            tickets[unsafe_offset=Int(rank - first)] = UInt32(row)


def scan_ticket_counts(counts: WriteWords, rows: UInt32):
    """One group scans contiguous runs, then replaces their counts in place."""
    var blocks = (Int(rows) + TICKET_BLOCK - 1) // TICKET_BLOCK
    var width = (blocks + TICKET_BLOCK - 1) // TICKET_BLOCK
    var begin = thread_idx.x * width
    var stop = min(begin + width, blocks)
    # Valid counts sum to at most UInt32.max. Each invalid block instead
    # contributes one to the high word, with at most 2**24 blocks.
    var subtotal = UInt64(0)
    for i in range(begin, stop):
        var value = counts[unsafe_offset=i]
        if Int(value) > min(TICKET_BLOCK, Int(rows) - i * TICKET_BLOCK):
            subtotal += UInt64(1) << 32
        else:
            subtotal += UInt64(value)
    var end = block.prefix_sum[block_size=TICKET_BLOCK, exclusive=False](
        subtotal
    )
    var start = UInt32(end - subtotal)
    for i in range(begin, stop):
        var count = counts[unsafe_offset=i]
        counts[unsafe_offset=i] = start
        start += count
    if thread_idx.x == TICKET_BLOCK - 1:
        counts[unsafe_offset=blocks] = UInt32(end)
        counts[unsafe_offset=blocks + 1] = UInt32(end >> 32)
