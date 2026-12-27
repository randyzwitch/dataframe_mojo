"""Build byte offsets and copy selected resident string or binary rows."""
from max.gpu import global_idx, thread_idx
from max.gpu.primitives import block
from std.memory import Pointer
from .topk import CLASS_BIT, NO_TICKET
from .row_selection import TICKET_BLOCK, ReadWords, WriteWords

comptime MISSING_BYTE_RANGE = UInt32(0x80000000)
comptime BYTE_POSITION = UInt32(0x7FFFFFFF)


def text_selection_offsets(
    directory: ReadWords,
    ids: ReadWords,
    start: UInt32,
    rows: UInt32,
    count: UInt32,
    payload_size: UInt32,
    selected: WriteWords,
):
    # One group processes a bounded page (at most 65,536 distinct tickets).
    # Each lane scans a contiguous run. An invalid ticket sets the high word.
    var width = (Int(count) + TICKET_BLOCK - 1) // TICKET_BLOCK
    var begin = thread_idx.x * width
    var end = min(Int(count), begin + width)
    var total = UInt64(0)
    for i in range(begin, end):
        var ticket = ids[unsafe_offset=i]
        var row = Int(ticket & ~CLASS_BIT)
        if ticket == NO_TICKET or row >= Int(rows):
            selected[unsafe_offset=i] = 0
            total += UInt64(1) << 32
            continue
        row += Int(start)
        var first = directory[unsafe_offset=row]
        var last = directory[unsafe_offset=row + 1] & BYTE_POSITION
        var pos = first & BYTE_POSITION
        if (
            last < pos
            or last > payload_size
            or (first & MISSING_BYTE_RANGE and last != pos)
        ):
            selected[unsafe_offset=i] = 0
            total += UInt64(1) << 32
            continue
        var length = last - pos
        selected[unsafe_offset=i] = length | (first & MISSING_BYTE_RANGE)
        total += UInt64(length)
    var stop = block.prefix_sum[block_size=TICKET_BLOCK, exclusive=False](total)
    var prefix = UInt32(stop - total)
    for i in range(begin, end):
        var item = selected[unsafe_offset=i]
        selected[unsafe_offset=i] = prefix | (item & MISSING_BYTE_RANGE)
        prefix += item & BYTE_POSITION
    if thread_idx.x == TICKET_BLOCK - 1:
        selected[unsafe_offset=Int(count)] = (
            UInt32(stop) if stop <= UInt64(BYTE_POSITION) else UInt32.max
        )


def copy_selected_text(
    directory: ReadWords,
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    ids: ReadWords,
    start: UInt32,
    selected: ReadWords,
    count: UInt32,
    first_byte: UInt32,
    last_byte: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    # The offset pass validates every ticket before this launch.
    var i = global_idx.x // 32
    if i >= Int(count):
        return
    var row = Int(start) + Int(ids[unsafe_offset=i] & ~CLASS_BIT)
    var source = Int(directory[unsafe_offset=row] & BYTE_POSITION)
    var left = Int(selected[unsafe_offset=i] & BYTE_POSITION)
    var right = Int(selected[unsafe_offset=i + 1] & BYTE_POSITION)
    var pos = max(left, Int(first_byte)) + global_idx.x % 32
    while pos < min(right, Int(last_byte)):
        output[unsafe_offset=pos - Int(first_byte)] = data[
            unsafe_offset=source + (pos - left)
        ]
        pos += 32
