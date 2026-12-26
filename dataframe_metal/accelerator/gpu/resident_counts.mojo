"""Count selected and valid rows without reading snapshot values."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block
from std.memory import Pointer
from .row_selection import ReadWords
from .resident_text import MISSING_BYTE_RANGE
from .filter_sum import BLOCK_SIZE, _valid


def count_resident_rows(
    valid: Pointer[UInt8, UntrackedOrigin[mut=False]],
    directory: ReadWords,
    selected: ReadWords,
    rows: UInt32,
    stride: UInt32,
    offset: UInt32,
    flags: UInt32,
    output: Pointer[UInt64, MutUntrackedOrigin],
):
    # A snapshot has fewer than 2^31 rows. The lower half cannot carry
    # into the upper half, even when every selected row is valid.
    var counts = UInt64(0)
    var row = global_idx.x
    while row < Int(rows):
        var keep = True
        if flags & 8:
            keep = Bool(
                selected[unsafe_offset=row >> 5]
                & (UInt32(1) << UInt32(row & 31))
            )
        elif flags & 4:
            keep = Bool(selected[unsafe_offset=row])
        if keep:
            counts += UInt64(1) << 32
            var present = True
            if flags & 1:
                present = _valid(valid, offset, row)
            elif flags & 2:
                present = (
                    directory[unsafe_offset=Int(offset) + row]
                    & MISSING_BYTE_RANGE
                ) == 0
            counts += UInt64(present)
        row += Int(stride)
    var total = block.sum[block_size=BLOCK_SIZE, broadcast=False](counts)
    if thread_idx.x == 0:
        output[unsafe_offset=block_idx.x] = total
