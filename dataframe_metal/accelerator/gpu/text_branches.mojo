"""Evaluate nullable predicates and assemble compact UTF-8 CASE results."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block
from std.memory import Pointer
from dataframe.expr import NE
from .compound_predicate import _compare_integer
from .filter_sum import _valid
from .multi_reduce import Bytes, read_integer
from .row_selection import TICKET_BLOCK, ReadWords, WriteWords


def text_branch_ranks(
    values: Bytes,
    bits: Bytes,
    value_bit_offset: UInt32,
    validity_offset: UInt32,
    nullable: UInt32,
    tag: UInt32,
    op: UInt32,
    target: Int64,
    rows: UInt32,
    ranks: WriteWords,
    counts: WriteWords,
):
    var row = global_idx.x
    var take_then = False
    if row < Int(rows):
        # A null predicate falls through, including a null under !=.
        if nullable == 0 or _valid(bits, validity_offset, row):
            if tag == 3:
                take_then = _valid(values, value_bit_offset, row)
            else:
                var value = read_integer(values, tag, row)
                if op == UInt32(NE):
                    take_then = value != target
                else:
                    take_then = _compare_integer(value, target, op)
    var rank = block.prefix_sum[block_size=TICKET_BLOCK, exclusive=False](
        UInt32(take_then)
    )
    if row < Int(rows):
        # Inclusive count of true rows in this block, with the arm in bit 31.
        ranks[unsafe_offset=row] = rank | (UInt32(take_then) << 31)
    if thread_idx.x == TICKET_BLOCK - 1:
        counts[unsafe_offset=block_idx.x] = rank


def text_branch_bytes(
    ranks: ReadWords,
    starts: ReadWords,
    literals: Bytes,
    yes_bytes: UInt32,
    no_bytes: UInt32,
    rows: UInt32,
    offsets: Pointer[Int64, MutUntrackedOrigin],
    payload: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    if row == 0:
        offsets[] = 0
    var packed = ranks[unsafe_offset=row]
    var take_then = (packed >> 31) != 0
    var selected = starts[unsafe_offset=block_idx.x] + (packed & 0x7FFF_FFFF)
    var other = UInt32(row + 1) - selected
    var end = selected * yes_bytes + other * no_bytes
    offsets[unsafe_offset=row + 1] = Int64(end)
    var width = Int(yes_bytes) if take_then else Int(no_bytes)
    var source = 0 if take_then else Int(yes_bytes)
    for byte in range(width):
        payload[unsafe_offset=Int(end) - width + byte] = literals[
            unsafe_offset=source + byte
        ]
