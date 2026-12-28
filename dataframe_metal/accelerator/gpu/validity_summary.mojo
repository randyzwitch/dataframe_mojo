"""Evaluate total null predicates and count selected validity words."""
from std.bit import pop_count
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block
from .filter_sum import BLOCK_SIZE
from .row_selection import ReadWords, WriteWords

comptime MAX_INPUTS = 16
comptime INTERSECTION = 16
comptime UNION = 17
comptime INVERT = 18
comptime MATCH_FLAGS = 19
comptime PACKED_FLAGS = 20


def _selection_word(
    data: ReadWords,
    matches: ReadWords,
    rows: UInt32,
    words: UInt32,
    text_slots: UInt32,
    program: UInt32,
    measures: UInt32,
    i: Int,
) -> UInt32:
    # A lane represents 32 consecutive rows. Prefix the column-major
    # masks with the postfix selection program and measure slot numbers.
    var offset = Int(program + measures) + i
    var mask = UInt32(0)
    if i < Int(words):
        var stack = SIMD[DType.uint32, MAX_INPUTS](0)
        var depth = 0
        for at in range(Int(program)):
            var instruction = data[unsafe_offset=at]
            if instruction < MAX_INPUTS:
                stack[depth] = data[
                    unsafe_offset=offset + Int(instruction) * Int(words)
                ]
                depth += 1
            elif instruction >= PACKED_FLAGS and (instruction & 1) == 0:
                var slot = Int(instruction - PACKED_FLAGS) // 2
                var index = Int(text_slots * rows) + slot * Int(words) + i
                stack[depth] = matches[unsafe_offset=index]
                depth += 1
            elif instruction >= MATCH_FLAGS:
                var start = (Int(instruction - MATCH_FLAGS) // 2) * Int(rows)
                # Text kernels emit one word per row. Fold the local
                # flags in registers and keep the final lane in bounds.
                var group = UInt32(0)
                for k in range(min(32, Int(rows) - i * 32)):
                    if matches[unsafe_offset=start + i * 32 + k]:
                        group |= UInt32(1) << UInt32(k)
                stack[depth] = group
                depth += 1
            elif instruction == INVERT:
                stack[depth - 1] = ~stack[depth - 1]
            else:
                depth -= 1
                var a = stack[depth - 1]
                var b = stack[depth]
                stack[depth - 1] = (a & b) if instruction == INTERSECTION else (
                    a | b
                )
        # Tail bits must remain clear even after NOT.
        mask = UInt32.max >> (32 - min(UInt32(32), rows - UInt32(i * 32)))
        if depth:
            mask &= stack[0]
    return mask


def selection_flags(
    data: ReadWords,
    matches: ReadWords,
    rows: UInt32,
    words: UInt32,
    text_slots: UInt32,
    program: UInt32,
    output: WriteWords,
):
    var i = global_idx.x
    if i < Int(words):
        var mask = _selection_word(
            data, matches, rows, words, text_slots, program, 0, i
        )
        for bit in range(min(32, Int(rows) - i * 32)):
            output[unsafe_offset=i * 32 + bit] = (mask >> UInt32(bit)) & 1


def validity_partials(
    data: ReadWords,
    matches: ReadWords,
    rows: UInt32,
    words: UInt32,
    text_slots: UInt32,
    program: UInt32,
    measures: UInt32,
    output: WriteWords,
):
    var i = global_idx.x
    var offset = Int(program + measures) + i
    var mask = _selection_word(
        data, matches, rows, words, text_slots, program, measures, i
    )
    var base = block_idx.x * (Int(measures) + 1)
    var matched = block.sum[block_size=BLOCK_SIZE, broadcast=False](
        pop_count(mask)
    )
    if thread_idx.x == 0:
        output[unsafe_offset=base] = matched
    for field in range(Int(measures)):
        var valid = UInt32(0)
        if i < Int(words):
            var index = Int(data[unsafe_offset=Int(program) + field])
            valid = pop_count(
                mask & data[unsafe_offset=offset + index * Int(words)]
            )
        var total = block.sum[block_size=BLOCK_SIZE, broadcast=False](valid)
        if thread_idx.x == 0:
            output[unsafe_offset=base + 1 + field] = total
