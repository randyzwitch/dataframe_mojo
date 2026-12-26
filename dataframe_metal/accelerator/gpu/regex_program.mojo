"""Evaluate a bounded regex program from the last scalar to the first."""
from max.gpu import global_idx
from std.memory import Pointer, unsafe_stack_allocation
from dataframe.expr import STR_FIND, STR_CONTAINS
from .filter_sum import _valid

comptime PROGRAM_LIMIT = 64
comptime ACCEPT = 1
comptime CONSUME = 2
comptime BRANCH = 3
comptime ASSERT_AT = 4
comptime PASS = 5
comptime REJECT = 6
comptime NO_CHAR = 4
comptime INSTRUCTION_BYTES = 6
comptime INTERVAL_BYTES = 12
comptime PATTERN_HEADER = 4
comptime Bytes = Pointer[UInt8, UntrackedOrigin[mut=False]]


@always_inline
def _word(data: Bytes, at: Int) -> UInt32:
    var word = UInt32(data[unsafe_offset=at])
    for j in range(1, 4):
        word |= UInt32(data[unsafe_offset=at + j]) << UInt32(8 * j)
    return word


@always_inline
def _symbol(pattern: Bytes, table: Int, intervals: Int, cp: Int) -> Int:
    # The first cut is U+0000. Locate the last cut at or below cp.
    var lo = 0
    var hi = intervals
    while lo + 1 < hi:
        var mid = (lo + hi) >> 1
        var key = _word(pattern, table + mid * INTERVAL_BYTES) & 0xFFFFFF
        if Int(key) <= cp:
            lo = mid
        else:
            hi = mid
    return table + lo * INTERVAL_BYTES


@always_inline
def _run(text: Bytes, start: Int, end: Int, pattern: Bytes, op: Int) -> UInt32:
    # Each state stores failure (zero), success without consuming input
    # (max), or the number of non-overlapping matches including the
    # selected nonempty match and all matches after it. A split takes the
    # first successful branch, preserving priority and greedy/lazy order.
    var states = unsafe_stack_allocation[2 * PROGRAM_LIMIT, UInt32]()
    var n = Int(pattern[unsafe_offset=0])
    var entry = Int(pattern[unsafe_offset=1])
    var cuts = Int(pattern[unsafe_offset=2]) + (
        Int(pattern[unsafe_offset=3]) << 8
    )
    var table = PATTERN_HEADER + n * INSTRUCTION_BYTES
    var cur = 0
    var pos = end
    var right = NO_CHAR
    var accepts = UInt64(0)
    var search = UInt32(0)
    var continued = UInt32(0)
    var found = UInt32.max
    while True:
        var prev = pos
        var left = NO_CHAR
        var symbol = 0
        if pos > start:
            prev -= 1
            while prev > start and (text[unsafe_offset=prev] & 0xC0) == 0x80:
                prev -= 1
            var cp = Int(text[unsafe_offset=prev])
            if pos - prev > 1:
                cp &= 127 >> (pos - prev)
                for j in range(prev + 1, pos):
                    cp = (cp << 6) | Int(text[unsafe_offset=j] & 63)
            symbol = _symbol(pattern, table, cuts, cp)
            left = Int(pattern[unsafe_offset=symbol + 3])
        var context = UInt32(1) << UInt32(left * 5 + right)
        var next = PROGRAM_LIMIT - cur
        for pc in range(n):
            var at = PATTERN_HEADER + INSTRUCTION_BYTES * pc
            var code = Int(pattern[unsafe_offset=at])
            var target = Int(pattern[unsafe_offset=at + 1])
            var result = UInt32(0)
            if code == CONSUME:
                if accepts & (UInt64(1) << UInt64(pc)):
                    result = states[unsafe_offset=next + target]
                    if result == UInt32.max:
                        result = 1 + continued
            elif code == ACCEPT:
                result = UInt32.max
            elif code == BRANCH:
                result = states[unsafe_offset=cur + target]
                if not result:
                    var other = Int(pattern[unsafe_offset=at + 2])
                    result = states[unsafe_offset=cur + other]
            elif code == PASS or (
                code == ASSERT_AT and (_word(pattern, at + 2) & context) != 0
            ):
                result = states[unsafe_offset=cur + target]
            states[unsafe_offset=cur + pc] = result
        var answer = states[unsafe_offset=cur + entry]
        if answer:
            if op == STR_CONTAINS:
                return 1
            found = UInt32(pos - start)
        # The iterator suppresses an empty match immediately after the
        # previous match. In that case resume at the next scalar boundary.
        if answer == UInt32.max:
            continued = search
            search += 1
        else:
            if answer:
                search = answer
            continued = search
        if pos == start:
            break
        accepts = UInt64(_word(pattern, symbol + 4)) | (
            UInt64(_word(pattern, symbol + 8)) << 32
        )
        pos = prev
        right = left
        cur = next
    return found if op == STR_FIND else search


def regex_flags(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Bytes,
    valid: Bytes,
    pattern: Bytes,
    rows: UInt32,
    options: UInt32,
    size: Int64,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    output[unsafe_offset=row] = 0
    if options & 8 and not _valid(valid, (options >> 4) & 7, row):
        return
    var base = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < base or right < left or right - base > size:
        return
    var op = Int(options >> 8)
    var value = _run(data, Int(left - base), Int(right - base), pattern, op)
    if op == STR_CONTAINS and (options & 4):
        value ^= 1
    output[unsafe_offset=row] = value
