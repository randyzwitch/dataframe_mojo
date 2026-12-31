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
# Zero instructions select a literal repetition. Arm counts use five bits;
# flags identify an offset table, ambiguous prefixes and an optional
# high count byte after the literal data.
comptime VARIABLE_ARMS = 0x80
comptime PREFIX_ARMS = 0x40
comptime LONG_REPEAT = 0x20
comptime REPEAT_BYTES = 4096
comptime ARM_COUNT = 0x1F
comptime CHOICE_LIMIT = 256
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
def _arm_width(
    text: Bytes, at: Int, end: Int, pattern: Bytes, arms: Int, arm: Int
) -> Int:
    var start = Int(pattern[unsafe_offset=5 + arm])
    var width = Int(pattern[unsafe_offset=6 + arm]) - start
    if width > end - at:
        return 0
    var first = 6 + arms + start
    for i in range(width):
        if text[unsafe_offset=at + i] != pattern[unsafe_offset=first + i]:
            return 0
    return width


def _choice_endpoint(
    text: Bytes,
    pos: Int,
    end: Int,
    pattern: Bytes,
    arms: Int,
    copies: Int,
    shortest: Int,
    longest: Int,
) -> Int:
    # A shorter or longer alternative may rescue a dead end. For each
    # suffix, keep its first successful endpoint relative to pos. Index
    # each layer from its minimum possible offset, so only the spread
    # (longest - shortest) * copies needs scratch. A transition advances
    # by width - shortest >= 0, allowing left-to-right updates in place.
    var endpoints = unsafe_stack_allocation[CHOICE_LIMIT + 1, UInt16]()
    var limit = min(end - pos, longest * copies)
    for at in range(copies * shortest, limit + 1):
        endpoints[unsafe_offset=at - copies * shortest] = UInt16(at)
    for depth in range(copies):
        var left = copies - 1 - depth
        var last = min(left * longest, limit - (depth + 1) * shortest)
        for at in range(left * shortest, last + 1):
            var index = at - left * shortest
            var hit = UInt16(0)
            for arm in range(arms):
                var width = _arm_width(
                    text,
                    pos + at,
                    pos + limit - depth * shortest,
                    pattern,
                    arms,
                    arm,
                )
                if width:
                    hit = endpoints[unsafe_offset=index + width - shortest]
                    if hit:
                        break
            endpoints[unsafe_offset=index] = hit
    return Int(endpoints[unsafe_offset=0])


@always_inline
def _repeat_count(pattern: Bytes, after: Int) -> Int:
    var copies = Int(pattern[unsafe_offset=3]) + 1
    if Int(pattern[unsafe_offset=1]) & LONG_REPEAT:
        copies += Int(pattern[unsafe_offset=after]) << 8
    return copies


def _variable_choice(
    text: Bytes, start: Int, end: Int, pattern: Bytes, op: Int
) -> UInt64:
    var mode = Int(pattern[unsafe_offset=1])
    var arms = mode & ARM_COUNT
    var longest = Int(pattern[unsafe_offset=2]) + 1
    var copies = _repeat_count(
        pattern, 6 + arms + Int(pattern[unsafe_offset=5 + arms])
    )
    var shortest = Int(pattern[unsafe_offset=4]) + 1
    var pos = start
    var count = UInt64(0)
    while pos <= end - shortest * copies:
        # Try the ordered path first. With prefix-free alternatives
        # there is at most one path, even when widths differ.
        var at = pos
        var consumed = 0
        while consumed < copies:
            var width = 0
            for arm in range(arms):
                width = _arm_width(text, at, end, pattern, arms, arm)
                if width:
                    break
            if not width:
                break
            at += width
            consumed += 1
        var size = at - pos if consumed == copies else 0
        if not size and consumed and mode & PREFIX_ARMS:
            size = _choice_endpoint(
                text, pos, end, pattern, arms, copies, shortest, longest
            )
        if size:
            if op == STR_CONTAINS:
                return 1
            if op == STR_FIND:
                return UInt64(pos - start)
            count += 1
            pos += size
        else:
            pos += 1
    return UInt64(UInt32.max) if op == STR_FIND else count


def _repeat_choice(
    text: Bytes, start: Int, end: Int, pattern: Bytes, op: Int
) -> UInt64:
    if Int(pattern[unsafe_offset=1]) & VARIABLE_ARMS:
        return _variable_choice(text, start, end, pattern, op)
    # An arm is a complete UTF-8 literal and every arm has the same byte
    # width. All successful paths therefore share both match endpoints.
    var arms = Int(pattern[unsafe_offset=1]) & ARM_COUNT
    var width = 1 + Int(pattern[unsafe_offset=2])
    var length = width * _repeat_count(pattern, PATTERN_HEADER + arms * width)
    var count = UInt64(0)
    var pos = start
    while pos <= end - length:
        var at = pos
        while at < pos + length:
            var matched = False
            for arm in range(arms):
                var first = PATTERN_HEADER + arm * width
                var i = 0
                while (
                    i < width
                    and text[unsafe_offset=at + i]
                    == pattern[unsafe_offset=first + i]
                ):
                    i += 1
                if i == width:
                    matched = True
                    break
            if not matched:
                break
            at += width
        if at == pos + length:
            if op == STR_CONTAINS:
                return 1
            if op == STR_FIND:
                return UInt64(pos - start)
            count += 1
            pos = at
        else:
            # Every shorter suffix of a one-byte run would encounter
            # the same mismatch. Wider arms may match at another alignment.
            pos = at + 1 if width == 1 else pos + 1
    return UInt64(UInt32.max) if op == STR_FIND else count


@always_inline
def _run[
    capture: Bool, all_matches: Bool = False, output_type: DType = DType.uint32
](
    text: Bytes,
    start: Int,
    end: Int,
    pattern: Bytes,
    op: Int,
    slot: UInt32,
    output: Pointer[Scalar[output_type], MutUntrackedOrigin],
    row: Int,
) -> UInt64:
    comptime if not capture and not all_matches:
        if not pattern[unsafe_offset=0]:
            return _repeat_choice(text, start, end, pattern, op)
    # Failure is zero and a split takes its first successful branch.
    # Normal states hold the non-overlapping count or max for an empty
    # success. Capture states hold two one-based byte positions. An
    # unset endpoint is all ones, including both for an absent group.
    comptime State = Scalar[DType.uint64 if capture else DType.uint32]
    var states = unsafe_stack_allocation[2 * PROGRAM_LIMIT, State]()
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
    var selected = UInt64.max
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
            var result = State(0)
            if code == CONSUME:
                if accepts & (UInt64(1) << UInt64(pc)):
                    result = states[unsafe_offset=next + target]
                    comptime if not capture:
                        if result == State.max:
                            result = State(1 + continued)
            elif code == ACCEPT:
                result = State.max
            elif code == BRANCH:
                result = states[unsafe_offset=cur + target]
                if not result:
                    var other = Int(pattern[unsafe_offset=at + 2])
                    result = states[unsafe_offset=cur + other]
            elif code == PASS or (
                code == ASSERT_AT and (_word(pattern, at + 2) & context) != 0
            ):
                result = states[unsafe_offset=cur + target]
                comptime if capture:
                    if result and code == PASS:
                        # Traversing in reverse encounters the last
                        # participating repetition first. An earlier
                        # repetition must not replace either endpoint.
                        var tag = _word(pattern, at + 2)
                        var offset = UInt64(pos - start + 1)
                        if tag == slot and UInt32(result) == UInt32.max:
                            result = State(
                                (UInt64(result) & 0xFFFFFFFF00000000) | offset
                            )
                        elif (
                            tag == slot + 1
                            and UInt32(UInt64(result) >> 32) == UInt32.max
                        ):
                            result = State(
                                (UInt64(result) & 0xFFFFFFFF) | (offset << 32)
                            )
            states[unsafe_offset=cur + pc] = result
        var answer = states[unsafe_offset=cur + entry]
        comptime if all_matches:
            # Row i starts at byte offset + i so it owns a final boundary
            # even when the next row starts at the same byte offset.
            if slot == 1:
                output[unsafe_offset=pos + row] = Scalar[output_type](
                    UInt64(answer) >> 32
                )
            else:
                output[unsafe_offset=2 * (pos + row)] = Scalar[output_type](
                    answer
                )
                output[unsafe_offset=2 * (pos + row) + 1] = Scalar[output_type](
                    UInt64(answer) >> 32
                )
        elif capture:
            if answer:
                selected = UInt64(answer)
        else:
            if answer:
                if op == STR_CONTAINS:
                    return 1
                found = UInt32(pos - start)
            # The iterator suppresses an empty match immediately after the
            # previous match. In that case resume at the next scalar boundary.
            if answer == State.max:
                continued = search
                search += 1
            else:
                if answer:
                    search = UInt32(answer)
                continued = search
        if pos == start:
            break
        accepts = UInt64(_word(pattern, symbol + 4)) | (
            UInt64(_word(pattern, symbol + 8)) << 32
        )
        pos = prev
        right = left
        cur = next
    comptime if capture:
        return selected
    else:
        return UInt64(found if op == STR_FIND else search)


def row_regex_flags(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Bytes,
    indices: Pointer[Int64, UntrackedOrigin[mut=False]],
    programs: Bytes,
    rows: UInt32,
    flags: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var at = indices[unsafe_offset=row]
    if at < 0:
        flags[unsafe_offset=row] = 2
        return
    var start = Int(offsets[unsafe_offset=row] - offsets[])
    var end = Int(offsets[unsafe_offset=row + 1] - offsets[])
    flags[unsafe_offset=row] = UInt8(
        _run[False, False, DType.uint8](
            data,
            start,
            end,
            programs.unsafe_offset(Int(at)),
            STR_CONTAINS,
            0,
            flags,
            row,
        )
    )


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
    var value = UInt32(
        _run[False](
            data,
            Int(left - base),
            Int(right - base),
            pattern,
            op,
            0,
            output,
            row,
        )
    )
    if op == STR_CONTAINS and (options & 4):
        value ^= 1
    output[unsafe_offset=row] = value


def regex_captures(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Bytes,
    valid: Bytes,
    pattern: Bytes,
    rows: UInt32,
    options: UInt32,
    size: Int64,
    first_group: UInt32,
    fields: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    # Each lane follows the same prioritized program for one requested
    # field. Adding captures does not increase per-thread state.
    var i = global_idx.x
    if i >= Int(rows) * Int(fields):
        return
    var row = i // Int(fields)
    output[unsafe_offset=2 * i] = UInt32.max
    output[unsafe_offset=2 * i + 1] = UInt32.max
    if options & 8 and not _valid(valid, (options >> 4) & 7, row):
        return
    var base = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < base or right < left or right - base > size:
        return
    var group = first_group + UInt32(i % Int(fields))
    var selected = _run[True](
        data,
        Int(left - base),
        Int(right - base),
        pattern,
        0,
        2 * group + 1,
        output,
        row,
    )
    output[unsafe_offset=2 * i] = UInt32(selected)
    output[unsafe_offset=2 * i + 1] = UInt32(selected >> 32)


def regex_matches(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Bytes,
    valid: Bytes,
    pattern: Bytes,
    rows: UInt32,
    options: UInt32,
    size: Int64,
    group_start: UInt32,
    lanes: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var lane = global_idx.x
    if lane >= Int(rows) * Int(lanes):
        return
    var row = lane // Int(lanes)
    var field = lane % Int(lanes)
    var base = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < base or right < left or right - base > size:
        return
    var start = Int(left - base)
    var end = Int(right - base)
    var at = start + row
    if field:
        # Each extra lane runs the same priority rules and selects one
        # capture at every possible start. Only the first lane chooses
        # non-overlapping starts, independently of capture participation.
        var group = UInt32(pattern[unsafe_offset=Int(group_start) + field - 1])
        var plane = (2 * field - 1) * (Int(rows) + Int(size))
        var pairs = output.unsafe_offset(plane)
        for i in range(2 * (end - start + 1)):
            pairs[unsafe_offset=2 * at + i] = 0
        if options & 8 and not _valid(valid, (options >> 4) & 7, row):
            return
        _ = _run[True, True](
            data, start, end, pattern, 0, 2 * group + 1, pairs, row
        )
        return
    # Zero continuation bytes and null rows as well as failed starts.
    for i in range(end - start + 1):
        output[unsafe_offset=at + i] = 0
    if options & 8 and not _valid(valid, (options >> 4) & 7, row):
        return
    _ = _run[True, True](data, start, end, pattern, 0, 1, output, row)
    # The reverse pass picks the highest-priority match at each start.
    # Walk forward once to consume non-overlapping matches. Suppress an
    # empty match immediately following a previous match at that boundary.
    var last = -1
    for i in range(end - start + 1):
        var stop = Int(output[unsafe_offset=at + i]) - 1
        if stop < 0:
            continue
        if i < last or stop == last:
            output[unsafe_offset=at + i] = 0
        else:
            last = stop
