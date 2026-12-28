"""Byte-exact literal predicates on Arrow large_utf8 windows."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid
from dataframe.expr import (
    STR_IS_IN,
    STR_CONTAINS_ANY,
    STR_CONTAINS,
    STR_FIND,
    STR_COUNT_MATCHES,
    EQ,
    LT,
    LE,
    GT,
    GE,
)

comptime Bytes = Pointer[UInt8, UntrackedOrigin[mut=False]]


@always_inline
def _compare(
    data: Bytes, start: Int, length: Int, literal: Bytes, at: Int, width: Int
) -> Int:
    for i in range(min(length, width)):
        var a = data[unsafe_offset=start + i]
        var b = literal[unsafe_offset=at + i]
        if a != b:
            return -1 if a < b else 1
    return length - width


@always_inline
def _ascii_lower(byte: UInt8) -> UInt8:
    return byte + 32 if byte >= 65 and byte <= 90 else byte


@always_inline
def _matches_set(
    data: Bytes,
    start: Int,
    length: Int,
    literal: Bytes,
    width: Int,
    substring: Bool,
    fold: Bool,
) -> Bool:
    # Both operations receive the same bounded length-prefixed payload.
    var at = 0
    while at < width:
        var n = 0
        while at < width:
            var digit = Int(literal[unsafe_offset=at])
            at += 1
            if digit == 58:
                break
            if digit < 48 or digit > 57:
                return False
            n = n * 10 + digit - 48
            if n > width:
                return False
        if n > width - at:
            return False
        if substring and n <= length:
            if n == 0:
                return True
            for pos in range(length - n + 1):
                var matched = True
                for i in range(n):
                    var x = data[unsafe_offset=start + pos + i]
                    var y = literal[unsafe_offset=at + i]
                    if fold:
                        x = _ascii_lower(x)
                        y = _ascii_lower(y)
                    if x != y:
                        matched = False
                        break
                if matched:
                    return True
        elif (
            not substring
            and n == length
            and _compare(data, start, length, literal, at, n) == 0
        ):
            return True
        at += n
    return False


@always_inline
def _u16(data: Bytes, at: Int) -> Int:
    return Int(data[unsafe_offset=at]) | (Int(data[unsafe_offset=at + 1]) << 8)


@always_inline
def _u24(data: Bytes, at: Int) -> Int:
    return _u16(data, at) | (Int(data[unsafe_offset=at + 2]) << 16)


@always_inline
def _class_step(
    data: Bytes, at: Int, end: Int, literal: Bytes, ranges: Int
) -> Int:
    """UTF-8 width of a matching scalar or zero for a miss."""
    var b = Int(data[unsafe_offset=at])
    if b < 128:
        return Int(
            Bool(
                literal[unsafe_offset=3 + (b >> 3)] & (UInt8(1) << UInt8(b & 7))
            )
        )
    if not ranges or b < 192:
        return 0
    var size = 2 if b < 224 else (3 if b < 240 else 4)
    if at + size > end:
        return 0
    var cp = b & (127 >> size)
    for j in range(1, size):
        cp = (cp << 6) | Int(data[unsafe_offset=at + j] & 63)
    var lo = 0
    var hi = ranges
    while lo < hi:
        var mid = (lo + hi) >> 1
        var offset = 25 + mid * 6
        if cp < _u24(literal, offset):
            hi = mid
        elif cp > _u24(literal, offset + 3):
            lo = mid + 1
        else:
            return size
    return 0


@always_inline
def _class_result(
    data: Bytes,
    start: Int,
    end: Int,
    literal: Bytes,
    width: Int,
    op: Int,
) -> UInt32:
    # The optional extension holds positive minimum, maximum (zero for
    # unbounded), and the number of pairs of three-byte scalar endpoints.
    var prefix = Int(literal[unsafe_offset=0])
    var flags = literal[unsafe_offset=2]
    var lower = 1
    var upper = 0 if flags & 1 else 1
    var ranges = 0
    var body = 19
    if flags & 8:
        lower = _u16(literal, 19)
        upper = _u16(literal, 21)
        ranges = _u16(literal, 23)
        body = 25 + 6 * ranges
    var suffix = width - body - prefix
    var count = UInt32(0)
    var pos = start
    while pos < end - prefix - suffix:
        if flags & 2 and pos != start:
            break
        if prefix and _compare(data, pos, prefix, literal, body, prefix) != 0:
            pos += 1
            continue
        var first = pos + prefix
        var stop = first
        var seen = 0
        var matched = -1
        while stop < end and (not upper or seen < upper):
            var step = _class_step(data, stop, end, literal, ranges)
            if not step:
                break
            stop += step
            seen += 1
            if seen < lower or stop + suffix > end:
                continue
            if flags & 4 and stop + suffix != end:
                continue
            # A literal suffix can begin inside the run. Remember the
            # last valid end for a greedy count and the first for lazy.
            # Find and contains only need the leftmost starting byte.
            if (
                not suffix
                or _compare(data, stop, suffix, literal, body + prefix, suffix)
                == 0
            ):
                if op == STR_FIND:
                    return UInt32(pos - start)
                if op == STR_CONTAINS:
                    return 1
                matched = stop + suffix
                if flags & 16:
                    break
        if matched >= 0:
            count += 1
            pos = matched
        elif not seen or (upper and seen == upper):
            # A later start can reach beyond a finite repetition limit.
            pos += 1
        else:
            # An exhausted run cannot admit another end by starting
            # inside it. Retain prefixes ending at the next scalar.
            pos = stop - prefix
    return UInt32.max if op == STR_FIND else count


@always_inline
def _regex_result(
    data: Bytes,
    start: Int,
    end: Int,
    literal: Bytes,
    width: Int,
    op: Int,
) -> UInt32:
    # A literal prefix (including the required occurrences of a repeated
    # scalar or terminal literal group), then one non-LF scalar or zero or more extra copies, then
    # a literal suffix. We only inspect complete UTF-8 scalars.
    var prefix = Int(literal[unsafe_offset=0])
    var atom = Int(literal[unsafe_offset=1])
    var suffix = width - 2 - prefix
    var pos = start
    var count = UInt32(0)
    while pos <= end - prefix - suffix:
        if prefix and _compare(data, pos, prefix, literal, 2, prefix) != 0:
            pos += 1
            continue
        var after = pos + prefix
        if atom:
            while (
                after <= end - atom
                and _compare(
                    data, after, atom, literal, 2 + prefix - atom, atom
                )
                == 0
            ):
                after += atom
        else:
            if after == end:
                break
            var lead = data[unsafe_offset=after]
            if lead == 10 or (lead & 0xC0) == 0x80:
                pos += 1
                continue
            after += 1
            while after < end and (data[unsafe_offset=after] & 0xC0) == 0x80:
                after += 1
        if (
            after <= end - suffix
            and _compare(data, after, suffix, literal, 2 + prefix, suffix) == 0
        ):
            if op == STR_FIND:
                return UInt32(pos - start)
            if op == STR_CONTAINS:
                return 1
            count += 1
            pos = after + suffix
        elif atom:
            # Starts whose required prefix would end in this same run
            # reach the same failed suffix. Preserve overlapping prefixes
            # whose last scalar could belong to a later run.
            pos = after - prefix + 1
        else:
            pos += 1
    return UInt32.max if op == STR_FIND else count


def utf8_literal_flags(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Bytes,
    valid: Bytes,
    literal: Bytes,
    literal_len: UInt32,
    rows: UInt32,
    options: UInt32,
    byte_count: Int64,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    output[unsafe_offset=row] = 0
    # Bits 0..1 encode substring mode (bit 0 folds ASCII for contains_any),
    # 2 inversion, 3 a bitmap,
    # 4..6 the bitmap offset, 7 null-safe equality, 8+ a comparison op.
    if options & 8 and not _valid(valid, (options >> 4) & 7, row):
        if options & 128:
            output[unsafe_offset=row] = UInt32(Bool(options & 4))
        return
    var first = offsets[unsafe_offset=0]
    var left = offsets[unsafe_offset=row]
    var right = offsets[unsafe_offset=row + 1]
    if left < first or right < left or right - first > byte_count:
        return
    var start = Int(left - first)
    var end = Int(right - first)
    output[unsafe_offset=row] = literal_result(
        data, start, end, literal, Int(literal_len), options
    )


@always_inline
def literal_result(
    data: Bytes,
    start: Int,
    end: Int,
    literal: Bytes,
    width: Int,
    options: UInt32,
) -> UInt32:
    var mode = options & 3
    var matched = width == 0
    var comparison = Int(options >> 8)
    if mode and (
        comparison == STR_FIND
        or comparison == STR_COUNT_MATCHES
        or comparison == STR_CONTAINS
    ):
        var result: UInt32
        if mode == 3 and literal[unsafe_offset=1] == 0:
            result = _class_result(data, start, end, literal, width, comparison)
        else:
            result = _regex_result(data, start, end, literal, width, comparison)
        if comparison == STR_CONTAINS and (options & 4):
            result = 1 - result
        return result
    if comparison == STR_FIND or comparison == STR_COUNT_MATCHES:
        if width == 0:
            # UTF-8 continuation bytes never start a code point. Include
            # the boundary following the final scalar, even for empty rows.
            var boundaries = UInt32(0)
            if comparison == STR_COUNT_MATCHES:
                boundaries = 1
                for i in range(start, end):
                    if (data[unsafe_offset=i] & 0xC0) != 0x80:
                        boundaries += 1
            return boundaries
        var count = UInt32(0)
        var pos = start
        while pos <= end - width:
            if _compare(data, pos, width, literal, 0, width) == 0:
                if comparison == STR_FIND:
                    return UInt32(pos - start)
                count += 1
                pos += width
            else:
                pos += 1
        return UInt32.max if comparison == STR_FIND else count
    if comparison == STR_IS_IN or comparison == STR_CONTAINS_ANY:
        matched = _matches_set(
            data,
            start,
            end - start,
            literal,
            width,
            comparison == STR_CONTAINS_ANY,
            Bool(mode & 1),
        )
    elif comparison != 0:
        var order = _compare(data, start, end - start, literal, 0, width)
        matched = (
            (comparison == EQ and order == 0)
            or (comparison == LT and order < 0)
            or (comparison == LE and order <= 0)
            or (comparison == GT and order > 0)
            or (comparison == GE and order >= 0)
        )
    elif width > 0 and end - start >= width:
        var at = end - width if mode == 1 else start
        var last = end - width if mode == 2 else at
        while at <= last:
            matched = True
            for i in range(width):
                if data[unsafe_offset=at + i] != literal[unsafe_offset=i]:
                    matched = False
                    break
            if matched:
                break
            at += 1
    return UInt32(matched != Bool(options & 4))
