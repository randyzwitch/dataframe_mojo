"""Byte-exact literal predicates on Arrow large_utf8 windows."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid
from dataframe.expr import (
    STR_IS_IN,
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
def _member(
    data: Bytes, start: Int, length: Int, literal: Bytes, width: Int
) -> Bool:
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
        if n == length and _compare(data, start, length, literal, at, n) == 0:
            return True
        at += n
    return False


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
    # Bits 0..1 encode the substring mode, 2 inversion, 3 a bitmap,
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
    var width = Int(literal_len)
    var mode = options & 3
    var matched = width == 0
    var comparison = Int(options >> 8)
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
            output[unsafe_offset=row] = boundaries
            return
        var count = UInt32(0)
        var pos = start
        while pos <= end - width:
            if _compare(data, pos, width, literal, 0, width) == 0:
                if comparison == STR_FIND:
                    output[unsafe_offset=row] = UInt32(pos - start)
                    return
                count += 1
                pos += width
            else:
                pos += 1
        output[unsafe_offset=row] = (
            UInt32.max if comparison == STR_FIND else count
        )
        return
    if comparison == STR_IS_IN:
        matched = _member(data, start, end - start, literal, width)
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
    output[unsafe_offset=row] = UInt32(matched != Bool(options & 4))
