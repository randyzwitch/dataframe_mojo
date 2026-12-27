"""Byte-exact literal predicates on Arrow large_utf8 windows."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid

comptime Bytes = Pointer[UInt8, UntrackedOrigin[mut=False]]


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
    if options & 8 and not _valid(valid, options >> 4, row):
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
    if width > 0 and end - start >= width:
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
