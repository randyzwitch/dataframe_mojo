"""Evaluate one text predicate against an already packed snapshot."""
from max.gpu import global_idx
from max.gpu.primitives import warp
from std.memory import Pointer
from dataframe.expr import STR_CONTAINS
from .resident_text import BYTE_POSITION, MISSING_BYTE_RANGE
from .row_selection import ReadWords
from .filter_sum import _valid
from .utf8_literal_predicate import Bytes, literal_result
from .regex_program import _run


def resident_text_flags[
    packed: Bool, program: Bool
](
    directory: ReadWords,
    data: Bytes,
    pattern: Pointer[UInt64, UntrackedOrigin[mut=False]],
    width: UInt32,
    options: UInt32,
    start: UInt32,
    rows: UInt32,
    size: UInt32,
    intersect: UInt32,
    flags: Pointer[UInt32, MutUntrackedOrigin],
):
    var i = global_idx.x
    var keep = False
    if i < Int(rows):
        var row = Int(start) + i
        var left = directory[unsafe_offset=row]
        var right = directory[unsafe_offset=row + 1] & BYTE_POSITION
        if left & MISSING_BYTE_RANGE:
            # Only inverted null-safe equality includes a missing row.
            keep = Bool(options & 128) and Bool(options & 4)
        elif left <= right and right <= size:
            var needle = pattern.unsafe_bitcast[UInt8]()
            comptime if program:
                var found = _run[False](
                    data,
                    Int(left),
                    Int(right),
                    needle,
                    STR_CONTAINS,
                    0,
                    flags,
                    i,
                )
                keep = Bool(found) != Bool(options & 4)
            else:
                keep = Bool(
                    literal_result(
                        data, Int(left), Int(right), needle, Int(width), options
                    )
                )
    comptime if packed:
        # Keep tail lanes active through the vote, contributing zero bits.
        var bits = warp.vote[DType.uint32](keep)
        if i % 32 == 0 and i < Int(rows):
            # Stages share a queue. One lane owns each complete mask word.
            if intersect:
                bits &= flags[unsafe_offset=i // 32]
            flags[unsafe_offset=i // 32] = bits
    else:
        if i < Int(rows):
            if intersect:
                keep = keep and flags[unsafe_offset=i] != 0
            flags[unsafe_offset=i] = UInt32(keep)


def combine_resident_flags(
    left: Pointer[UInt32, MutUntrackedOrigin],
    right: ReadWords,
    length: UInt32,
    disjunction: UInt32,
):
    # Both packed page bitmaps and word-per-row masks use the same combiner.
    var i = global_idx.x
    if i < Int(length):
        var a = left[unsafe_offset=i]
        var b = right[unsafe_offset=i]
        left[unsafe_offset=i] = (a | b) if disjunction else (a & b)


def resident_validity_flags[
    packed: Bool, dtype: DType
](
    source: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    offset: UInt32,
    rows: UInt32,
    nullable: UInt32,
    present: UInt32,
    flags: Pointer[UInt32, MutUntrackedOrigin],
):
    comptime assert dtype == DType.uint8 or dtype == DType.uint32
    # A text offset carries its own null bit. A fixed-width field can
    # omit the bitmap entirely. Never dereference its placeholder then.
    var i = global_idx.x
    var keep = False
    if i < Int(rows):
        var valid = True
        comptime if dtype == DType.uint32:
            var directory = source.unsafe_bitcast[UInt32]()
            valid = (
                directory[unsafe_offset=Int(offset) + i] & MISSING_BYTE_RANGE
            ) == 0
        else:
            if nullable:
                valid = _valid(source.unsafe_bitcast[UInt8](), offset, i)
        keep = valid == Bool(present)
    comptime if packed:
        var mask = warp.vote[DType.uint32](keep)
        if i % 32 == 0 and i < Int(rows):
            flags[unsafe_offset=i // 32] = mask
    else:
        if i < Int(rows):
            flags[unsafe_offset=i] = UInt32(keep)


def resident_pair_flags[
    packed: Bool
](
    directory: ReadWords,
    data: Bytes,
    size: UInt32,
    other: ReadWords,
    patterns: Bytes,
    pattern_size: UInt32,
    options: UInt32,
    start: UInt32,
    rows: UInt32,
    flags: Pointer[UInt32, MutUntrackedOrigin],
):
    var i = global_idx.x
    var keep = False
    if i < Int(rows):
        var row = Int(start) + i
        var left = directory[unsafe_offset=row]
        var right = directory[unsafe_offset=row + 1] & BYTE_POSITION
        var begin = other[unsafe_offset=row]
        var end = other[unsafe_offset=row + 1] & BYTE_POSITION
        # A missing argument remains unknown even under negation.
        if (
            not ((left | begin) & MISSING_BYTE_RANGE)
            and left <= right
            and right <= size
            and begin <= end
            and end <= pattern_size
        ):
            var width = Int(end - begin)
            if not width:
                keep = not Bool(options & 4)
            else:
                keep = Bool(
                    literal_result(
                        data,
                        Int(left),
                        Int(right),
                        patterns.unsafe_offset(Int(begin)),
                        width,
                        options,
                    )
                )
    comptime if packed:
        var mask = warp.vote[DType.uint32](keep)
        if i % 32 == 0 and i < Int(rows):
            flags[unsafe_offset=i // 32] = mask
    else:
        if i < Int(rows):
            flags[unsafe_offset=i] = UInt32(keep)
