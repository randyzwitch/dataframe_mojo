"""Compute relative UTF-8 trim boundaries without splitting code points."""
from max.gpu import global_idx
from std.memory import Pointer

comptime Bytes = Pointer[UInt8, UntrackedOrigin[mut=False]]
comptime TRIM_LEFT = 1
comptime TRIM_RIGHT = 2
comptime TRIM_ONCE = 4


@always_inline
def _same(data: Bytes, at: Int, pattern: Bytes, start: Int, width: Int) -> Bool:
    for i in range(width):
        if data[unsafe_offset=at + i] != pattern[unsafe_offset=start + i]:
            return False
    return True


@always_inline
def _in_set(
    data: Bytes, at: Int, width: Int, pattern: Bytes, size: Int
) -> Bool:
    # In valid UTF-8 the first byte of a code point cannot match a
    # continuation byte. A full encoded scalar therefore matches exactly
    # one member of the set, even when adjacent scalars share a prefix.
    if width >= size:
        return False
    for i in range(1, size - width + 1):
        if _same(data, at, pattern, i, width):
            return True
    return False


def text_trim_bounds(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Bytes,
    pattern: Bytes,
    rows: UInt32,
    pattern_bytes: UInt32,
    extent: Int64,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var first = offsets[]
    var start = offsets[unsafe_offset=row]
    var end = offsets[unsafe_offset=row + 1]
    if start < first or end < start or end - first > extent:
        output[unsafe_offset=row] = -1
        return
    var base = Int(start - first)
    var left = 0
    var right = Int(end - start)
    var mode = Int(pattern[])
    var size = Int(pattern_bytes)
    if (mode & TRIM_ONCE) != 0:
        var width = size - 1
        if width <= right:
            var at = right - width if (mode & TRIM_RIGHT) != 0 else 0
            if _same(data, base + at, pattern, 1, width):
                if (mode & TRIM_RIGHT) != 0:
                    right = at
                else:
                    left = width
    else:
        if (mode & TRIM_LEFT) != 0:
            while left < right:
                var next = left + 1
                while (
                    next < right
                    and (data[unsafe_offset=base + next] & 0xC0) == 0x80
                ):
                    next += 1
                if not _in_set(data, base + left, next - left, pattern, size):
                    break
                left = next
        if (mode & TRIM_RIGHT) != 0:
            while right > left:
                var previous = right - 1
                while (
                    previous > left
                    and (data[unsafe_offset=base + previous] & 0xC0) == 0x80
                ):
                    previous -= 1
                if not _in_set(
                    data, base + previous, right - previous, pattern, size
                ):
                    break
                right = previous
    output[unsafe_offset=row] = (Int64(left) << 32) | Int64(right)
