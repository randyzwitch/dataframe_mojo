"""Select local row tickets or peer ranges without a full-column sort."""
from max.gpu import global_idx
from std.memory import Pointer, unsafe_stack_allocation
from .lexicographic_sort import compare_codes
from .rolling_extrema import _rank_increments
from .row_selection import ReadWords, WriteWords
from .window_index import INDEX_DENSE

comptime SHORT_WINDOW = 32
comptime Codes = Pointer[UInt64, UntrackedOrigin[mut=False]]


@always_inline
def _valid(codes: Codes, i: Int, planes: Int) -> Bool:
    # Ascending sort encoding, nulls last. Keys at least 64 bits
    # wide have a dedicated class plane.
    var word = codes[unsafe_offset=i]
    return word == 1 if planes > 1 else word != UInt64.max


def select_window_tickets(
    codes: Codes,
    bounds: ReadWords,
    length: UInt32,
    plane_count: UInt32,
    width: UInt32,
    centered: UInt32,
    needed: UInt32,
    rank: UInt32,
    steps: UInt64,
    first: UInt32,
    count: UInt32,
    result: WriteWords,
):
    var i = global_idx.x
    if i >= Int(count):
        return
    var row = i + Int(first)
    var rows = Int(length)
    var planes = Int(plane_count)
    var after = (Int(width) + 1) // 2 if centered else 1
    var lo = max(0, row + after - Int(width))
    var hi = min(rows, row + after)
    if not width:
        lo = Int(bounds[unsafe_offset=2 * row])
        hi = Int(bounds[unsafe_offset=2 * row + 1])
    var base = 3 * i
    result[unsafe_offset=base] = 0
    result[unsafe_offset=base + 1] = 0
    result[unsafe_offset=base + 2] = 0
    if hi - lo > SHORT_WINDOW or hi > rows:
        result[unsafe_offset=base] = UInt32.max
        return
    if rank != 0 and not _valid(codes, row, planes):
        return
    var n = 0
    var below = 0
    var equal = 0
    var ordered = unsafe_stack_allocation[SHORT_WINDOW, Int32]()
    for at in range(lo, hi):
        if not _valid(codes, at, planes):
            continue
        if rank != 0 and rank != INDEX_DENSE:
            var relation = compare_codes[DType.uint64](
                codes, codes, rows, rows, planes, at, row
            )
            below += Int(relation < 0)
            equal += Int(relation == 0)
        else:
            # Move only strictly larger keys. Equal rows retain input order.
            var slot = n
            while slot > 0:
                var previous = ordered[unsafe_offset=slot - 1]
                if (
                    compare_codes[DType.uint64](
                        codes, codes, rows, rows, planes, Int(previous), at
                    )
                    <= 0
                ):
                    break
                ordered[unsafe_offset=slot] = previous
                slot -= 1
            ordered[unsafe_offset=slot] = Int32(at)
        n += 1
    if n == 0 or n < Int(needed):
        return
    result[unsafe_offset=base] = UInt32(n)
    if not rank:
        var k = _rank_increments(steps, n - 1)
        result[unsafe_offset=base + 1] = UInt32(ordered[unsafe_offset=k])
        result[unsafe_offset=base + 2] = UInt32(
            ordered[unsafe_offset=min(n - 1, k + 1)]
        )
    elif rank == INDEX_DENSE:
        var dense = UInt32(1)
        for j in range(n):
            var at = Int(ordered[unsafe_offset=j])
            if (
                compare_codes[DType.uint64](
                    codes, codes, rows, rows, planes, at, row
                )
                == 0
            ):
                break
            var next_row = Int(ordered[unsafe_offset=min(n - 1, j + 1)])
            if (
                compare_codes[DType.uint64](
                    codes, codes, rows, rows, planes, at, next_row
                )
                != 0
            ):
                dense += 1
        result[unsafe_offset=base + 1] = dense
        result[unsafe_offset=base + 2] = dense
    else:
        result[unsafe_offset=base + 1] = UInt32(below + 1)
        result[unsafe_offset=base + 2] = UInt32(below + equal)
