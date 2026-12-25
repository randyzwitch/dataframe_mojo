"""Small fixed-row integer rolling extrema windows."""
from max.gpu import global_idx
from std.memory import Pointer


def rolling_extrema[
    D: DType,
](
    values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    width: UInt32,
    needed: UInt32,
    centered: UInt32,
    minimum: UInt32,
    output: Pointer[Scalar[D], MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var after = 1 if centered == 0 else (Int(width) + 1) // 2
    var before = Int(width) - after
    var lo = max(0, Int(row) - before)
    var hi = min(Int(rows), Int(row) + after)
    var count = 0
    var has_value = False
    var best = Scalar[D](0)
    for at in range(lo, hi):
        var present = (
            nullable == 0
            or (
                (
                    bits[unsafe_offset=Int((bit_offset + UInt64(at)) >> 3)]
                    >> UInt8((bit_offset + UInt64(at)) & 7)
                )
                & 1
            )
            != 0
        )
        if present:
            var value = values[unsafe_offset=Int(value_offset) + at]
            if not has_value:
                best = value
                has_value = True
            else:
                if minimum != 0:
                    if value < best:
                        best = value
                else:
                    if value > best:
                        best = value
            count += 1
    var valid = has_value and count >= Int(needed)
    output[unsafe_offset=Int(row)] = best if valid else Scalar[D](0)
    status[unsafe_offset=Int(row)] = UInt8(valid)


def rolling_order(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    width: UInt32,
    needed: UInt32,
    centered: UInt32,
    picks: UInt64,
    rank: UInt32,
    output: Pointer[Int32, MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    """Each lane orders at most 64 integers. Zero count denotes null."""
    from std.memory import unsafe_stack_allocation
    from std.bit import pop_count

    var row = Int(global_idx.x)
    if row >= Int(rows):
        return
    var after = 1 if centered == 0 else (Int(width) + 1) // 2
    var lo = max(0, row + after - Int(width))
    var hi = min(Int(rows), row + after)
    var ordered = unsafe_stack_allocation[64, Int32]()
    var n = 0
    var current = Int32(0)
    var found = False
    for at in range(lo, hi):
        var bit = bit_offset + UInt64(at)
        if (
            nullable != 0
            and ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) == 0
        ):
            continue
        var value = values[unsafe_offset=Int(value_offset) + at]
        if at == row:
            current = value
            found = True
        var j = n
        while j > 0 and ordered[unsafe_offset=j - 1] > value:
            ordered[unsafe_offset=j] = ordered[unsafe_offset=j - 1]
            j -= 1
        ordered[unsafe_offset=j] = value
        n += 1
    var first = Int32(0)
    var second = Int32(0)
    if n < Int(needed) or n == 0 or (rank != 0 and not found):
        n = 0
    elif rank == 0:

        # One bit for every increment from count 1 through count n.
        var steps = picks & ((UInt64(1) << UInt64(n - 1)) - 1)
        var start = Int(pop_count(UInt32(steps))) + Int(
            pop_count(UInt32(steps >> 32))
        )
        first = ordered[unsafe_offset=start]
        second = ordered[unsafe_offset=min(start + 1, n - 1)]
    else:
        var below = 0
        var equal = 0
        var groups = 0
        for i in range(n):
            var item = ordered[unsafe_offset=i]
            if item < current:
                below += 1
                if i == 0 or item != ordered[unsafe_offset=i - 1]:
                    groups += 1
            elif item == current:
                equal += 1
        # The average rank is carried as a doubled integer.
        if rank == 1:
            first = Int32(2 * below + equal + 1)
        elif rank == 2:
            first = Int32(below + 1)
        elif rank == 3:
            first = Int32(below + equal)
        else:
            first = Int32(groups + 1)
    output[unsafe_offset=2 * row] = first
    output[unsafe_offset=2 * row + 1] = second
    status[unsafe_offset=row] = UInt8(n)
