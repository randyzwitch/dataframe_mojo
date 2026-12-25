"""Compute per-parent lengths or nullable child positions from Arrow offsets."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block
from .list_reverse import _child_present
from std.memory import Pointer, bitcast


def list_positions(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    output: Pointer[Int64, MutUntrackedOrigin],
    rows: UInt32,
    index: Int64,
    lengths: UInt32,
    item: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var start = offsets[unsafe_offset=row]
    var count = offsets[unsafe_offset=row + 1] - start
    if lengths:
        output[unsafe_offset=row] = count
        return
    if item:
        # The expression integer is the allow_empty flag. An invalid length
        # produces a sentinel, checked on the host after parent validity.
        if count == 1:
            output[unsafe_offset=row] = start
        elif count == 0 and index == 1:
            output[unsafe_offset=row] = -1
        else:
            output[unsafe_offset=row] = -2
        return
    var at = count + index if index < 0 else index
    output[unsafe_offset=row] = start + at if at >= 0 and at < count else -1


def list_bool_membership(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    child_values: Pointer[UInt8, UntrackedOrigin[mut=False]],
    child_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    target: UInt32,
    target_null: UInt32,
    count_mode: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    # Both bitmaps in the compact upload start at the window's first child.
    var first = offsets[]
    var start = offsets[unsafe_offset=row] - first
    var end = offsets[unsafe_offset=row + 1] - first
    if start < 0 or end < start or end > Int64(child_rows):
        output[unsafe_offset=row] = UInt32.max
        return
    var matches = UInt32(0)
    for element in range(Int(start), Int(end)):
        var mask = UInt8(1) << UInt8(element & 7)
        var valid = (child_validity[unsafe_offset=element >> 3] & mask) != 0
        if target_null != 0:
            if valid:
                continue
        else:
            if not valid:
                continue
            var value = (child_values[unsafe_offset=element >> 3] & mask) != 0
            if value != (target != 0):
                continue
        matches += 1
        if count_mode == 0:
            break
    output[unsafe_offset=row] = matches


def list_bool_reduce(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    child_values: Pointer[UInt8, UntrackedOrigin[mut=False]],
    child_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    reduce_all: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    # The upload packs only the child span of this window from bit zero.
    var first = offsets[]
    var start = offsets[unsafe_offset=row] - first
    var end = offsets[unsafe_offset=row + 1] - first
    if start < 0 or end < start or end > Int64(child_rows):
        output[unsafe_offset=row] = 2
        return
    var result = reduce_all != 0
    for element in range(Int(start), Int(end)):
        var mask = UInt8(1) << UInt8(element & 7)
        if (child_validity[unsafe_offset=element >> 3] & mask) == 0:
            continue
        var value = (child_values[unsafe_offset=element >> 3] & mask) != 0
        if value != (reduce_all != 0):
            result = reduce_all == 0
            break
    output[unsafe_offset=row] = UInt8(result)


# One lane per child. Cap the pairwise first-occurrence search at 2016
# comparisons per row, without allocating a per-parent hash table.
comptime UNIQUE_WIDTH = 64


@always_inline
def _unique_present(
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bit_offset: UInt64,
    nullable: UInt32,
    index: Int,
) -> Bool:
    if nullable == 0:
        return True
    var bit = bit_offset + UInt64(index)
    var mask = UInt8(1) << UInt8(bit & 7)
    return (bits[unsafe_offset=Int(bit >> 3)] & mask) != 0


# Int32 values widen losslessly, leaving an unambiguous tag for a null.
comptime UNIQUE_NULL = Int64.max


def list_int32_unique(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    child_first: Int64,
    child_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    emit_children: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
    valid_output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = block_idx.x
    var lane = thread_idx.x
    if row >= Int(rows):
        return
    var start = offsets[unsafe_offset=row] - child_first
    var end = offsets[unsafe_offset=row + 1] - child_first
    if (
        start < 0
        or end < start
        or end > Int64(child_rows)
        or end - start > UNIQUE_WIDTH
    ):
        if lane == 0:
            output[unsafe_offset=row] = 0
            valid_output[unsafe_offset=row] = UInt32.max
        return

    var selected = UInt32(0)
    var item = Int64(0)
    var index = Int(start) + lane
    if index < Int(end):
        var present = _unique_present(bits, bit_offset, nullable, index)
        var value = Int32(0)
        if present:
            value = values[unsafe_offset=Int(child_offset) + index]
        if emit_children:
            item = Int64(value) if present else UNIQUE_NULL
        selected = 1
        for previous in range(Int(start), index):
            if _unique_present(bits, bit_offset, nullable, previous) != present:
                continue
            # All null children form one distinct class.
            if (
                not present
                or values[unsafe_offset=Int(child_offset) + previous] == value
            ):
                selected = 0
                break
    if emit_children:
        # Stable compaction within the original row span. Inclusive ranks
        # let the last lane publish the count even for partial or empty rows.
        var rank = block.prefix_sum[block_size=UNIQUE_WIDTH, exclusive=False](
            selected
        )
        if selected:
            output[unsafe_offset=Int(rows) + Int(start) + Int(rank) - 1] = item
        if lane == UNIQUE_WIDTH - 1:
            output[unsafe_offset=row] = Int64(rank)
            valid_output[unsafe_offset=row] = 1
        return
    var total = block.sum[block_size=UNIQUE_WIDTH, broadcast=False](selected)
    if lane == 0:
        output[unsafe_offset=row] = Int64(total)
        valid_output[unsafe_offset=row] = 1


def list_int32_median[
    width: Int
](
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    child_first: Int64,
    child_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
    valid_output: Pointer[UInt32, MutUntrackedOrigin],
):
    """Select the middle one or two present children by stable rank."""
    var row = block_idx.x
    var lane = thread_idx.x
    if row >= Int(rows):
        return
    var start = offsets[unsafe_offset=row] - child_first
    var end = offsets[unsafe_offset=row + 1] - child_first
    if (
        start < 0
        or end < start
        or end > Int64(child_rows)
        or end - start > Int64(width)
    ):
        if lane == 0:
            output[unsafe_offset=row] = 0
            valid_output[unsafe_offset=row] = UInt32.max
        return

    var at = Int(start) + lane
    var selected = UInt32(0)
    var partial = Int64(0)
    if at < Int(end) and _child_present(bits, bit_offset, nullable, Int64(at)):
        var value = values[unsafe_offset=Int(child_offset) + at]
        var rank = 0
        var count = 0
        for other in range(Int(start), Int(end)):
            if not _child_present(bits, bit_offset, nullable, Int64(other)):
                continue
            count += 1
            var candidate = values[unsafe_offset=Int(child_offset) + other]
            # Break ties by source index, so repeated middle values select
            # exactly one lane for odd counts and two for even counts.
            if candidate < value or (candidate == value and other < at):
                rank += 1
        if rank == (count - 1) // 2 or rank == count // 2:
            partial = Int64(value)
            selected = 1

    var numerator = block.sum[block_size=width, broadcast=False](partial)
    var divisor = block.sum[block_size=width, broadcast=False](selected)
    if lane == 0:
        output[unsafe_offset=row] = numerator
        valid_output[unsafe_offset=row] = divisor


def list_int32_reduction(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    child_first: Int64,
    child_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    largest: UInt32,
    argument: UInt32,
    sum_mode: UInt32,
    mean_mode: UInt32,
    moments_mode: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
    valid_output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var start = offsets[unsafe_offset=row] - child_first
    var end = offsets[unsafe_offset=row + 1] - child_first
    if start < 0 or end < start or end > Int64(child_rows):
        output[unsafe_offset=row] = 0
        valid_output[unsafe_offset=row] = UInt32.max
        return
    var found = False
    var best = Int32(0)
    var best_index = UInt32(0)
    var total = Int64(0)
    var square_low = UInt64(0)
    var square_high = UInt64(0)
    var count = UInt32(0)
    for element in range(Int(start), Int(end)):
        var bit = bit_offset + UInt64(element)
        if nullable != 0 and (
            ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) == 0
        ):
            continue
        var value = values[unsafe_offset=Int(child_offset) + element]
        if sum_mode != 0 or mean_mode != 0 or moments_mode != 0:
            var wide = value.cast[DType.int64]()
            total += wide
            if moments_mode != 0:
                var square = UInt64(wide * wide)
                var next_low = square_low + square
                if next_low < square_low:
                    square_high += 1
                square_low = next_low
            count += 1
        elif not found:
            best = value
            best_index = UInt32(element - Int(start))
            found = True
        elif largest != 0:
            if value > best:
                best = value
                best_index = UInt32(element - Int(start))
        elif value < best:
            best = value
            best_index = UInt32(element - Int(start))
    if sum_mode != 0:
        output[unsafe_offset=row] = total
        # Sum is valid for an empty, valid list.
        valid_output[unsafe_offset=row] = 1
    elif mean_mode != 0 or moments_mode != 0:
        output[unsafe_offset=row] = total
        if moments_mode:
            # Extra planes exist only for variance and standard deviation.
            output[unsafe_offset=Int(rows) + row] = bitcast[DType.int64](
                square_low
            )
            output[unsafe_offset=2 * Int(rows) + row] = Int64(square_high)
        valid_output[unsafe_offset=row] = count
    else:
        output[unsafe_offset=row] = Int64(
            best_index
        ) if argument != 0 else Int64(best)
        valid_output[unsafe_offset=row] = UInt32(found)


def list_int32_membership(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    child_rows: UInt32,
    child_first: Int64,
    child_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    target: Int64,
    target_null: UInt32,
    count_mode: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var start = offsets[unsafe_offset=row] - child_first
    var end = offsets[unsafe_offset=row + 1] - child_first
    if start < 0 or end < start or end > Int64(child_rows):
        output[unsafe_offset=row] = UInt32.max
        return
    var matches = UInt32(0)
    for element in range(Int(start), Int(end)):
        var valid = True
        if nullable != 0:
            var bit = bit_offset + UInt64(element)
            valid = (
                (bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) != 0
        var matches_item = (
            not valid if target_null != 0 else valid
            and values[unsafe_offset=Int(child_offset) + element].cast[
                DType.int64
            ]()
            == target
        )
        if matches_item:
            matches += 1
            if count_mode == 0:
                break
    output[unsafe_offset=row] = matches if count_mode != 0 else UInt32(
        matches != 0
    )
