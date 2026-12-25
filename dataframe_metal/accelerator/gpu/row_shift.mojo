"""Shift native numeric values and validity without moving them through the CPU."""
from max.gpu import global_idx, block_idx, thread_idx
from max.gpu.primitives import block
from .row_selection import ReadWords, WriteWords, TICKET_BLOCK
from std.memory import Pointer, unsafe_stack_allocation
from max.gpu.sync import barrier

comptime MAX_SKIP_ROWS = 4096

comptime ReadValidity = Pointer[UInt8, UntrackedOrigin[mut=False]]
comptime WriteValidity = Pointer[UInt8, MutUntrackedOrigin]


def shift_native[
    dtype: DType, result: DType
](
    values: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    input_validity: ReadValidity,
    output_values: Pointer[Scalar[result], MutUntrackedOrigin],
    output_validity: WriteValidity,
    rows: UInt32,
    period: Int32,
    value_offset: Int64,
    bit_offset: Int64,
    nullable: UInt32,
    difference: UInt32,
    fill: Scalar[result],
    fill_valid: UInt32,
    reverse: UInt32,
):
    var output = global_idx.x
    if output < Int(rows):
        var source = Int64(output) - Int64(period)
        if reverse:
            source = Int64(rows) - 1 - Int64(output)
        if source < 0 or source >= Int64(rows):
            output_values[unsafe_offset=output] = fill
            output_validity[unsafe_offset=output] = UInt8(fill_valid)
            return
        var valid = True
        if nullable != 0:
            var bit = Int(bit_offset + source)
            valid = (
                input_validity[unsafe_offset=bit // 8]
                & (UInt8(1) << UInt8(bit % 8))
            ) != 0
        if difference != 0 and nullable != 0 and valid:
            var current_bit = Int(bit_offset + Int64(output))
            valid = (
                input_validity[unsafe_offset=current_bit // 8]
                & (UInt8(1) << UInt8(current_bit % 8))
            ) != 0
        var value = Scalar[dtype](0)
        var state = UInt8(valid)
        if valid:
            var previous = values[unsafe_offset=Int(value_offset + source)]
            value = previous
            comptime if dtype == DType.int32 or dtype == DType.int64:
                if difference != 0:
                    var current = values[
                        unsafe_offset=Int(value_offset + Int64(output))
                    ]
                    if (
                        previous > 0 and current < Scalar[dtype].min + previous
                    ) or (
                        previous < 0 and current > Scalar[dtype].max + previous
                    ):
                        state = 2
                    else:
                        value = current - previous
        output_validity[unsafe_offset=output] = state
        output_values[unsafe_offset=output] = value.cast[result]()


def shift_valid_int32(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    input_validity: ReadValidity,
    output_values: Pointer[Int32, MutUntrackedOrigin],
    output_validity: WriteValidity,
    rows: UInt32,
    period: Int32,
    value_offset: Int64,
    bit_offset: Int64,
    nullable: UInt32,
):
    # One block shares an ascending directory of non-null source rows.
    # The host clamps period to [-rows, rows] before narrowing to Int32.
    var positions = unsafe_stack_allocation[
        MAX_SKIP_ROWS + 1, UInt16, address_space=.shared
    ]()
    var lane = global_idx.x
    if lane == 0:
        var count = 0
        for row in range(Int(rows)):
            var bit = Int(bit_offset) + row
            if (
                nullable == 0
                or (
                    input_validity[unsafe_offset=bit // 8]
                    & (UInt8(1) << UInt8(bit % 8))
                )
                != 0
            ):
                positions[unsafe_offset=count] = UInt16(row)
                count += 1
        positions[unsafe_offset=MAX_SKIP_ROWS] = UInt16(count)
    barrier()
    var total = Int(positions[unsafe_offset=MAX_SKIP_ROWS])
    for row in range(lane, Int(rows), 256):
        # Lower bound excludes the current row for lag. Upper bound
        # excludes it for lead, even when the current value is null.
        var boundary = row + Int(period < 0)
        var low = 0
        var high = total
        while low < high:
            var mid = (low + high) // 2
            if Int(positions[unsafe_offset=mid]) < boundary:
                low = mid + 1
            else:
                high = mid
        var rank = low - Int(period) - Int(period < 0)
        var valid = rank >= 0 and rank < total
        var value = Int32(0)
        if valid:
            var source = Int(positions[unsafe_offset=rank])
            value = values[unsafe_offset=Int(value_offset) + source]
        output_values[unsafe_offset=row] = value
        output_validity[unsafe_offset=row] = UInt8(valid)


@always_inline
def _present(
    bits: ReadValidity, offset: Int64, nullable: UInt32, rows: UInt32
) -> UInt32:
    var row = global_idx.x
    if row >= Int(rows):
        return 0
    if not nullable:
        return 1
    var bit = Int(offset) + row
    return UInt32((bits[unsafe_offset=bit // 8] >> UInt8(bit % 8)) & 1)


def index_valid_rows[
    scatter: Bool
](
    bits: ReadValidity,
    counts: WriteWords,
    positions: WriteWords,
    rows: UInt32,
    offset: Int64,
    nullable: UInt32,
):
    var selected = _present(bits, offset, nullable, rows)
    comptime if scatter:
        var rank = block.prefix_sum[block_size=TICKET_BLOCK, exclusive=True](
            selected
        )
        if selected:
            var start = counts[unsafe_offset=block_idx.x]
            positions[unsafe_offset=Int(start + rank)] = UInt32(global_idx.x)
    else:
        var count = block.sum[block_size=TICKET_BLOCK, broadcast=False](
            selected
        )
        if thread_idx.x == 0:
            counts[unsafe_offset=block_idx.x] = count


def shift_indexed[
    dtype: DType
](
    values: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    bits: ReadValidity,
    output: Pointer[Scalar[dtype], MutUntrackedOrigin],
    valid: WriteValidity,
    counts: ReadWords,
    positions: ReadWords,
    rows: UInt32,
    period: Int32,
    value_offset: Int64,
    bit_offset: Int64,
    nullable: UInt32,
):
    # Prefixes count valid observations strictly before the current row.
    # Lead must also step over a valid current row, lag must exclude it.
    var present = _present(bits, bit_offset, nullable, rows)
    var before = block.prefix_sum[block_size=TICKET_BLOCK, exclusive=True](
        present
    )
    var row = global_idx.x
    if row >= Int(rows):
        return
    var blocks = (Int(rows) + TICKET_BLOCK - 1) // TICKET_BLOCK
    var total = Int(counts[unsafe_offset=blocks])
    var rank = Int(counts[unsafe_offset=block_idx.x] + before) - Int(period)
    if period < 0:
        rank += Int(present) - 1
    var take = rank >= 0 and rank < total
    var value = Scalar[dtype](0)
    if take:
        var source = Int(positions[unsafe_offset=rank])
        value = values[unsafe_offset=Int(value_offset) + source]
    output[unsafe_offset=row] = value
    valid[unsafe_offset=row] = UInt8(take)
