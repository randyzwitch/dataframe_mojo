"""Inclusive 96-bit integer prefixes with a simultaneous exact valid count."""
from std.memory import Pointer, unsafe_stack_allocation, bitcast
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.sync import barrier

comptime ROW_BLOCK = 128
comptime Words = Pointer[UInt32, MutUntrackedOrigin]
comptime State = SIMD[DType.uint32, 4]
comptime COUNT_MASK = UInt32(0x7FFF_FFFF)
comptime HIGH_INPUT = UInt32(0x8000_0000)


@always_inline
def plus(a: State, b: State) -> State:
    var low = UInt64(a[0]) + UInt64(b[0])
    var mid = UInt64(a[1]) + UInt64(b[1]) + (low >> 32)
    return State(
        UInt32(low),
        UInt32(mid),
        a[2] + b[2] + UInt32(mid >> 32),
        ((a[3] & COUNT_MASK) + (b[3] & COUNT_MASK))
        | ((a[3] | b[3]) & HIGH_INPUT),
    )


def load_row_integer[
    D: DType
](
    values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    states: Words,
    rows: UInt32,
    base: UInt32,
    offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    var result = State(0)
    var bit = bit_offset + UInt64(i)
    if (
        nullable == 0
        or ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) != 0
    ):
        var value = values[unsafe_offset=Int(offset) + i]
        var word = value.cast[DType.uint64]()
        var high = UInt32(0)
        var count = UInt32(1)
        comptime if D.is_unsigned():
            comptime if D == DType.uint64:
                count |= HIGH_INPUT if word >> 63 else UInt32(0)
        else:
            high = UInt32.max if value < 0 else UInt32(0)
        result = State(UInt32(word), UInt32(word >> 32), high, count)
    states.unsafe_bitcast[State]()[unsafe_offset=Int(base) + i] = result


def scan_row_tiles(states: Words, totals: Words, rows: UInt32):
    # All lanes participate in every barrier, including the final partial tile.
    var shared = unsafe_stack_allocation[
        ROW_BLOCK, State, address_space=.shared
    ]()
    var i = global_idx.x
    var lane = thread_idx.x
    var result = State(0)
    if i < Int(rows):
        result = states.unsafe_bitcast[State]()[unsafe_offset=i]
    shared[unsafe_offset=lane] = result
    comptime for step in range(7):
        comptime distance = 1 << step
        barrier()
        if lane >= distance:
            result = plus(result, shared[unsafe_offset=lane - distance])
        barrier()
        shared[unsafe_offset=lane] = result
    if i < Int(rows):
        states.unsafe_bitcast[State]()[unsafe_offset=i] = result
    if lane == ROW_BLOCK - 1:
        totals.unsafe_bitcast[State]()[unsafe_offset=block_idx.x] = result


def carry_row_tiles(states: Words, totals: Words, rows: UInt32):
    var i = global_idx.x
    var tile = i // ROW_BLOCK
    if i < Int(rows) and tile != 0:
        var p = states.unsafe_bitcast[State]()
        p[unsafe_offset=i] = plus(
            p[unsafe_offset=i],
            totals.unsafe_bitcast[State]()[unsafe_offset=tile - 1],
        )


def rolling_ranges(
    states: Words,
    output: Words,
    rows: UInt32,
    first: UInt32,
    length: UInt32,
    before: UInt32,
    after: UInt32,
    needed: UInt32,
):
    var local = global_idx.x
    if local >= Int(length):
        return
    var i = Int(first) + local
    var p = states.unsafe_bitcast[State]()
    var lo = max(0, i - Int(before))
    var hi = min(Int(rows), i + Int(after))
    var end = p[unsafe_offset=hi - 1]
    var start = State(0)
    if lo:
        start = p[unsafe_offset=lo - 1]
    var count = (end[3] & COUNT_MASK) - (start[3] & COUNT_MASK)
    var low = UInt64(end[0]) | (UInt64(end[1]) << 32)
    var remove = UInt64(start[0]) | (UInt64(start[1]) << 32)
    var high = end[2] - start[2] - UInt32(low < remove)
    low -= remove
    # CPU UInt64 MEAN first widens the entire input to Int64. A valid
    # out-of-range source value faults even if every frame is below minimum.
    var flags = p[unsafe_offset=Int(rows) - 1][3] & HIGH_INPUT
    var valid_count = count if count >= needed else UInt32(0)
    output.unsafe_bitcast[State]()[unsafe_offset=local] = State(
        UInt32(low), UInt32(low >> 32), high, valid_count | flags
    )


def cumulative_rows(
    states: Words,
    output: Words,
    rows: UInt32,
    first: UInt32,
    length: UInt32,
    reverse: UInt32,
    count_only: UInt32,
):
    var local = global_idx.x
    if local >= Int(length):
        return
    var i = Int(first) + local
    var p = states.unsafe_bitcast[State]()
    var end = p[unsafe_offset=i]
    var start = State(0)
    if i:
        start = p[unsafe_offset=i - 1]
    # The prefix count changes exactly on a valid row. A missing input
    # yields a missing sum but still has a non-null cumulative count.
    var valid = (end[3] & COUNT_MASK) != (start[3] & COUNT_MASK)
    if reverse:
        end = p[unsafe_offset=Int(rows) - 1]
    else:
        start = State(0)
    var result = State(0)
    if count_only:
        var count = (end[3] & COUNT_MASK) - (start[3] & COUNT_MASK)
        result = State(count, UInt32(0), UInt32(0), UInt32(1))
    elif valid:
        var total = UInt64(end[0]) | (UInt64(end[1]) << 32)
        var prior = UInt64(start[0]) | (UInt64(start[1]) << 32)
        var high = end[2] - start[2] - UInt32(total < prior)
        total -= prior
        result = State(UInt32(total), UInt32(total >> 32), high, UInt32(1))
    output.unsafe_bitcast[State]()[unsafe_offset=local] = result


def rolling_pair_int32(
    x: Pointer[Int32, UntrackedOrigin[mut=False]],
    xb: Pointer[UInt8, UntrackedOrigin[mut=False]],
    y: Pointer[Int32, UntrackedOrigin[mut=False]],
    yb: Pointer[UInt8, UntrackedOrigin[mut=False]],
    x_offset: UInt64,
    x_bit_offset: UInt64,
    x_nullable: UInt32,
    y_offset: UInt64,
    y_bit_offset: UInt64,
    y_nullable: UInt32,
    window: UInt32,
    first: UInt32,
    length: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var local = global_idx.x
    if local >= Int(length):
        return
    var row = Int(first) + local
    var lo = max(0, row - Int(window) + 1)
    var sx = Int64(0)
    var sy = Int64(0)
    # A single Int32 product fits Int64. A sum over 1024 pairs can
    # need 73 magnitude bits. Carry a signed high word for each product sum.
    var sxx = UInt64(0)
    var syy = UInt64(0)
    var sxy = UInt64(0)
    var hx = UInt32(0)
    var hy = UInt32(0)
    var hxy = Int32(0)
    var count = UInt32(0)
    var delta = window > 1024
    var steps = 1 + Int(row >= Int(window)) if delta else row - lo + 1
    for step in range(steps):
        var i = row - step * Int(window) if delta else lo + step
        var xbit = x_bit_offset + UInt64(i)
        var ybit = y_bit_offset + UInt64(i)
        var xvalid = x_nullable == 0 or (
            ((xb[unsafe_offset=Int(xbit >> 3)] >> UInt8(xbit & 7)) & 1) != 0
        )
        var yvalid = y_nullable == 0 or (
            ((yb[unsafe_offset=Int(ybit >> 3)] >> UInt8(ybit & 7)) & 1) != 0
        )
        if xvalid and yvalid:
            var xv = x[unsafe_offset=Int(x_offset) + i].cast[DType.int64]()
            var yv = y[unsafe_offset=Int(y_offset) + i].cast[DType.int64]()
            if delta and step == 1:
                # Product extrema are 2^62 and -2^62 + 2^31, so
                # even the largest signed difference fits Int64.
                sx -= xv
                sy -= yv
                sxx -= UInt64(xv * xv)
                syy -= UInt64(yv * yv)
                sxy -= bitcast[DType.uint64](xv * yv)
                count -= 1
                continue
            sx += xv
            sy += yv
            var square_x = UInt64(xv * xv)
            var square_y = UInt64(yv * yv)
            var product = xv * yv
            var bits = bitcast[DType.uint64](product)
            sxx += square_x
            syy += square_y
            sxy += bits
            hx += UInt32(sxx < square_x)
            hy += UInt32(syy < square_y)
            hxy += Int32(sxy < bits) - Int32(product < 0)
            count += 1
    var at = local * 14
    var words = output
    var bx = bitcast[DType.uint64](sx)
    var by = bitcast[DType.uint64](sy)
    var bxx = sxx
    var byy = syy
    var bxy = sxy
    words[unsafe_offset=at] = UInt32(bx)
    words[unsafe_offset=at + 1] = UInt32(bx >> 32)
    words[unsafe_offset=at + 2] = UInt32(by)
    words[unsafe_offset=at + 3] = UInt32(by >> 32)
    words[unsafe_offset=at + 4] = UInt32(bxx)
    words[unsafe_offset=at + 5] = UInt32(bxx >> 32)
    words[unsafe_offset=at + 6] = UInt32(byy)
    words[unsafe_offset=at + 7] = UInt32(byy >> 32)
    words[unsafe_offset=at + 8] = UInt32(bxy)
    words[unsafe_offset=at + 9] = UInt32(bxy >> 32)
    words[unsafe_offset=at + 10] = count
    words[unsafe_offset=at + 11] = hx
    words[unsafe_offset=at + 12] = hy
    words[unsafe_offset=at + 13] = bitcast[DType.uint32](hxy)


# A 128-row window needs at most 70 magnitude bits for Int32 squares.
# Each row emits a 64-bit sum, a 96-bit square sum and a count.
def rolling_moments(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    before: UInt32,
    after: UInt32,
    needed: UInt32,
    ddof: UInt32,
    start: UInt32,
    length: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var local = global_idx.x
    if local >= Int(length):
        return
    var row = Int(start) + local
    var lo = max(0, row - Int(before))
    var hi = min(Int(rows), row + Int(after))
    var count = UInt32(0)
    var total = Int64(0)
    var squares_low = UInt64(0)
    var squares_high = UInt32(0)
    for i in range(lo, hi):
        var bit = bit_offset + UInt64(i)
        var valid = nullable == 0 or (
            ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) != 0
        )
        if valid:
            var value = values[unsafe_offset=Int(value_offset) + i].cast[
                DType.int64
            ]()
            total += value
            var square = UInt64(value * value)
            var before_add = squares_low
            squares_low += square
            if squares_low < before_add:
                squares_high += 1
            count += 1
    if count < needed or count <= ddof:
        count = 0
    var at = local * 6
    var total_bits = bitcast[DType.uint64](total)
    output[unsafe_offset=at] = UInt32(total_bits)
    output[unsafe_offset=at + 1] = UInt32(total_bits >> 32)
    output[unsafe_offset=at + 2] = UInt32(squares_low)
    output[unsafe_offset=at + 3] = UInt32(squares_low >> 32)
    output[unsafe_offset=at + 4] = squares_high
    output[unsafe_offset=at + 5] = count
