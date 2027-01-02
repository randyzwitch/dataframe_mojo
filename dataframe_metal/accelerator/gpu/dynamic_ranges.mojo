"""Integer reductions over overlapping or disjoint sorted time ranges."""
from max.gpu import global_idx
from max.gpu.primitives import block
from max.gpu.sync import barrier
from std.memory import Pointer

# The low 13 bits of the second output word fit the valid count on
# one tile. The other bits hold the signed sum of the high halves
# or the first winning offset within an extrema tile.
comptime RANGE_TILE = 4096
comptime RANGE_COUNT_BITS = 13


def reduce_dynamic_ranges[
    dtype: DType, packed_bool: Bool
](
    values: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bounds: Pointer[UInt32, UntrackedOrigin[mut=False]],
    first: UInt32,
    groups: UInt32,
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    extrema: UInt32,
    largest: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var slot = global_idx.x
    if slot >= Int(groups):
        return
    var lo = Int(bounds[unsafe_offset=2 * slot] - first)
    var hi = Int(bounds[unsafe_offset=2 * slot + 1] - first)
    var total = Int64(0)
    var high = Int64(0)
    var count = Int64(0)
    for i in range(lo, hi):
        if nullable:
            var bit = bit_offset + UInt64(i)
            if (
                validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)
            ) & 1 == 0:
                continue
        var value: Int64
        comptime if packed_bool:
            # Packed Boolean values and their validity can start on
            # different bits when the input is a mapped slice.
            var at = value_offset + UInt64(i)
            value = Int64(
                (UInt8(values[unsafe_offset=Int(at >> 3)]) >> UInt8(at & 7)) & 1
            )
        else:
            value = Int64(values[unsafe_offset=Int(value_offset) + i])
        comptime if dtype == DType.uint64:
            # Flipping the sign bit preserves unsigned order under signed
            # comparisons, including the host merge across pages.
            if extrema:
                value = value ^ Int64.min
        if not extrema:
            comptime if dtype == DType.int64 or dtype == DType.uint64:
                # Each half sums exactly in 44 bits, even when the
                # partial sum or a running prefix exceeds Int64.
                total += value & Int64(0xFFFF_FFFF)
                comptime if dtype == DType.uint64:
                    high += Int64(UInt64(value) >> 32)
                else:
                    high += value >> 32
            else:
                total += value
        elif not count or (value > total if largest else value < total):
            total = value
            high = Int64(i - lo)
        count += 1
    output[unsafe_offset=2 * slot] = total
    output[unsafe_offset=2 * slot + 1] = (high << RANGE_COUNT_BITS) | count


comptime PREFIX_BLOCK = 128


def scan_time_tiles[
    dtype: DType, out: DType, packed_bool: Bool
](
    values: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    output: Pointer[Scalar[out], MutUntrackedOrigin],
):
    # Even inactive lanes in the final tile participate in every scan.
    var i = global_idx.x
    var present = i < Int(rows)
    if present and nullable:
        var bit = bit_offset + UInt64(i)
        present = Bool(
            (validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
        )
    # The low byte counts valid values. Even an all-valid tile has
    # only 128, so it cannot carry into the sum above it.
    comptime if packed_bool:
        var packed = UInt32(0)
        if present:
            var at = value_offset + UInt64(i)
            var yes = (
                UInt8(values[unsafe_offset=Int(at >> 3)]) >> UInt8(at & 7)
            ) & 1
            packed = (UInt32(yes) << 8) | 1
        var result = block.prefix_sum[block_size=PREFIX_BLOCK, exclusive=False](
            packed
        )
        if i < Int(rows):
            output[unsafe_offset=i] = result.cast[out]()
    else:
        var value = Int64(0)
        if present:
            value = Int64(values[unsafe_offset=Int(value_offset) + i])
        var slot = i
        comptime if dtype == DType.int64 or dtype == DType.uint64:
            # The low and high halves each fit
            # exactly even when the complete running sum exceeds Int64.
            var low = block.prefix_sum[
                block_size=PREFIX_BLOCK, exclusive=False
            ](UInt64(value & Int64(0xFFFF_FFFF)))
            if i < Int(rows):
                output[unsafe_offset=2 * i] = low.cast[out]()
            barrier()
            comptime if dtype == DType.uint64:
                value = Int64(UInt64(value) >> 32)
            else:
                value = value >> 32
            slot = 2 * i + 1
        var high = block.prefix_sum[block_size=PREFIX_BLOCK, exclusive=False](
            (UInt64(value) << 8) | UInt64(present)
        )
        if i < Int(rows):
            output[unsafe_offset=slot] = high.cast[out]()
