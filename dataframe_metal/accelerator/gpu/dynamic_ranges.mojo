"""Integer reductions over overlapping or disjoint sorted time ranges."""
from max.gpu import global_idx
from std.memory import Pointer


def reduce_dynamic_ranges[
    dtype: DType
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
    var count = Int64(0)
    for i in range(lo, hi):
        if nullable:
            var bit = bit_offset + UInt64(i)
            if (
                validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)
            ) & 1 == 0:
                continue
        var value: Int64
        comptime if dtype == DType.uint8:
            # Packed Boolean values and their validity can start on
            # different bits when the input is a mapped slice.
            var at = value_offset + UInt64(i)
            value = Int64(
                (UInt8(values[unsafe_offset=Int(at >> 3)]) >> UInt8(at & 7)) & 1
            )
        else:
            value = Int64(values[unsafe_offset=Int(value_offset) + i])
        if not extrema:
            total += value
        elif not count or (value > total if largest else value < total):
            total = value
        count += 1
    output[unsafe_offset=2 * slot] = total
    output[unsafe_offset=2 * slot + 1] = count
