"""Order-sensitive signed product summaries for consecutive input runs."""
from max.gpu import global_idx
from std.memory import Pointer
from .arithmetic_sum import multiply_overflows


comptime PRODUCT_RUN = 128


def product_runs[
    D: DType
](
    values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    var lane = Int(global_idx.x)
    var start = lane * PRODUCT_RUN
    if start >= Int(rows):
        return
    var total = Int64(1)
    var peak = Int64(1)
    for i in range(start, min(start + PRODUCT_RUN, Int(rows))):
        if nullable:
            var bit = bit_offset + UInt64(i)
            if (
                (validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) == 0:
                continue
        var x = Int64(values[unsafe_offset=Int(value_offset) + i])
        if multiply_overflows(total, x):
            peak = -1
            break
        total = Int64(UInt64(total) * UInt64(x))
        if total == Int64.min:
            peak = -1
            break
        if total == 0:
            break
        # Nonzero integer factors never shrink the magnitude. Save the
        # last prefix before a zero so overflow cannot be hidden by it.
        peak = -total if total < 0 else total
    output[unsafe_offset=lane * 2] = total
    output[unsafe_offset=lane * 2 + 1] = peak
