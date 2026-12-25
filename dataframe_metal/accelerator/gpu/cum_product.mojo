"""Checked prefix products in scan order with one lane per short run."""
from max.gpu import global_idx
from std.memory import Pointer
from .arithmetic_sum import multiply_overflows

comptime RUN = 128


def cum_product[
    D: DType, emit: Bool
](
    input_values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    input_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    input_offset: UInt64,
    validity_bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    reverse: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
    output_validity: Pointer[UInt8, MutUntrackedOrigin],
    carries: Pointer[Int64, MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var lane = Int(global_idx.x)
    var start = lane * RUN
    if start >= Int(rows):
        return
    var accumulator = Int64(1)
    comptime if emit:
        accumulator = carries[unsafe_offset=lane]
        status[unsafe_offset=lane] = 0
    for step in range(start, min(start + RUN, Int(rows))):
        var row = step if reverse == 0 else Int(rows) - 1 - step
        if nullable:
            var bit = validity_bit_offset + UInt64(row)
            if (
                (input_bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) == 0:
                comptime if emit:
                    output[unsafe_offset=row] = 0
                    output_validity[unsafe_offset=row] = 0
                continue
        var value = Int64(input_values[unsafe_offset=Int(input_offset) + row])
        # Only the replay with the actual incoming carry can judge
        # overflow. A previous zero may have annihilated this product.
        comptime if emit:
            if multiply_overflows(accumulator, value):
                status[unsafe_offset=lane] = 1
        accumulator = Int64(UInt64(accumulator) * UInt64(value))
        comptime if emit:
            output[unsafe_offset=row] = accumulator
            output_validity[unsafe_offset=row] = 1
    comptime if not emit:
        carries[unsafe_offset=lane] = accumulator


def run_carries(
    carries: Pointer[Int64, MutUntrackedOrigin],
    runs: UInt32,
    initial: Int64,
    last: Pointer[Int64, MutUntrackedOrigin],
):
    # At most 512 modular products per tile, checked in the emit pass.
    var product = UInt64(initial)
    for i in range(Int(runs)):
        var local = UInt64(carries[unsafe_offset=i])
        carries[unsafe_offset=i] = Int64(product)
        product *= local
    last[unsafe_offset=0] = Int64(product)
