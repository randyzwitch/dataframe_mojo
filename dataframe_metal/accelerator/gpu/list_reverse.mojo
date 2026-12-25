"""Gather Int32 children or compute their checked differences on Metal."""
from max.gpu import global_idx
from std.memory import Pointer


@always_inline
def _child_valid(
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bit_offset: UInt64,
    nullable: UInt32,
    row: Int64,
) -> Bool:
    if nullable == 0:
        return True
    var bit = bit_offset + UInt64(row)
    return ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) != 0


def list_gather_int32(
    source_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    output_offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    child_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    value_offset: UInt64,
    bit_offset: UInt64,
    child_nullable: UInt32,
    rows: UInt32,
    child_count: UInt32,
    step: UInt32,
    shifted: UInt32,
    differenced: UInt32,
    offset: Int64,
    output_values: Pointer[Int32, MutUntrackedOrigin],
    output_bits: Pointer[UInt8, MutUntrackedOrigin],
):
    var output_row = global_idx.x
    if output_row >= Int(child_count):
        return
    var low = 0
    var high = Int(rows)
    while low < high:
        var mid = (low + high) // 2
        if output_offsets[unsafe_offset=mid + 1] <= Int64(output_row):
            low = mid + 1
        else:
            high = mid
    if low >= Int(rows):
        output_bits[unsafe_offset=output_row] = 0
        output_values[unsafe_offset=output_row] = 0
        return
    var output_start = output_offsets[unsafe_offset=low]
    var source_end = source_offsets[unsafe_offset=low + 1]
    var local = Int64(output_row) - output_start
    var source_row = source_end - 1 - local
    if shifted != 0 or differenced != 0:
        # A shift reads local - offset only when it belongs to this parent.
        # Compare before subtracting: even Int.min is safe and no vacated
        # slot ever reads another row's value or validity.
        var start = source_offsets[unsafe_offset=low]
        var count = source_end - start
        if offset > local or offset <= local - count:
            output_bits[unsafe_offset=output_row] = 0
            output_values[unsafe_offset=output_row] = 0
            return
        source_row = start + (local - offset)
    elif step != 0:
        # Output offsets already bound the run. Only its first source
        # position is needed; null and empty parents own no output slots.
        var first = source_offsets[unsafe_offset=low]
        var width = source_end - first
        var begin = max(Int64(0), width + offset) if offset < 0 else offset
        # Host counts ensure local * step is less than the source width,
        # including a step wider than an entire parent.
        source_row = first + begin + local * Int64(step)
    var valid = _child_valid(child_bits, bit_offset, child_nullable, source_row)
    var value = Int32(0)
    if valid:
        value = values[unsafe_offset=Int(value_offset) + Int(source_row)]
    if differenced != 0 and valid:
        var current = source_offsets[unsafe_offset=low] + local
        valid = _child_valid(child_bits, bit_offset, child_nullable, current)
        if valid:
            var x = values[unsafe_offset=Int(value_offset) + Int(current)]
            var delta = Int64(x) - Int64(value)
            # Match CPU checked Int32 subtraction. The validity byte also
            # carries an overflow sentinel, avoiding a separate error buffer.
            if delta < Int64(Int32.min) or delta > Int64(Int32.max):
                output_bits[unsafe_offset=output_row] = 2
                output_values[unsafe_offset=output_row] = 0
                return
            value = Int32(delta)
    output_values[unsafe_offset=output_row] = value if valid else Int32(0)
    output_bits[unsafe_offset=output_row] = UInt8(valid)
