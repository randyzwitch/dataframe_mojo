"""Device comparison of native categorical and enum physical codes."""
from max.gpu import global_idx
from std.memory import Pointer


def compare_codes[
    dtype: DType
](
    values: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    value_offset: UInt32,
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    validity_offset: UInt32,
    has_validity: UInt32,
    rows: UInt32,
    literal: Int64,
    operation: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row < Int(rows):
        var valid = True
        if has_validity != 0:
            var bit = validity_offset + UInt32(row)
            valid = (
                (validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1
            ) != 0
        var result = False
        if valid:
            var value = Int64(values[unsafe_offset=Int(value_offset) + row])
            if operation == 0:
                result = value == literal
            elif operation == 1:
                result = value != literal
            elif operation == 2:
                result = value < literal
            elif operation == 3:
                result = value <= literal
            elif operation == 4:
                result = value > literal
            else:
                result = value >= literal
        output[unsafe_offset=row] = UInt8(result) if valid else UInt8(2)
