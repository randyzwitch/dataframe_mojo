"""Small literal Int32 replacement maps."""
from max.gpu import global_idx
from std.memory import Pointer
from .filter_sum import _valid


def replace_map(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    input_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    input_bit_offset: UInt32,
    nullable: UInt32,
    old_values: Pointer[Int32, UntrackedOrigin[mut=False]],
    old_valid: Pointer[UInt32, UntrackedOrigin[mut=False]],
    new_values: Pointer[Int32, UntrackedOrigin[mut=False]],
    new_valid: Pointer[UInt32, UntrackedOrigin[mut=False]],
    mapping_count: UInt32,
    single_new: UInt32,
    strict: UInt32,
    default_value: Int32,
    default_valid: UInt32,
    rows: UInt32,
    output: Pointer[Int32, MutUntrackedOrigin],
    output_validity: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var input_ok = nullable == 0 or _valid(
        input_validity, input_bit_offset, row
    )
    var value = values[unsafe_offset=row]
    var found = -1
    for i in range(Int(mapping_count)):
        var old_ok = old_valid[unsafe_offset=i] != 0
        if old_ok == input_ok and (
            not input_ok or old_values[unsafe_offset=i] == value
        ):
            found = i
            break
    var result = value
    var result_ok = input_ok
    if found >= 0:
        var at = 0 if single_new else found
        result = new_values[unsafe_offset=at]
        result_ok = new_valid[unsafe_offset=at] != 0
    elif strict:
        result = default_value
        result_ok = default_valid != 0
    output[unsafe_offset=row] = result
    output_validity[unsafe_offset=row] = UInt32(result_ok)
