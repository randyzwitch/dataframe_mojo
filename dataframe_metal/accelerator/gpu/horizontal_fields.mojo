"""Checked horizontal integer arithmetic, extrema, and Boolean logic."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.expr import H_ANY, H_MEAN, H_MIN, H_SUM
from .filter_sum import _valid


def horizontal_fields[
    D: DType
](
    left: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    right: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    left_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right_bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    left_bit_offset: UInt32,
    right_bit_offset: UInt32,
    options: UInt32,
    kind: Int32,
    rows: UInt32,
    output: Pointer[Scalar[D], MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = Int(global_idx.x)
    if row >= Int(rows):
        return
    var lv = (options & 1) == 0 or _valid(left_bits, left_bit_offset, row)
    var rv = (options & 2) == 0 or _valid(right_bits, right_bit_offset, row)
    var a = left[unsafe_offset=row] if lv else Scalar[D](0)
    var b = right[unsafe_offset=row] if rv else Scalar[D](0)
    var state = UInt8(lv or rv)
    var value = Scalar[D](0)
    if kind == Int32(H_SUM):
        state = UInt8((options & 4) != 0 or (lv and rv))
        if state:
            if (b > 0 and a > Scalar[D].max - b) or (
                b < 0 and a < Scalar[D].min - b
            ):
                state = 2
            else:
                value = a + b
    elif kind == Int32(H_MEAN):
        state = 0
        if lv and rv:
            var total = Int64(a) + Int64(b)
            value = Scalar[D](total >> 1)
            state = UInt8(3) if (total & 1) != 0 else UInt8(1)
        elif (options & 4) != 0 and (lv or rv):
            value = a if lv else b
            state = 1
    elif lv and rv:
        value = min(a, b) if kind == Int32(H_MIN) else max(a, b)
    else:
        value = a if lv else b
    output[unsafe_offset=row] = value
    status[unsafe_offset=row] = state


def horizontal_bool_fields(
    left: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right: Pointer[UInt8, UntrackedOrigin[mut=False]],
    left_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    right_validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    left_value_bit_offset: UInt32,
    right_value_bit_offset: UInt32,
    left_validity_bit_offset: UInt32,
    right_validity_bit_offset: UInt32,
    options: UInt32,
    kind: Int32,
    rows: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = Int(global_idx.x)
    if row >= Int(rows):
        return
    var has_left_bits = (options & 1) != 0
    var has_right_bits = (options & 2) != 0
    var ignore_nulls = (options & 4) != 0
    var left_valid = not has_left_bits or _valid(
        left_validity, left_validity_bit_offset, row
    )
    var right_valid = not has_right_bits or _valid(
        right_validity, right_validity_bit_offset, row
    )
    var left_bit = Int(left_value_bit_offset) + row
    var right_bit = Int(right_value_bit_offset) + row
    var left_value = (
        left_valid
        and ((left[unsafe_offset=left_bit // 8] >> UInt8(left_bit % 8)) & 1)
        != 0
    )
    var right_value = (
        right_valid
        and ((right[unsafe_offset=right_bit // 8] >> UInt8(right_bit % 8)) & 1)
        != 0
    )
    var any_kind = kind == Int32(H_ANY)
    var decisive: Bool
    var value: Bool
    if any_kind:
        decisive = (left_valid and left_value) or (right_valid and right_value)
        value = decisive
    else:
        decisive = (left_valid and not left_value) or (
            right_valid and not right_value
        )
        value = not decisive
    var valid = decisive or ignore_nulls or (left_valid and right_valid)
    output[unsafe_offset=row] = UInt8(value)
    status[unsafe_offset=row] = UInt8(valid)
