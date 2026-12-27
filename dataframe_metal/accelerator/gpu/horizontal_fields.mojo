"""Checked two-column signed horizontal arithmetic and extrema."""
from max.gpu import global_idx
from std.memory import Pointer
from dataframe.expr import H_SUM, H_MIN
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
    elif lv and rv:
        value = min(a, b) if kind == Int32(H_MIN) else max(a, b)
    else:
        value = a if lv else b
    output[unsafe_offset=row] = value
    status[unsafe_offset=row] = state
