from std.memory import Pointer


@always_inline
def element_result(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    offset: UInt64,
    index: Int,
    valid: UInt32,
    mode: UInt32,
    threshold: Int32,
) -> UInt32:
    if mode == 0 or valid == 0:
        return valid
    return UInt32(values[unsafe_offset=Int(offset) + index] > threshold)
