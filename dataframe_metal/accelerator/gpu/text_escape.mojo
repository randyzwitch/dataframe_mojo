"""Emit an optional prefix and the original byte into disjoint slots."""
from max.gpu import global_idx
from std.memory import Pointer


def escape_bytes(
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    extent: Int64,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(extent):
        return
    var b = data[unsafe_offset=i]
    var meta = (
        b == 35
        or b == 36
        or b == 38
        or (b >= 40 and b <= 43)
        or b == 45
        or b == 46
        or b == 63
        or (b >= 91 and b <= 94)
        or (b >= 123 and b <= 126)
    )
    output[unsafe_offset=2 * i] = UInt8(92 if meta else 0)
    output[unsafe_offset=2 * i + 1] = b
