"""Parse validated signed decimal spans with at most 18 scaled digits."""
from max.gpu import global_idx
from std.memory import Pointer


def _parse_currency(
    starts: Pointer[Int64, UntrackedOrigin[mut=False]],
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    rows: UInt32,
    scale: UInt32,
    out_values: Pointer[Int64, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var start = Int(starts[unsafe_offset=row])
    var end = Int(starts[unsafe_offset=row + 1])
    # A complemented offset marks a null, whose hidden bytes may be arbitrary.
    if start < 0:
        out_values[unsafe_offset=row] = 0
        return
    if end < 0:
        end = ~end
    var value = Int64(0)
    var remaining = Int(scale)
    var fraction = False
    var negative = False
    for i in range(start, end):
        var byte = data[unsafe_offset=i]
        if byte == 45:
            negative = True
        elif byte == 46:
            fraction = True
        elif byte != 43:
            value = value * 10 + Int64(byte) - 48
            if fraction:
                remaining -= 1
    for _ in range(remaining):
        value *= 10
    out_values[unsafe_offset=row] = -value if negative else value
