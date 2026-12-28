"""Choose nearest interpolation tickets from opposing inclusive scans."""
from max.gpu import global_idx
from std.memory import Pointer


def nearest_positions(
    forward: Pointer[UInt32, MutUntrackedOrigin],
    backward: Pointer[UInt32, UntrackedOrigin[mut=False]],
    rows: UInt32,
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    # Both scans encode one-based positions, zero when there is no endpoint.
    var before = forward[unsafe_offset=i]
    var after = backward[unsafe_offset=Int(rows) - 1 - i]
    var selected = UInt32(0)
    if before != 0 and after != 0:
        var next = rows + 1 - after
        var row = UInt32(i + 1)
        # The CPU takes the later endpoint at an exact midpoint.
        selected = before if row - before < next - row else next
    forward[unsafe_offset=i] = selected
