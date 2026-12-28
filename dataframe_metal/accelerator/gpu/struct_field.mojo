from max.gpu import global_idx
from std.memory import Pointer


def _intersect(
    masks: Pointer[UInt8, UntrackedOrigin[mut=False]],
    count: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i < Int(count):
        output[unsafe_offset=i] = (
            masks[unsafe_offset=i] & masks[unsafe_offset=i + Int(count)]
        )
