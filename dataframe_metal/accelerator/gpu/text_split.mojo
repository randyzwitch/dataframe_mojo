"""Mark literal separator boundaries independently across UTF-8 bytes."""
from max.gpu import global_idx
from std.memory import Pointer


def split_marks(
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    count: UInt32,
    delimiter: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i < Int(count):
        output[unsafe_offset=i] = UInt8(
            data[unsafe_offset=i] == UInt8(delimiter)
        )
