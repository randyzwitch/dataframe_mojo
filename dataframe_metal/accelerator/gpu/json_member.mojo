"""Find a field by name within validated flat JSON records."""
from max.gpu import global_idx
from std.memory import Pointer


def locate_member(
    data: Pointer[UInt8, UntrackedOrigin[mut=False]],
    starts: Pointer[Int32, UntrackedOrigin[mut=False]],
    count: UInt32,
    spans: Pointer[Int32, MutUntrackedOrigin],
):
    var row = global_idx.x
    if row >= Int(count):
        return
    spans[unsafe_offset=2 * row] = -1
    spans[unsafe_offset=2 * row + 1] = -1
    var i = Int(starts[unsafe_offset=row])
    var end = Int(starts[unsafe_offset=row + 1])
    var size = Int(starts[])
    while i < end:
        if data[unsafe_offset=i] != 34:
            i += 1
            continue
        i += 1
        var key = i
        while i < end and data[unsafe_offset=i] != 34:
            i += 1
        var match_key = i - key == size
        if match_key:
            for k in range(size):
                if data[unsafe_offset=key + k] != data[unsafe_offset=k]:
                    match_key = False
        i += 1
        while i < end and data[unsafe_offset=i] <= 32:
            i += 1
        if i >= end or data[unsafe_offset=i] != 58:
            continue
        i += 1
        while i < end and data[unsafe_offset=i] <= 32:
            i += 1
        if match_key and i < end:
            var quoted = data[unsafe_offset=i] == 34
            if quoted:
                i += 1
            spans[unsafe_offset=2 * row] = Int32(i)
            while i < end:
                var c = data[unsafe_offset=i]
                if (quoted and c == 34) or (
                    not quoted and (c <= 32 or c == 44 or c == 125)
                ):
                    break
                i += 1
            spans[unsafe_offset=2 * row + 1] = Int32(i)
            return
