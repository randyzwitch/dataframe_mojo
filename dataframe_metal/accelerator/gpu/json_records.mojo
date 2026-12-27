from max.gpu import global_idx
from std.memory import Pointer


def _encode(
    data: Pointer[Int32, UntrackedOrigin[mut=False]],
    rows: UInt32,
    width: UInt32,
    output: Pointer[UInt8, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    var base = i * 96
    var pos = base + 1
    if data[unsafe_offset=66 + i * 5] != 0:
        output[unsafe_offset=pos] = 123
        pos += 1
        for j in range(Int(width)):
            if j != 0:
                output[unsafe_offset=pos] = 44
                pos += 1
            output[unsafe_offset=pos] = 34
            pos += 1
            var length = Int(data[unsafe_offset=j])
            for k in range(length):
                output[unsafe_offset=pos] = UInt8(
                    data[unsafe_offset=2 + j * 32 + k]
                )
                pos += 1
            output[unsafe_offset=pos] = 34
            output[unsafe_offset=pos + 1] = 58
            pos += 2
            var at = 67 + i * 5 + j * 2
            if data[unsafe_offset=at] != 0:
                var value = data[unsafe_offset=at + 1]
                if value < 0:
                    output[unsafe_offset=pos] = 45
                    pos += 1
                var magnitude = UInt32(value)
                if value < 0:
                    magnitude = ~magnitude + 1
                var end = pos
                while True:
                    output[unsafe_offset=end] = UInt8(48 + magnitude % 10)
                    end += 1
                    magnitude = magnitude // 10
                    if magnitude == 0:
                        break
                var left = pos
                pos = end
                while left < end - 1:
                    end -= 1
                    var tmp = output[unsafe_offset=left]
                    output[unsafe_offset=left] = output[unsafe_offset=end]
                    output[unsafe_offset=end] = tmp
                    left += 1
                continue
            output[unsafe_offset=pos] = 110
            output[unsafe_offset=pos + 1] = 117
            output[unsafe_offset=pos + 2] = 108
            output[unsafe_offset=pos + 3] = 108
            pos += 4
        output[unsafe_offset=pos] = 125
        pos += 1
    else:
        output[unsafe_offset=pos] = 110
        output[unsafe_offset=pos + 1] = 117
        output[unsafe_offset=pos + 2] = 108
        output[unsafe_offset=pos + 3] = 108
        pos += 4
    output[unsafe_offset=base] = UInt8(pos - base - 1)
