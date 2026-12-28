"""Compact doubled device slots in place, retaining embedded NUL bytes."""


def compact_escape(mut data: List[UInt8], mut offsets: List[Int64]):
    var start = 0
    var written = 0
    for row in range(1, len(offsets)):
        var end = Int(offsets[row])
        for i in range(start, end, 2):
            if data[i] != 0:
                data[written] = data[i]
                written += 1
            data[written] = data[i + 1]
            written += 1
        offsets[row] = Int64(written)
        start = end
    data.resize(written, fill=0)
