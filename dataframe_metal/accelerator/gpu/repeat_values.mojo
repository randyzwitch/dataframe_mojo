"""Expand typed values from list offsets without uploading per-child tickets."""
from max.gpu import global_idx
from std.memory import Pointer


def expand_repeated[
    V: DType
](
    values: Pointer[Scalar[V], UntrackedOrigin[mut=False]],
    value_offset: UInt32,
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bit_offset: UInt32,
    nullable: UInt32,
    ends: Pointer[Int64, UntrackedOrigin[mut=False]],
    parents: UInt32,
    start: UInt32,
    count: UInt32,
    output: Pointer[Scalar[V], MutUntrackedOrigin],
    flags: Pointer[UInt8, MutUntrackedOrigin],
):
    var i = Int(global_idx.x)
    if i >= Int(count):
        return
    var target = Int64(start) + Int64(i)
    var lo = 0
    var hi = Int(parents)
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if ends[unsafe_offset=mid + 1] <= target:
            lo = mid + 1
        else:
            hi = mid
    var bit = Int(bit_offset) + lo
    var valid = (
        nullable == 0
        or ((validity[unsafe_offset=bit >> 3] >> UInt8(bit & 7)) & 1) != 0
    )
    flags[unsafe_offset=i] = UInt8(valid)
    output[unsafe_offset=i] = values[
        unsafe_offset=Int(value_offset) + lo
    ] if valid else Scalar[V](0)
