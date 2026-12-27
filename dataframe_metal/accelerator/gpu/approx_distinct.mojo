"""Emit one packed register index and rank per row."""
from max.gpu import global_idx
from std.memory import Pointer
from std.bit import count_leading_zeros
from dataframe.kernels.distinct_statistics import _mix, _hash_value


def register_entries(
    source: Pointer[Int32, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = Int(global_idx.x)
    if row >= Int(rows):
        return
    var bit = offset + UInt64(row)
    var hash = UInt64(0xA2B8452D38EAF631)
    if (
        nullable == 0
        or ((validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) != 0
    ):
        var value = source[unsafe_offset=row]
        hash = _mix(
            _hash_value[DType.int32](value) ^ UInt64(0xCB9F145237A051ED)
        )
    var rank = UInt32(1 + count_leading_zeros((hash << 8) | UInt64(128)))
    output[unsafe_offset=row] = (UInt32(hash >> 56) << 8) | rank
