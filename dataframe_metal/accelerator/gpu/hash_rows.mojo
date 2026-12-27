from max.gpu import global_idx
from std.memory import Pointer
from dataframe.kernels.value_hash import _NULL_HASH, _SEED_SALT, _seeded
from dataframe.kernels.distinct_statistics import _mix, _hash_value


def hash_rows(
    source: Pointer[Int32, UntrackedOrigin[mut=False]],
    validity: Pointer[UInt8, UntrackedOrigin[mut=False]],
    offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    seed: UInt64,
    output: Pointer[UInt64, MutUntrackedOrigin],
):
    var row = Int(global_idx.x)
    if row < Int(rows):
        var value = _NULL_HASH
        var bit = offset + UInt64(row)
        if (
            nullable == 0
            or ((validity[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1)
            != 0
        ):
            value = _hash_value[DType.int32](source[unsafe_offset=row])
        output[unsafe_offset=row] = _seeded(value, _mix(seed + _SEED_SALT))
