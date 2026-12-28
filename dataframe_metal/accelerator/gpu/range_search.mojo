"""Search one boundary per inequality probe; no pair-sized device buffer."""
from max.gpu import global_idx
from std.memory import Pointer
from .asof_search import _bound
from .filter_sum import _valid


def range_boundaries[
    dtype: DType
](
    probes: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    bitmap: Pointer[UInt8, UntrackedOrigin[mut=False]],
    points: Pointer[Scalar[dtype], UntrackedOrigin[mut=False]],
    rows: UInt32,
    count: UInt32,
    probe_offset: Int64,
    bit_offset: UInt32,
    point_offset: Int64,
    nullable: UInt32,
    upper: UInt32,
    boundaries: Pointer[UInt32, MutUntrackedOrigin],
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    if nullable != 0 and not _valid(bitmap, bit_offset, i):
        boundaries[unsafe_offset=i] = UInt32.max
        return
    var value = probes[unsafe_offset=Int(probe_offset) + i]
    boundaries[unsafe_offset=i] = UInt32(
        _bound[dtype](
            points, Int(point_offset), 0, Int(count), value, upper != 0
        )
    )
