"""Bounded local dictionary tuple collisions for packed-group placement."""
from std.memory import ArcPointer
from std.random.philox import Random
from dataframe import DataFrame
from .accelerator.gpu.dictionary_pair import SIMD_WIDTH
from .dictionary_domain import DictionaryCodeMap
from .group_properties import _extend_sample


def dictionary_tuple_locality(
    frame: DataFrame,
    keys: List[String],
    sizes: List[Int],
    mappings: List[ArcPointer[DictionaryCodeMap]],
) raises -> String:
    """Collision frequency across adjacent rows and across one SIMD group.

    Equal global histograms can have different local atomic contention. Read
    at most 64 triples of signed codes, across the logical row windows. Each
    triple lies in its own stratum so the chunk cursors only move forward.
    """
    var rows = frame.height()
    var samples = min(64, rows // (SIMD_WIDTH + 1))
    if not samples:
        return String(":locality_v1:short")
    var positions = List[Int](capacity=3 * samples)
    var random = Random(seed=0xBADC0FFEE)
    for i in range(samples):
        var lo = rows * i // samples
        var hi = rows * (i + 1) // samples - SIMD_WIDTH
        var draw = random.step()
        var row = lo + Int(UInt64(draw[0]) % UInt64(hi - lo))
        positions.append(row)
        positions.append(row + 1)
        positions.append(row + SIMD_WIDTH)

    # At most two 16-bit dictionary domains plus a distinct null code fit in
    # an Int. Encode the tuple directly, including per-span translations.
    var codes = List[Int](length=len(positions), fill=0)
    var nulls = List[Bool](length=len(positions), fill=False)
    for i in range(len(keys)):
        var column = frame.column(keys[i])
        var result: Int
        if mappings and mappings[i][].ends:
            result = _extend_sample[DType.int32, True, True](
                column, positions, codes, nulls, sizes[i], mappings[i][]
            )
        else:
            result = _extend_sample[DType.int32, True](
                column, positions, codes, nulls, sizes[i]
            )
        if result < 0:
            return String(":locality_v1:unknown")
    var adjacent = 0
    var strided = 0
    for i in range(samples):
        var at = 3 * i
        adjacent += Int(codes[at] == codes[at + 1])
        strided += Int(codes[at] == codes[at + 2])
    # Broad bands allow independently drawn inputs to reuse the fit.
    return (
        ":locality_v1:adjacent"
        + String(
            Int(4 * adjacent >= samples) + Int(4 * adjacent >= 3 * samples)
        )
        + ":stride32_"
        + String(Int(4 * strided >= samples) + Int(4 * strided >= 3 * samples))
    )
