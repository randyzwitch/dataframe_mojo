"""Apply a nullable numeric range before claiming a dictionary group."""
from max.gpu import global_idx
from std.memory import Pointer, bitcast
from .dictionary_pair import _fused_row
from .filter_sum import _valid
from .float_predicate import float_in_range
from .multi_reduce import Bytes, read_integer


def dictionary_filtered[
    single_key: Bool, sparse: Bool, translated: Bool
](
    left: Bytes,
    right: Bytes,
    left_bits: Bytes,
    right_bits: Bytes,
    v0: Bytes,
    v1: Bytes,
    v2: Bytes,
    v3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    d0: UInt64,
    d1: UInt64,
    d2: UInt64,
    d3: UInt64,
    predicate: Bytes,
    predicate_bits: Bytes,
    descriptor: UInt64,
    low: UInt64,
    high: UInt64,
    key_offsets: UInt64,
    flags: UInt32,
    labels: UInt64,
    base: UInt32,
    length: UInt32,
    slots: UInt32,
    stride: UInt32,
    state: Pointer[UInt32, MutUntrackedOrigin],
    left_domain: UInt64,
    right_domain: UInt64,
):
    var row = global_idx.x
    if row >= Int(length):
        return
    var keep = not (descriptor & 4) or _valid(
        predicate_bits, UInt32(descriptor >> 32), row
    )
    if keep:
        var tag = UInt32(descriptor & 3)
        if tag == 2:
            keep = float_in_range(
                predicate.unsafe_bitcast[Float32]()[unsafe_offset=row],
                bitcast[DType.float32](UInt32(low)),
                bitcast[DType.float32](UInt32(high)),
                UInt32(descriptor >> 3) & 3,
            )
        else:
            var value = read_integer(predicate, tag, row)
            keep = bitcast[DType.int64](low) <= value and value <= bitcast[
                DType.int64
            ](high)
    _fused_row[single_key, translated](
        row,
        left,
        right,
        left_bits,
        right_bits,
        v0,
        v1,
        v2,
        v3,
        b0,
        b1,
        b2,
        b3,
        d0,
        d1,
        d2,
        d3,
        UInt32(key_offsets),
        UInt32(key_offsets >> 32),
        flags,
        UInt32(labels),
        UInt32(labels >> 32),
        base,
        length,
        slots,
        stride,
        state,
        sparse,
        left_domain,
        right_domain,
        keep,
    )
