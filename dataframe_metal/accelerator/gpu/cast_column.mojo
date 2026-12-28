"""Convert one native column at a time, preserving validity and cast faults."""
from max.gpu import global_idx
from std.memory import bitcast, Pointer
from .filter_sum import _valid
from .native_cast import native_cast_bits
from .double_cast import double_to_float, double_to_signed, signed_to_double
from .soft_binary64 import widen_binary32


def cast_column[
    D: DType, T: DType
](
    source: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    values: Pointer[Scalar[T], MutUntrackedOrigin],
    states: Pointer[UInt8, MutUntrackedOrigin],
    offset: Int64,
    bit_offset: UInt32,
    nullable: UInt32,
    rows: UInt32,
):
    var i = global_idx.x
    if i >= Int(rows):
        return
    values[unsafe_offset=i] = Scalar[T](0)
    if nullable and not _valid(bits, bit_offset, i):
        states[unsafe_offset=i] = 0
        return
    var value = source[unsafe_offset=Int(offset) + i]
    # UInt64 buffers carry binary64 encodings. Keep this distinction
    # local to standalone casts, outside the fused Float32 evaluator.
    comptime if T == DType.uint64:
        comptime if D == DType.float32:
            values[unsafe_offset=i] = widen_binary32(
                bitcast[DType.uint32](value)
            ).cast[T]()
        else:
            values[unsafe_offset=i] = signed_to_double(
                value.cast[DType.int64]()
            ).cast[T]()
        states[unsafe_offset=i] = 1
        return
    elif D == DType.uint64:
        comptime if T == DType.float32:
            values[unsafe_offset=i] = bitcast[DType.float32](
                double_to_float(value.cast[DType.uint64]())
            ).cast[T]()
        else:
            var integer = double_to_signed(
                value.cast[DType.uint64](), T == DType.int32
            )
            if integer[1]:
                states[unsafe_offset=i] = 2
                return
            values[unsafe_offset=i] = bitcast[DType.int64](integer[0]).cast[T]()
        states[unsafe_offset=i] = 1
        return
    var raw: UInt64
    comptime if D == DType.float32:
        raw = UInt64(bitcast[DType.uint32](value))
    else:
        raw = bitcast[DType.uint64](value.cast[DType.int64]())
    comptime src = 0 if D == DType.int32 else 1 if D == DType.int64 else 2
    comptime dst = 0 if T == DType.int32 else 1 if T == DType.int64 else 2
    var converted = native_cast_bits(raw, UInt32(src), UInt32(dst))
    if converted[1]:
        states[unsafe_offset=i] = 2
        return
    comptime if T == DType.float32:
        values[unsafe_offset=i] = bitcast[DType.float32](
            UInt32(converted[0])
        ).cast[T]()
    else:
        values[unsafe_offset=i] = bitcast[DType.int64](converted[0]).cast[T]()
    states[unsafe_offset=i] = 1
