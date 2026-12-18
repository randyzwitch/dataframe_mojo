"""Shared signed Int64 arithmetic; callers supply their error vocabulary."""
from std.sys.intrinsics import llvm_intrinsic, _RegisterPackType

# Ends the message of a sum, difference or product out of its type's range.
comptime OVERFLOW = " overflow; cast the input to a wider type first"


@always_inline
def add[message: StaticString](a: Int64, b: Int64) raises -> Int64:
    if (b > 0 and a > Int64.max - b) or (b < 0 and a < Int64.min - b):
        raise Error(message)
    return a + b


@always_inline
def sub[message: StaticString](a: Int64, b: Int64) raises -> Int64:
    # Test the difference directly: negating MIN would itself overflow.
    if (b > 0 and a < Int64.min + b) or (b < 0 and a > Int64.max + b):
        raise Error(message)
    return a - b


@always_inline
def mul[message: StaticString](a: Int64, b: Int64) raises -> Int64:
    # Unsigned magnitudes represent abs(MIN). Only negative products may
    # have magnitude 2**63; zero retains the normal signed result.
    var negative = (a < 0) != (b < 0)
    var left = a.cast[DType.uint64]()
    var right = b.cast[DType.uint64]()
    left = UInt64(0) - left if a < 0 else left
    right = UInt64(0) - right if b < 0 else right
    var limit = (UInt64(1) << 63) - UInt64(not negative)
    if right != 0 and left > limit // right:
        raise Error(message)
    var magnitude = left * right
    var result = UInt64(0) - magnitude if negative else magnitude
    return result.cast[DType.int64]()


# 128-bit integers have no wider type to compute in, so their checks use the
# processor's overflow flag through the compiler's checked-arithmetic
# operations.


@always_inline
def wide_add[D: DType](a: Scalar[D], b: Scalar[D]) -> Tuple[Scalar[D], Bool]:
    """`a + b` for a 128-bit `D` and whether it overflowed."""
    comptime name = "llvm.sadd.with.overflow" if D.is_signed() else "llvm.uadd.with.overflow"
    var r = llvm_intrinsic[name, _RegisterPackType[Scalar[D], Bool]](a, b)
    return (r[0], r[1])


@always_inline
def wide_sub[D: DType](a: Scalar[D], b: Scalar[D]) -> Tuple[Scalar[D], Bool]:
    """`a - b` for a 128-bit `D` and whether it overflowed."""
    comptime name = "llvm.ssub.with.overflow" if D.is_signed() else "llvm.usub.with.overflow"
    var r = llvm_intrinsic[name, _RegisterPackType[Scalar[D], Bool]](a, b)
    return (r[0], r[1])


@always_inline
def wide_mul[D: DType](a: Scalar[D], b: Scalar[D]) -> Tuple[Scalar[D], Bool]:
    """`a * b` for a 128-bit `D` and whether it overflowed."""
    comptime name = "llvm.smul.with.overflow" if D.is_signed() else "llvm.umul.with.overflow"
    var r = llvm_intrinsic[name, _RegisterPackType[Scalar[D], Bool]](a, b)
    return (r[0], r[1])
