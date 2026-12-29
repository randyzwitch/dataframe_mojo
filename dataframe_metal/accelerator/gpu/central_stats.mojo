"""Bounded centered power sums of integers through 32 bits, without device Float64."""
from max.gpu import global_idx
from std.memory import Pointer
from std.sys import size_of

comptime TILE = 128
comptime WORDS = 14


def _present(
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    offset: Int64,
    has_bits: UInt32,
    i: Int,
) -> Bool:
    if not has_bits:
        return True
    var bit = Int(offset) + i
    return (bits[unsafe_offset=bit // 8] & (UInt8(1) << UInt8(bit % 8))) != 0


def central_integer[
    D: DType
](
    values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    value_offset: Int64,
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bit_offset: Int64,
    has_bits: UInt32,
    rows: UInt32,
    outputs: UInt32,
    first: UInt32,
    width: UInt32,
    before: UInt32,
    output: Pointer[Int64, MutUntrackedOrigin],
):
    # The full range spans at most 2^32 - 1 for every admitted type.
    # The sum of 128 UInt32 values stays below 2^39 before centering.
    comptime assert (
        D.is_integral() and D != DType.bool and size_of[Scalar[D]]() <= 4
    )
    var lane = global_idx.x
    if lane >= Int(outputs):
        return
    # A global tile covers 128 consecutive values. A rolling tile covers
    # a window around one output, clipped at either end of the source.
    var left = lane * TILE if width == 0 else Int(first) + lane - Int(before)
    var start = max(0, left)
    var end = min(Int(rows), left + (TILE if width == 0 else Int(width)))
    var n = Int64(0)
    var total = Int64(0)
    for i in range(start, end):
        if _present(bits, bit_offset, has_bits, i):
            n += 1
            total += Int64(values[unsafe_offset=Int(value_offset) + i])
    # Center at the nearest integer. The residual mean is at most 1/2,
    # including for negative inputs. Handle empty tiles without division by zero.
    var center = (total + n // 2) // max(n, Int64(1))
    var a = Int64(0)
    var b = Int64(0)
    var c = Int64(0)
    var p = Int64(0)
    var q = Int64(0)
    var r = Int64(0)
    var u = Int64(0)
    var v = Int64(0)
    var w = Int64(0)
    var y = Int64(0)
    var z = Int64(0)
    for i in range(start, end):
        if not _present(bits, bit_offset, has_bits, i):
            continue
        var x = Int64(values[unsafe_offset=Int(value_offset) + i]) - center
        # abs(x) < 2^32. Split the unsigned square into base-2^22 digits.
        # Each cubic term is below 2^54 in magnitude and each quartic
        # coefficient below 3 * 2^44. Summing 128 rows fits signed Int64.
        var magnitude = UInt64(abs(x))
        var square = magnitude * magnitude
        var lo = Int64(square & 4194303)
        var mid = Int64((square >> 22) & 4194303)
        var hi = Int64(square >> 44)
        a += lo
        b += mid
        c += hi
        p += x * lo
        q += x * mid
        r += x * hi
        u += lo * lo
        v += 2 * lo * mid
        w += mid * mid + 2 * lo * hi
        y += 2 * mid * hi
        z += hi * hi
    var pos = lane * WORDS
    output[unsafe_offset=pos] = n
    output[unsafe_offset=pos + 1] = center
    output[unsafe_offset=pos + 2] = total - n * center
    output[unsafe_offset=pos + 3] = a
    output[unsafe_offset=pos + 4] = b
    output[unsafe_offset=pos + 5] = c
    output[unsafe_offset=pos + 6] = p
    output[unsafe_offset=pos + 7] = q
    output[unsafe_offset=pos + 8] = r
    output[unsafe_offset=pos + 9] = u
    output[unsafe_offset=pos + 10] = v
    output[unsafe_offset=pos + 11] = w
    output[unsafe_offset=pos + 12] = y
    output[unsafe_offset=pos + 13] = z
