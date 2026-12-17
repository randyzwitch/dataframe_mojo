"""Bulk fixed-width row gathering over typed storage."""
from dataframe.storage.column import Column, _validity_bit
from std.memory import Pointer, unsafe_memcpy


# Runs of consecutive rows shorter than this are copied value by value.
comptime _SHORT_RUN = 16


def gather_scalars[
    D: DType
](
    column: Column[Scalar[D]],
    indices: List[Int],
    allow_missing: Bool,
    first: Int = 0,
    last: Int = -1,
    base: Int = 0,
) raises -> Column[Scalar[D]]:
    """Rows of a fixed-width column, in bulk (#328).

    One pass checks bounds; values are then copied with one memcpy per run
    of consecutive source rows, which filters produce in long stretches.
    Validity is gathered only when the source has nulls or a row is missing
    (-1 with allow_missing, as outer joins pass); missing rows hold zero.
    """
    var n = (len(indices) if last < 0 else last) - first
    return _gather_scalars[D, False](
        column,
        Int(indices.unsafe_ptr().unsafe_offset(first)),
        n,
        allow_missing,
        base,
    )


def gather_compact_scalars[
    D: DType
](
    column: Column[Scalar[D]], indices: Span[UInt32, _], base: Int
) raises -> Column[Scalar[D]]:
    return _gather_scalars[D, True](
        column, Int(indices.unsafe_ptr()), len(indices), False, base
    )


@always_inline
def _row[compact: Bool](address: Int, offset: Int) -> Int:
    comptime if compact:
        return Int(
            Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=address)[
                unsafe_offset=offset
            ]
        )
    else:
        return Pointer[Int, ImmutAnyOrigin](unsafe_from_address=address)[
            unsafe_offset=offset
        ]


def _gather_scalars[
    D: DType, compact: Bool
](
    column: Column[Scalar[D]], rows: Int, n: Int, allow_missing: Bool, base: Int
) raises -> Column[Scalar[D]]:
    var limit = len(column)
    var missing = False
    # Every position is written below: copied rows by the run copies, and
    # missing rows (-1) with an explicit zero, so nothing is filled first.
    var values = List[Scalar[D]](unsafe_uninit_length=n)
    var src = column._ptr()
    var dst = values.unsafe_ptr()
    var k = 0
    # One pass: bounds checks ride along with run detection.
    while k < n:
        var row = _row[compact](rows, k)
        if row != -1:
            row -= base
        if row < 0 or row >= limit:
            if row == -1 and allow_missing:
                missing = True
                dst.unsafe_offset(k)[] = 0
                k += 1
                continue
            raise Error("Column index out of bounds")
        var end = k + 1
        var next = row + 1
        while end < n and _row[compact](rows, end) - base == next:
            end += 1
            next += 1
        if next > limit:
            raise Error("Column index out of bounds")
        if end - k < _SHORT_RUN:
            # A short run is copied value by value: the call would cost
            # more than the copy (a selective filter's rows come in runs
            # of one or two).
            for j in range(end - k):
                dst.unsafe_offset(k + j)[] = src.unsafe_offset(row + j)[]
        else:
            unsafe_memcpy(
                dest=dst.unsafe_offset(k),
                src=src.unsafe_offset(row),
                count=end - k,
            )
        k = end
    ref source_bits = column._bits[]
    var bits = List[UInt8]()
    if missing or len(source_bits) > 0:
        bits = List[UInt8](length=(n + 7) // 8, fill=0)
        for at in range(n):
            var row = _row[compact](rows, at)
            if row == -1:
                continue
            row -= base
            if _validity_bit(source_bits, column._offset + row):
                bits[at >> 3] |= UInt8(1) << UInt8(at & 7)
    return Column[Scalar[D]](values=values^, bits=bits^)
