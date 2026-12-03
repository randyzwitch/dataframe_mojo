"""UInt128 columns as Int128 ones, for the kernels that hold 128-bit values
as Int128 words: the same bits (equal exactly when the values are, and what
unsigned totals add as), or the bits with the top one flipped, which order
as the unsigned values do.
"""
from dataframe.dtype import DataType
from dataframe.series import Series
from dataframe.storage.column import Column, _copy_validity

comptime _TOP_BIT = UInt128(1) << 127


@always_inline
def order_word(value: UInt128) -> Int128:
    """An Int128 that orders among others as `value` does."""
    return (value ^ _TOP_BIT).cast[DType.int128]()


@always_inline
def from_order_word(word: Int128) -> UInt128:
    """Undo `order_word`."""
    return word.cast[DType.uint128]() ^ _TOP_BIT


def _retyped[
    A: DType, B: DType
](column: Column[Scalar[A]]) -> Column[Scalar[B]]:
    """The column's own buffers read as another 128-bit integer type."""
    comptime assert (A == DType.int128 and B == DType.uint128) or (
        A == DType.uint128 and B == DType.int128
    ), "only the 128-bit integers share a layout"
    return Pointer(to=column).unsafe_bitcast[Column[Scalar[B]]]()[].copy()


def signed_bits(series: Series) raises -> Series:
    """A UInt128 column as the Int128 column of the same bits, without
    copying values; any other column as it is."""
    if series.dtype() != DataType.UINT128:
        return series.copy()
    var whole = series.rechunk() if series.is_chunked() else series.copy()
    return Series(
        series.name(),
        _retyped[DType.uint128, DType.int128](whole._data[Column[UInt128]]),
    )


def unsigned_bits(series: Series) raises -> Series:
    """Undo `signed_bits`."""
    var whole = series.rechunk() if series.is_chunked() else series.copy()
    return Series(
        series.name(),
        _retyped[DType.int128, DType.uint128](whole._data[Column[Int128]]),
    )


def ordered_bits(series: Series) raises -> Series:
    """A UInt128 column as Int128 values in the same order; any other column
    as it is."""
    if series.dtype() != DataType.UINT128:
        return series.copy()
    var whole = series.rechunk() if series.is_chunked() else series.copy()
    ref column = whole._data[Column[UInt128]]
    var n = len(column)
    var source = column._ptr()
    var values = List[Int128](unsafe_uninit_length=n)
    for i in range(n):
        values[i] = order_word(source[unsafe_offset=i])
    return Series(
        series.name(),
        Column[Int128](
            values=values^,
            bits=_copy_validity(column._bits[], column._offset, n),
        ),
    )


def from_ordered_bits(series: Series) raises -> Series:
    """Undo `ordered_bits`."""
    var whole = series.rechunk() if series.is_chunked() else series.copy()
    ref column = whole._data[Column[Int128]]
    var n = len(column)
    var source = column._ptr()
    var values = List[UInt128](unsafe_uninit_length=n)
    for i in range(n):
        values[i] = from_order_word(source[unsafe_offset=i])
    return Series(
        series.name(),
        Column[UInt128](
            values=values^,
            bits=_copy_validity(column._bits[], column._offset, n),
        ),
    )
