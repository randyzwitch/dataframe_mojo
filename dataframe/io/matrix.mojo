"""Row-major or column-major CPU buffers for numeric model inputs."""

from std.bit import count_trailing_zeros
from std.math import isnan, nan
from std.sys import size_of
from dataframe.dtype import DataType, NUMERIC_DTYPES
from dataframe.frame import DataFrame
from dataframe.series import Series
from dataframe.storage.column import Column


def _elements[D: DType](rows: Int, cols: Int) raises -> Int:
    if (
        rows < 0
        or cols < 0
        or (rows and cols > Int.max // size_of[Scalar[D]]() // rows)
    ):
        raise Error("Matrix byte length overflow")
    return rows * cols


def _pack[
    S: DType, D: DType
](
    column: Column[Scalar[S]],
    mut values: List[Scalar[D]],
    first: Int,
    stride: Int,
    null_as_nan: Bool,
) raises:
    for row in range(len(column)):
        var pos = first + row * stride
        if not column._valid(row):
            if not null_as_nan:
                raise Error("Null in matrix input")
            values[pos] = nan[D]()
            continue
        var x = column._get(row)
        var y = x.cast[D]()
        comptime if S.is_integral():
            # A Float64 round trip would miss integer loss above 2^53.
            var bits = x.cast[DType.uint64]()
            comptime if S.is_signed():
                if x < 0:
                    bits = UInt64(0) - bits
            comptime precision = 24 if D == DType.float32 else 53
            if bits and (bits >> count_trailing_zeros(bits)) >= (
                UInt64(1) << UInt64(precision)
            ):
                raise Error("Matrix conversion would lose integer precision")
        elif S == DType.float64 and D == DType.float32:
            if not isnan(x) and y.cast[S]() != x:
                raise Error(
                    "Matrix conversion would lose floating-point precision"
                )
        values[pos] = y


struct FeatureMatrix[dtype: DType](Copyable):
    """A dense, read-only CPU matrix with element strides and an owned lifetime.

    The result retains a compatible single column or packs one contiguous
    payload in frame column order. The only output types are Float32 and
    Float64. Numeric conversions must be exact. Valid NaNs are preserved.
    Nulls raise by default and may be converted to NaNs explicitly.
    """

    var _values: Column[Scalar[Self.dtype]]
    var _rows: Int
    var _cols: Int
    var _row_major: Bool
    var _shares: Bool

    def __init__(
        out self,
        frame: DataFrame,
        *,
        order: String = "C",
        null_as_nan: Bool = False,
        copy: Bool = False,
    ) raises:
        """Build from numeric columns in C (row) or F (column) order."""
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.float64
        )
        if order != "C" and order != "F":
            raise Error("Expected matrix order C or F")
        var rows = frame.height()
        var cols = frame.width()
        var n = _elements[Self.dtype](rows, cols)
        for source in frame._columns:
            var dtype = source.dtype()
            if (
                not (dtype.is_integer() or dtype.is_float())
                or dtype.bit_width() > 64
            ):
                raise Error(
                    "Expected integer or floating-point matrix input up to 64 bits"
                )
            if not null_as_nan and source.null_count():
                raise Error("Null in matrix input")
        self._rows = rows
        self._cols = cols
        self._row_major = order == "C"
        self._shares = False
        if cols == 1 and rows > 0 and not copy:
            ref only = frame._columns[0]
            if (
                only.dtype() == DataType.of(Self.dtype)
                and not only.is_chunked()
                and not only.null_count()
            ):
                ref native = only._data[Column[Scalar[Self.dtype]]]
                if not native._data.repeats():
                    self._values = native.copy()
                    self._shares = True
                    return
        var values = List[Scalar[Self.dtype]](length=n, fill=0)
        var stride = cols if order == "C" else 1
        for j in range(cols):
            ref source = frame._columns[j]
            var first = j if order == "C" else rows * j
            var written = 0
            for part in source.chunks():
                comptime for k in range(len(NUMERIC_DTYPES)):
                    comptime S = NUMERIC_DTYPES[k]
                    comptime if size_of[Scalar[S]]() <= 8:
                        if part.dtype() == DataType.of(S):
                            _pack[S, Self.dtype](
                                part._data[Column[Scalar[S]]],
                                values,
                                first + written * stride,
                                stride,
                                null_as_nan,
                            )
                            written += len(part)
            if written != rows:
                raise Error("Matrix column length or storage mismatch")
        self._values = Column[Scalar[Self.dtype]](values^)

    def shape(self) -> Tuple[Int, Int]:
        """Return (rows, columns)."""
        return (self._rows, self._cols)

    def strides(self) -> Tuple[Int, Int]:
        """Return the row and column strides in elements."""
        if self._row_major:
            return (self._cols, 1)
        return (1, self._rows)

    def shares_input(self) -> Bool:
        """Whether the input column owns the shared contiguous payload."""
        return self._shares

    def packed_bytes(self) -> Int:
        """Bytes in the newly allocated payload, excluding shared storage."""
        return (
            0 if self._shares else len(self._values)
            * size_of[Scalar[Self.dtype]]()
        )

    def value(self, row: Int, column: Int) raises -> Scalar[Self.dtype]:
        """Read one element with bounds checks on both dimensions."""
        if row < 0 or row >= self._rows or column < 0 or column >= self._cols:
            raise Error("Matrix index out of range")
        var steps = self.strides()
        return self._values._get(row * steps[0] + column * steps[1])

    def values(self) -> Column[Scalar[Self.dtype]]:
        """Share the immutable contiguous storage in physical order."""
        return self._values.copy()
