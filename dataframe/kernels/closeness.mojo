"""Whether two numbers are equal within a tolerance.

The operands are walked together a block of rows at a time. A block lies
inside one chunk of each operand, so operands cut into chunks at different
rows need no copy to line up, and only the block being compared is ever
widened to Float64. The answer and its validity are written as bits as
they are produced, eight rows to a byte: the tolerance test runs on eight
Float64 lanes at once wherever a whole output byte is being written, and a
row at a time for the rows before and after.
"""
from std.collections import Optional
from std.math import isinf, isnan
from std.memory import Pointer, pack_bits
from dataframe.dtype import DataType
from dataframe.series import Series
from dataframe.storage.bitmap import _bitmap_word
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.buffer import _Buffer
from dataframe.storage.column import Column

# Rows widened and compared at a time: two blocks of Float64 are 16 KiB,
# which stays in the first-level cache beside the rows being read.
comptime _BLOCK = 1024

# The types widened to Float64 lane by lane. Float64 itself is read in
# place; every other numeric type (128-bit integers, Float16, decimals) is
# cast a block at a time.
comptime _WIDENED: Array[DType, 9] = [
    DType.float32,
    DType.int64,
    DType.int32,
    DType.int16,
    DType.int8,
    DType.uint64,
    DType.uint32,
    DType.uint16,
    DType.uint8,
]


struct _Operand(Movable):
    """A forward cursor over one operand's rows as Float64 values and
    validity bits. `load` readies the next rows of the current chunk and
    `advance` steps past them. An operand of one row is read for every
    row: its value fills the block buffer once."""

    var chunks: List[Series]
    var chunk: Int
    var row: Int
    var scalar: Bool
    var scalar_valid: Bool
    var buffer: List[Float64]
    # A block cast by the general path, kept alive while it is read.
    var cast: Optional[Series]
    # Address of the loaded rows' values.
    var values: Int
    # The loaded rows' validity: a bitmap (empty when every row is valid)
    # and the bit of the first loaded row.
    var bits: _Buffer[UInt8]
    var bit: Int

    def __init__(out self, input: Series) raises:
        self.chunks = input.chunks()
        self.chunk = 0
        self.row = 0
        self.scalar = len(input) == 1
        self.scalar_valid = True
        self.buffer = List[Float64](length=_BLOCK, fill=0)
        self.cast = None
        self.values = Int(self.buffer.unsafe_ptr())
        self.bits = _Buffer(List[UInt8]())
        self.bit = 0
        if self.scalar:
            var one = input.rechunk() if input.is_chunked() else input.copy()
            if one.dtype() != DataType.FLOAT64:
                one = one.cast(DataType.FLOAT64)
            ref column = one._data[Column[Float64]]
            self.scalar_valid = column._valid(0)
            for i in range(_BLOCK):
                self.buffer[i] = column._get(0)
        else:
            self._skip_empty()

    def _skip_empty(mut self):
        while self.row == len(self.chunks[self.chunk]) and self.chunk + 1 < len(
            self.chunks
        ):
            self.chunk += 1
            self.row = 0

    def available(self, remaining: Int) -> Int:
        """How many of the next `remaining` rows the current chunk holds."""
        if self.scalar:
            return remaining
        return min(remaining, len(self.chunks[self.chunk]) - self.row)

    def advance(mut self, count: Int):
        if not self.scalar:
            self.row += count
            self._skip_empty()

    def load(mut self, count: Int) raises:
        """Ready the next `count` rows, all in the current chunk (at most
        `_BLOCK`)."""
        if self.scalar:
            return
        var series = self.chunks[self.chunk].copy()
        if series.dtype() == DataType.FLOAT64:
            self._point(series._data[Column[Float64]], self.row)
            return
        comptime for k in range(len(_WIDENED)):
            comptime D = _WIDENED[k]
            if series.dtype() == DataType.of(D):
                ref column = series._data[Column[Scalar[D]]]
                var source = column._ptr().unsafe_offset(self.row)
                var out = self.buffer.unsafe_ptr()
                for i in range(count):
                    out[unsafe_offset=i] = source[unsafe_offset=i].cast[
                        DType.float64
                    ]()
                self.values = Int(out)
                self.bits = column._bits.copy()
                self.bit = column._offset + self.row
                return
        var block = series.slice(self.row, count).cast(DataType.FLOAT64)
        if block.is_chunked():
            block = block.rechunk()
        self._point(block._data[Column[Float64]], 0)
        self.cast = Optional(block^)

    def _point(mut self, column: Column[Float64], row: Int):
        """Read values and validity in place from `row` of a column that
        the cursor keeps alive."""
        self.values = Int(column._ptr().unsafe_offset(row))
        self.bits = column._bits.copy()
        self.bit = column._offset + row

    @always_inline
    def valid(self, relative: Int, count: Int) -> UInt8:
        """Validity of `count` (at most 8) loaded rows from row `relative`
        of the block, the first in bit 0."""
        if self.scalar:
            return UInt8(
                (UInt16(1) << UInt16(count)) - 1
            ) if self.scalar_valid else UInt8(0)
        return _bitmap_word[DType.uint8](
            self.bits[].span(), self.bit + relative, count, 255
        )


@always_inline
def _close(
    x: Float64, y: Float64, abs_tol: Float64, rel_tol: Float64, nans_equal: Bool
) -> Bool:
    if isnan(x) or isnan(y):
        return nans_equal and isnan(x) and isnan(y)
    if x == y:
        # Equal values, equal infinities included.
        return True
    if isinf(x) or isinf(y):
        return False
    return abs(x - y) <= max(rel_tol * max(abs(x), abs(y)), abs_tol)


@always_inline
def _close_lanes(
    x: SIMD[DType.float64, 8],
    y: SIMD[DType.float64, 8],
    abs_tol: Float64,
    rel_tol: Float64,
    nans_equal: Bool,
) -> UInt8:
    """`_close` of eight rows, row 0 in bit 0. Every branch of `_close` is
    worked out for all the lanes with the same Float64 operations in the
    same order, and each lane then takes the answer of the branch it
    belongs to, so each bit is the one `_close` gives."""
    comptime Lanes = SIMD[DType.float64, 8]
    var x_nan = x.ne(x)
    var y_nan = y.ne(y)
    var x_size = abs(x)
    var y_size = abs(y)
    var infinity = Lanes(Float64(1) / Float64(0))
    var infinite = x_size.eq(infinity) | y_size.eq(infinity)
    # The larger of two values that are not NaN, as `max` gives; lanes
    # holding a NaN take their answer from the NaN branch below.
    var size = x_size.gt(y_size).select(x_size, y_size)
    var relative = Lanes(rel_tol) * size
    var bound = relative.gt(Lanes(abs_tol)).select(relative, Lanes(abs_tol))
    var near = abs(x - y).le(bound)
    # An infinity is close only to itself; x - y of two finite values may
    # overflow to infinity, which is within no finite bound.
    var close = x.eq(y) | (near & ~infinite)
    var nans = x_nan & y_nan
    if not nans_equal:
        nans = SIMD[DType.bool, 8](fill=False)
    return pack_bits[DType.uint8]((x_nan | y_nan).select(nans, close))


@always_inline
def _close_bits(
    xs: Pointer[Float64, MutAnyOrigin],
    ys: Pointer[Float64, MutAnyOrigin],
    start: Int,
    count: Int,
    abs_tol: Float64,
    rel_tol: Float64,
    nans_equal: Bool,
) -> UInt8:
    """`_close` of `count` (under 8) rows from `start`, the first in bit
    0."""
    var close = UInt8(0)
    for k in range(count):
        close |= UInt8(
            _close(
                xs[unsafe_offset=start + k],
                ys[unsafe_offset=start + k],
                abs_tol,
                rel_tol,
                nans_equal,
            )
        ) << UInt8(k)
    return close


def is_close(
    left: Series,
    right: Series,
    abs_tol: Float64,
    rel_tol: Float64,
    nans_equal: Bool,
) raises -> Series:
    """`|a - b| <= max(rel_tol * max(|a|, |b|), abs_tol)` row by row, read
    as Float64. Equal infinities are close and other infinities are not;
    NaN is close only to NaN, and only with `nans_equal`. A null on either
    side gives null. A single-row side is read for every row."""
    if len(left) != len(right) and len(left) != 1 and len(right) != 1:
        raise Error("Incompatible expression lengths")
    var n = 0
    if len(left) != 0 and len(right) != 0:
        n = max(len(left), len(right))
    var flags = List[UInt8](length=(n + 7) // 8, fill=0)
    # With no null on either side every row is valid, which the empty
    # bitmap says without an allocation.
    var nulls = left.null_count() > 0 or right.null_count() > 0
    var valid = List[UInt8](length=(n + 7) // 8 if nulls else 0, fill=0)
    if n == 0:
        return Series("", BoolColumn(values=flags^, bits=valid^, length=0))
    var a = _Operand(left)
    var b = _Operand(right)
    var row = 0
    while row < n:
        var count = min(_BLOCK, a.available(n - row), b.available(n - row))
        a.load(count)
        b.load(count)
        var xs = Pointer[Float64, MutAnyOrigin](unsafe_from_address=a.values)
        var ys = Pointer[Float64, MutAnyOrigin](unsafe_from_address=b.values)
        # A block may start anywhere in an output byte, since chunks end
        # anywhere. The rows that finish that byte go one at a time, then
        # whole bytes of eight rows, then the rows left over.
        var i = 0
        while i < count:
            var shift = UInt8((row + i) & 7)
            var step = min(8 - Int(shift), count - i)
            var close: UInt8
            if step == 8:
                close = _close_lanes(
                    xs.unsafe_load[width=8](i),
                    ys.unsafe_load[width=8](i),
                    abs_tol,
                    rel_tol,
                    nans_equal,
                )
            else:
                close = _close_bits(
                    xs, ys, i, step, abs_tol, rel_tol, nans_equal
                )
            if nulls:
                # A null row's values are undefined: its answer bit stays
                # 0 so that the output's bytes depend only on the rows.
                var ok = a.valid(i, step) & b.valid(i, step)
                close &= ok
                valid[(row + i) >> 3] |= ok << shift
            flags[(row + i) >> 3] |= close << shift
            i += step
        a.advance(count)
        b.advance(count)
        row += count
    return Series("", BoolColumn(values=flags^, bits=valid^, length=n))
