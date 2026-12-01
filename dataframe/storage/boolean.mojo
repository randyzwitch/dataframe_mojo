"""Boolean columns with bit-packed values (Arrow layout).

Values are an LSB-first bitmap, like validity, so a Boolean column costs one
bit per row instead of one byte and exports to Arrow without converting.
Like `Column`, a column is a window (offset, length) onto reference-counted
buffers that are never mutated while shared.

Both buffers use the bitmap helpers in `column.mojo`, so windows at any
offset append, slice, and compact correctly.
"""
from dataframe.storage.bitmap import _bitmap_word
from dataframe.storage.buffer import _Buffer, _BufferData
from std.bit import pop_count
from std.memory import ArcPointer, Pointer, bitcast
from dataframe.storage.column import (
    Column,
    _append_bits,
    _bit,
    _copy_bits,
    _count_set,
    _pack_bits,
    _validity_bit,
    _count_valid,
    _copy_validity,
    _append_validity,
)


struct BoolColumn(Copyable, Sized):
    """A window onto shared, bit-packed values and validity."""

    var _data: _Buffer[UInt8]
    var _bits: _Buffer[UInt8]
    var _offset: Int
    var _length: Int

    def __init__(out self, values: List[Bool]):
        self._length = len(values)
        self._offset = 0
        self._data = _Buffer(_pack_bits(values))
        # No nulls: the empty bitmap, shared and never allocated.
        self._bits = _Buffer(List[UInt8]())

    def __init__(out self, values: List[Bool], valid: List[Bool]) raises:
        if len(values) != len(valid):
            raise Error("Column values and validity must have equal lengths")
        self = Self(values)
        self._bits = _Buffer(_pack_bits(valid))

    def __init__(out self, column: Column[Bool]) raises:
        """Pack a byte-per-value Boolean column."""
        var values = List[Bool](capacity=len(column))
        var valid = List[Bool](capacity=len(column))
        for i in range(len(column)):
            values.append(column._get(i))
            valid.append(column._valid(i))
        self = Self(values, valid)

    def __init__(
        out self,
        *,
        var values: List[UInt8],
        var bits: List[UInt8],
        length: Int,
    ):
        """Adopt finished value and validity bitmaps."""
        self._data = _Buffer(values^)
        self._bits = _Buffer(bits^)
        self._offset = 0
        self._length = length

    @staticmethod
    def _from_buffers(
        data: _Buffer[UInt8], bits: _Buffer[UInt8], offset: Int, length: Int
    ) -> Self:
        var result = Self(values=List[UInt8](), bits=List[UInt8](), length=0)
        result._data = data.copy()
        result._bits = bits.copy()
        result._offset = offset
        result._length = length
        return result^

    @staticmethod
    def _repeated(value: Bool, length: Int, valid: Bool) -> Self:
        """`length` rows that all hold `value` (or are all null), kept as
        one value: a constant column (see `Column._repeated`). Every bit of
        a repeated byte of all ones or all zeros is the same, so the bitmaps
        read correctly at any offset once written out."""
        var bytes = (length + 7) // 8
        var result = Self(values=List[UInt8](), bits=List[UInt8](), length=0)
        result._data = _Buffer[UInt8].repeating(
            UInt8(255) if value else UInt8(0), bytes
        )
        result._bits = _Buffer[UInt8].repeating(
            UInt8(255) if valid else UInt8(0), bytes
        )
        result._length = length
        return result^

    def is_constant(self) -> Bool:
        """Whether every row holds one value, or every row is null, kept as
        that value (`_repeated`)."""
        return self._data.repeats() and (
            len(self._bits[]) == 0 or self._bits.repeats()
        )

    def constant_valid(self) -> Bool:
        """Whether a constant column's rows are valid; only when
        `is_constant()`."""
        return len(self._bits[]) == 0 or self._bits.repeated() != 0

    def constant_value(self) -> Bool:
        """A constant column's value; only when `is_constant()`."""
        return self._data.repeated() != 0

    def _resized(self, length: Int) -> Self:
        """This constant column's value over `length` rows."""
        return Self._repeated(
            self.constant_value(), length, self.constant_valid()
        )

    def _same_constant(self, other: Self) -> Bool:
        """Whether two constant columns hold the same value."""
        var valid = self.constant_valid()
        if valid != other.constant_valid():
            return False
        return not valid or self.constant_value() == other.constant_value()

    def __len__(self) -> Int:
        return self._length

    def _get(self, i: Int) -> Bool:
        """Unchecked read of row i."""
        return _bit(self._data[], self._offset + i)

    def _valid(self, i: Int) -> Bool:
        return _validity_bit(self._bits[], self._offset + i)

    def to_list(self) -> List[Bool]:
        var values = List[Bool](capacity=self._length)
        for i in range(self._length):
            values.append(self._get(i))
        return values^

    def _shares_buffers_with(self, other: Self) -> Bool:
        return (
            self._data.ptr() == other._data.ptr()
            and self._bits.ptr() == other._bits.ptr()
        )

    def _check_index(self, index: Int) raises:
        if index < 0 or index >= self._length:
            raise Error("Column index out of bounds")

    def is_null(self, index: Int) raises -> Bool:
        self._check_index(index)
        return not self._valid(index)

    def unsafe_values(self) -> Pointer[UInt8, MutAnyOrigin]:
        """Arrow's values buffer: a bitmap, LSB-first, one bit per row.

        Bit `validity_offset() + i` is row i, the same indexing as
        `unsafe_validity`, because Boolean values are bit-packed too. Shared
        and read-only; valid only while this column is alive.
        """
        return self._data[].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def is_valid(self, index: Int) -> Bool:
        """Whether row index holds a value: one validity bit, no bounds
        check, for reading a window in bulk. Skip it when `null_count()` is
        0."""
        return self._valid(index)

    def unsafe_validity(self) -> Pointer[UInt8, MutAnyOrigin]:
        """Arrow's validity bitmap, LSB-first, 1 = present.

        Bit `validity_offset() + i` describes row i. Irrelevant when
        `null_count()` is 0. Shared with every other window onto the same
        column, so read-only, and valid only while this column is alive.
        """
        return self._bits[].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def validity_offset(self) -> Int:
        """Row 0's bit index within `unsafe_validity`."""
        return self._offset

    def value(self, index: Int) raises -> Bool:
        if self.is_null(index):
            raise Error("Cannot read a null value")
        return self._get(index)

    def null_count(self) -> Int:
        return self._length - _count_valid(
            self._bits[], self._offset, self._length
        )

    def true_count(self) -> Int:
        """Rows whose value bit is set (including null rows)."""
        return _count_set(self._data[], self._offset, self._length)

    def take(self, indices: List[Int]) raises -> Self:
        for i in indices:
            self._check_index(i)
        if self.is_constant():
            return self._resized(len(indices))
        ref data = self._data[]
        ref bits = self._bits[]
        var base = self._offset
        var values = List[UInt8](length=(len(indices) + 7) // 8, fill=0)
        var out_bits = List[UInt8](length=(len(indices) + 7) // 8, fill=0)
        for k in range(len(indices)):
            var row = base + indices[k]
            var mask = UInt8(1) << UInt8(k % 8)
            if _bit(data, row):
                values[k // 8] |= mask
            if _validity_bit(bits, row):
                out_bits[k // 8] |= mask
        return Self(values=values^, bits=out_bits^, length=len(indices))

    def take_or_null(self, indices: List[Int], fill: Bool) raises -> Self:
        """Gather rows, treating only -1 as a missing row (for outer joins)."""
        for i in indices:
            if i != -1:
                self._check_index(i)
        ref data = self._data[]
        ref bits = self._bits[]
        var base = self._offset
        var values = List[UInt8](length=(len(indices) + 7) // 8, fill=0)
        var out_bits = List[UInt8](length=(len(indices) + 7) // 8, fill=0)
        for k in range(len(indices)):
            var i = indices[k]
            var mask = UInt8(1) << UInt8(k % 8)
            if i == -1:
                if fill:
                    values[k // 8] |= mask
                continue
            var row = base + i
            if _bit(data, row):
                values[k // 8] |= mask
            if _validity_bit(bits, row):
                out_bits[k // 8] |= mask
        return Self(values=values^, bits=out_bits^, length=len(indices))

    def slice(self, offset: Int, length: Int) raises -> Self:
        """A zero-copy window sharing this column's buffers."""
        if (
            offset < 0
            or length < 0
            or offset > self._length
            or length > self._length - offset
        ):
            raise Error("Invalid column slice")
        if self.is_constant() and length != self._length:
            return self._resized(length)
        var result = self.copy()
        result._offset = self._offset + offset
        result._length = length
        return result^

    def _owned(self) -> Bool:
        return (
            self._data.unshared()
            and not self._data.is_borrowed()
            and self._bits.unshared()
            and not self._bits.is_borrowed()
            and self._offset == 0
            and len(self._data[]) == (self._length + 7) // 8
        )

    def _compact(self) -> Self:
        return Self(
            values=_copy_bits(self._data[], self._offset, self._length),
            bits=_copy_validity(self._bits[], self._offset, self._length),
            length=self._length,
        )

    def _reserve_rows(mut self, rows: Int, text_bytes: Int):
        """Size the bit-packed buffers for `rows` rows before appending."""
        if not self._owned():
            self = self._compact()
        self._data.writable().reserve((rows + 7) // 8)
        if len(self._bits[]) != 0:
            self._bits.writable().reserve((rows + 7) // 8)

    def _append_column(mut self, other: Self):
        """Append values and validity bitwise, copying first unless this
        column owns its buffers. Two constants with the same value stay one
        constant."""
        if other.is_constant():
            if self._length == 0:
                self = other.copy()
                return
            if self.is_constant() and self._same_constant(other):
                self = self._resized(self._length + other._length)
                return
        if not self._owned():
            self = self._compact()
        var count = other._length
        if count == 0:
            return
        _append_bits(
            self._data.writable(),
            self._length,
            other._data[],
            other._offset,
            count,
        )
        # Null-free on both sides keeps the shared empty bitmap.
        if len(self._bits[]) != 0 or len(other._bits[]) != 0:
            _append_validity(
                self._bits.writable(),
                self._length,
                other._bits[],
                other._offset,
                count,
            )
        self._length += count

    @staticmethod
    def _nulls(length: Int, fill: Bool = False) -> Self:
        return Self(
            values=List[UInt8](
                length=(length + 7) // 8, fill=UInt8(255) if fill else UInt8(0)
            ),
            bits=List[UInt8](length=(length + 7) // 8, fill=0),
            length=length,
        )

    def _broadcast(self, length: Int) raises -> Self:
        if self._length != 1 or length < 0:
            raise Error("Only a scalar result can broadcast")
        return Self._repeated(self._get(0), length, self._valid(0))


comptime _FULL = UInt64(0xFFFFFFFFFFFFFFFF)


@always_inline
def _bits64(bits: Span[UInt8, _], bit: Int, length: Int) -> UInt64:
    """64 bits of an LSB-first bitmap starting at bit `bit`; bits past
    `length` (the bitmap's last valid bit, exclusive) read as 0. An empty
    bitmap is all ones (Arrow's absent validity)."""
    return _bitmap_word[DType.uint64](
        bits, bit, min(64, max(0, length - bit)), _FULL
    )


def true_count(mask: BoolColumn) -> Int:
    """Valid true entries, 64 rows at a time."""
    if mask._offset % 8 == 0 and (
        len(mask._bits[]) == 0 or len(mask._bits[]) == len(mask._data[])
    ):
        # Byte-aligned: whole 64-bit words of values (ANDed with the validity
        # words when there are nulls), then the tail's bytes and bits. This
        # handles 64 values per step, where the bit-assembly path below handles
        # one.
        var data = mask._data[].unsafe_ptr().unsafe_offset(mask._offset // 8)
        var nulls = len(mask._bits[]) > 0
        var bits = mask._bits[].unsafe_ptr().unsafe_offset(mask._offset // 8)
        var full_bytes = mask._length // 8
        var words = full_bytes // 8
        var count = 0
        for w in range(words):
            var word = bitcast[DType.uint64, 1](
                data.unsafe_offset(8 * w).unsafe_load[width=8]()
            )
            if nulls:
                word &= bitcast[DType.uint64, 1](
                    bits.unsafe_offset(8 * w).unsafe_load[width=8]()
                )
            count += Int(pop_count(word))
        for i in range(8 * words, full_bytes):
            var byte = data[unsafe_offset=i]
            if nulls:
                byte &= bits[unsafe_offset=i]
            count += Int(pop_count(byte))
        var rest = mask._length - 8 * full_bytes
        if rest > 0:
            var last = data[unsafe_offset=full_bytes] & UInt8((1 << rest) - 1)
            if nulls:
                last &= bits[unsafe_offset=full_bytes]
            count += Int(pop_count(last))
        return count
    ref values = mask._data[]
    ref bits = mask._bits[]
    var end = mask._offset + mask._length
    var count = 0
    var bit = mask._offset
    while bit < end:
        count += Int(
            pop_count(_bits64(values, bit, end) & _bits64(bits, bit, end))
        )
        bit += 64
    return count


def both_true(a: BoolColumn, b: BoolColumn) -> BoolColumn:
    """Rows valid and true in both masks of one length, as a mask with no
    nulls."""
    var n = a._length
    var nbytes = (n + 7) // 8
    if a._offset % 8 == 0 and b._offset % 8 == 0:
        # Byte-aligned: AND whole bytes. Bits past n are ignored by readers.
        var out = List[UInt8](unsafe_uninit_length=nbytes)
        var o = out.unsafe_ptr()
        var av = a._data[].unsafe_ptr().unsafe_offset(a._offset // 8)
        var bv = b._data[].unsafe_ptr().unsafe_offset(b._offset // 8)
        for i in range(nbytes):
            o[unsafe_offset=i] = av[unsafe_offset=i] & bv[unsafe_offset=i]
        if len(a._bits[]) > 0:
            var ab = a._bits[].unsafe_ptr().unsafe_offset(a._offset // 8)
            for i in range(nbytes):
                o[unsafe_offset=i] &= ab[unsafe_offset=i]
        if len(b._bits[]) > 0:
            var bb = b._bits[].unsafe_ptr().unsafe_offset(b._offset // 8)
            for i in range(nbytes):
                o[unsafe_offset=i] &= bb[unsafe_offset=i]
        return BoolColumn(values=out^, bits=List[UInt8](), length=n)
    var values = List[UInt8](length=nbytes, fill=0)
    var a_end = a._offset + n
    var b_end = b._offset + n
    var row = 0
    while row < n:
        var word = (
            _bits64(a._data[], a._offset + row, a_end)
            & _bits64(a._bits[], a._offset + row, a_end)
            & _bits64(b._data[], b._offset + row, b_end)
            & _bits64(b._bits[], b._offset + row, b_end)
        )
        var byte = row >> 3
        for k in range(min(8, len(values) - byte)):
            values[byte + k] = UInt8((word >> UInt64(8 * k)) & 0xFF)
        row += 64
    return BoolColumn(values=values^, bits=List[UInt8](), length=n)


def _bits64(bits: _BufferData[UInt8], bit: Int, length: Int) -> UInt64:
    return _bits64(bits.span(), bit, length)
