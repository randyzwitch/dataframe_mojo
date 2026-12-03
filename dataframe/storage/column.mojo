"""Typed columns over shared, immutable, Arrow-compatible buffers.

A column is a window (offset, length) onto a reference-counted value buffer
and an LSB-first validity bitmap, as in an Arrow array. Copying a column,
slicing it, and every operation that only selects columns (select, rename,
drop, head, GroupBy snapshots) share buffers in O(1) instead of copying
values. Buffers are never mutated while shared: the only mutating operation,
batch reassembly in `_append_column`, first takes a private copy unless the
column already owns its buffers outright.
"""
from dataframe.storage.buffer import _Buffer, _BufferData, _ForeignOwner
from std.bit import pop_count
from std.memory import ArcPointer, Pointer, pack_bits, unsafe_memcpy
from std.sys import Endian, size_of


struct Column[T: Copyable & Deinitable](Copyable, Sized):
    """A window onto a shared payload buffer and validity bitmap.

    Underscored storage is internal. Public operations return new columns;
    no mutable buffers or implicit negative indexing are exposed.
    """

    var _data: _Buffer[Self.T]
    var _bits: _Buffer[UInt8]
    var _offset: Int
    var _length: Int
    # The rows of the value buffer whose values are defined, [first, end)
    # with end -1 for the buffer's length: a borrowed foreign array's
    # buffer may hold undefined values before and after its own rows.
    # Statistics published on the buffer cover these rows, so every window
    # onto it reads one set. Fixed when the column is made and copied with
    # it, so they cost no allocation; facts about the values themselves
    # live in the buffer (`_BufferData.facts`).
    var _defined_first: Int
    var _defined_end: Int

    def __init__(out self, var values: List[Self.T]):
        # Bitmaps are shared as little-endian bytes (Arrow layout).
        comptime assert (
            Endian.native() == Endian.little
        ), "dataframe requires little-endian"
        self._length = len(values)
        self._offset = 0
        self._bits = _Buffer(List[UInt8]())
        self._data = _Buffer(values^)
        self._defined_first = 0
        self._defined_end = -1

    def __init__(out self, var values: List[Self.T], valid: List[Bool]) raises:
        if len(values) != len(valid):
            raise Error("Column values and validity must have equal lengths")
        var bits = _pack_bits(valid)
        self._length = len(values)
        self._offset = 0
        self._bits = _Buffer(bits^)
        self._data = _Buffer(values^)
        self._defined_first = 0
        self._defined_end = -1

    def __init__(out self, *, var values: List[Self.T], var bits: List[UInt8]):
        """Adopt typed values and a prepacked validity bitmap without copying."""
        self._length = len(values)
        self._offset = 0
        self._data = _Buffer(values^)
        self._bits = _Buffer(bits^)
        self._defined_first = 0
        self._defined_end = -1

    @staticmethod
    def _borrowed(
        address: Int,
        length: Int,
        var bits: List[UInt8],
        owner: ArcPointer[_ForeignOwner],
    ) -> Self:
        var result = Self(values=List[Self.T](), bits=bits^)
        result._data = _Buffer[Self.T].borrowed(address, length, owner)
        result._length = length
        return result^

    @staticmethod
    def _from_buffers(
        data: _Buffer[Self.T], bits: _Buffer[UInt8], offset: Int, length: Int
    ) -> Self:
        var result = Self(List[Self.T]())
        result._data = data.copy()
        result._bits = bits.copy()
        result._offset = offset
        result._length = length
        result._defined_first = offset
        result._defined_end = offset + length
        return result^

    def _defined_rows_end(self) -> Int:
        """The end of the value buffer's defined rows (`_defined_end`)."""
        return len(self._data[]) if self._defined_end < 0 else self._defined_end

    @staticmethod
    def _repeated(value: Self.T, length: Int, valid: Bool) -> Self:
        """`length` rows that all hold `value` (or are all null), kept as
        the one value: a constant column. Reading its values through a
        pointer writes them out once (`_Buffer.repeating`); `is_constant`
        lets a reader that only needs the value skip that."""
        var result = Self(List[Self.T]())
        result._data = _Buffer[Self.T].repeating(value.copy(), length)
        if not valid:
            result._bits = _Buffer[UInt8].repeating(UInt8(0), (length + 7) // 8)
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

    def constant_value(self) -> ref[ImmutAnyOrigin] Self.T:
        """A constant column's value (undefined when its rows are null);
        only when `is_constant()`."""
        return self._data.repeated()

    def _resized(self, length: Int) -> Self:
        """This constant column's value over `length` rows."""
        return Self._repeated(
            self.constant_value(), length, self.constant_valid()
        )

    def _same_constant(self, other: Self) -> Bool:
        """Whether two constant columns hold the same value: both null, or
        both valid with the same bits."""
        var valid = self.constant_valid()
        if valid != other.constant_valid():
            return False
        return not valid or _same_bits(
            self.constant_value(), other.constant_value()
        )

    def __len__(self) -> Int:
        return self._length

    def _get(self, i: Int) -> ref[ImmutAnyOrigin] Self.T:
        """Unchecked read of row i; valid while this column is alive."""
        return self._data[][self._offset + i]

    def _ptr(self) -> Pointer[Self.T, MutAnyOrigin]:
        """Pointer to row 0 of this window, for SIMD loads (read-only use)."""
        return (
            self._data[]
            .unsafe_ptr()
            .unsafe_offset(self._offset)
            .unsafe_origin_cast[MutAnyOrigin]()
        )

    def to_list(self) -> List[Self.T]:
        """An owned copy of this window's payloads, null slots included.

        Null slots hold whatever the buffer holds, as in Arrow, where they
        are undefined; pair this with `is_valid` or `null_count`.
        """
        var values = List[Self.T](capacity=self._length)
        # One bulk copy: every rechunk and unowned append compacts through
        # here, and an element-wise copy of a million-row window showed in
        # group-by profiles.
        values.extend(
            self._data[].span()[self._offset : self._offset + self._length]
        )
        return values^

    def unsafe_values(self) -> Pointer[Self.T, MutAnyOrigin]:
        """Row 0 of this window, for reading the payload in bulk.

        This is Arrow's values buffer. It is shared with every other window
        onto the same column, so treat it as read-only, and keep this column
        alive for as long as the pointer is used. Null slots are undefined,
        exactly as in Arrow.
        """
        return (
            self._data[]
            .unsafe_ptr()
            .unsafe_offset(self._offset)
            .unsafe_origin_cast[MutAnyOrigin]()
        )

    def unsafe_validity(self) -> Pointer[UInt8, MutAnyOrigin]:
        """Arrow's validity bitmap, LSB-first, 1 = present.

        Bit `validity_offset() + i` describes row i, so the bitmap is not
        shifted to row 0 the way `unsafe_values` is. Irrelevant when
        `null_count()` is 0. Same lifetime and read-only rules as
        `unsafe_values`.
        """
        return self._bits[].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def validity_offset(self) -> Int:
        """Row 0's bit index within `unsafe_validity`."""
        return self._offset

    def _shares_buffers_with(self, other: Self) -> Bool:
        return (
            self._data.ptr() == other._data.ptr()
            and self._bits.ptr() == other._bits.ptr()
        )

    def _check_index(self, index: Int) raises:
        if index < 0 or index >= self._length:
            raise Error("Column index out of bounds")

    def _valid(self, i: Int) -> Bool:
        """Internal unchecked validity read after bounds validation."""
        return _validity_bit(self._bits[], self._offset + i)

    def is_null(self, index: Int) raises -> Bool:
        self._check_index(index)
        return not self._valid(index)

    def is_valid(self, index: Int) -> Bool:
        """Whether row index holds a value: one validity bit, no bounds
        check, for reading a window in bulk. Skip it when `null_count()` is
        0."""
        return self._valid(index)

    def value(self, index: Int) raises -> Self.T:
        if self.is_null(index):
            raise Error("Cannot read a null value")
        return self._get(index).copy()

    def null_count(self) -> Int:
        return self._length - _count_valid(
            self._bits[], self._offset, self._length
        )

    def take(self, indices: List[Int]) raises -> Self:
        for i in indices:
            self._check_index(i)
        if self.is_constant():
            return self._resized(len(indices))
        ref data = self._data[]
        ref bits = self._bits[]
        var base = self._offset
        var values = List[Self.T](capacity=len(indices))
        if len(bits) == 0:
            for k in range(len(indices)):
                values.append(data[base + indices[k]].copy())
            return Self(values=values^, bits=List[UInt8]())
        var out_bits = List[UInt8](length=(len(indices) + 7) // 8, fill=0)
        for k in range(len(indices)):
            var row = base + indices[k]
            values.append(data[row].copy())
            if _validity_bit(bits, row):
                out_bits[k // 8] |= UInt8(1) << UInt8(k % 8)
        return Self(values=values^, bits=out_bits^)

    def take_or_null(self, indices: List[Int], fill: Self.T) raises -> Self:
        """Gather rows, treating only -1 as a missing row (for outer joins)."""
        for i in indices:
            if i != -1:
                self._check_index(i)
        ref data = self._data[]
        ref bits = self._bits[]
        var base = self._offset
        var values = List[Self.T](capacity=len(indices))
        var out_bits = List[UInt8](length=(len(indices) + 7) // 8, fill=0)
        for k in range(len(indices)):
            var i = indices[k]
            if i == -1:
                values.append(fill.copy())
                continue
            var row = base + i
            values.append(data[row].copy())
            if _validity_bit(bits, row):
                out_bits[k // 8] |= UInt8(1) << UInt8(k % 8)
        var result = Self(values^)
        result._bits = _Buffer(out_bits^)
        return result^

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
            # A window onto a constant is the value over fewer rows, so a
            # reader of the window writes out only its own rows.
            return self._resized(length)
        var result = self.copy()
        result._offset = self._offset + offset
        result._length = length
        return result^

    def _owned(self) -> Bool:
        """Whether the buffers are unshared and exactly this window."""
        return (
            self._data.unshared()
            and not self._data.is_borrowed()
            and self._bits.unshared()
            and not self._bits.is_borrowed()
            and self._offset == 0
            and len(self._data[]) == self._length
        )

    def _compact(self) -> Self:
        """A private copy of this window with offset 0."""
        return Self(
            values=self.to_list(),
            bits=_copy_validity(self._bits[], self._offset, self._length),
        )

    def _reserve_rows(mut self, rows: Int, text_bytes: Int):
        """Size the buffers for `rows` rows before appending any.

        Growing geometrically copies the column again every time it
        doubles, so a caller that knows the final height says so once.
        `text_bytes` is for the string layout and means nothing here.
        """
        if not self._owned():
            self = self._compact()
        self._defined_first = 0
        self._defined_end = -1
        self._data.writable().reserve(rows)
        if len(self._bits[]) != 0:
            self._bits.writable().reserve((rows + 7) // 8)

    def _append_column(mut self, other: Self):
        """Append payloads and validity bytewise, shifting when unaligned.

        Copies first unless this column owns its buffers, so values shared
        with other columns are never modified. Two constants with the same
        value stay one constant.
        """
        if other.is_constant():
            if self._length == 0:
                self = other.copy()
                return
            if self.is_constant() and self._same_constant(other):
                self = self._resized(self._length + other._length)
                return
        if not self._owned():
            self = self._compact()
        var start = self._length
        var count = other._length
        # Null-free on both sides keeps the shared empty bitmap.
        if len(self._bits[]) != 0 or len(other._bits[]) != 0:
            _append_validity(
                self._bits.writable(),
                start,
                other._bits[],
                other._offset,
                count,
            )
        ref values = self._data.writable()
        # Grow geometrically: batch reassembly appends many small chunks, and
        # an exact reservation would copy the whole column on every append.
        if values.capacity() < start + count:
            values.reserve(max(start + count, 2 * values.capacity()))
        # One bulk copy of the window, rather than a bounds-checked append per
        # element: concatenation is how every parallel stage reassembles its
        # output, so this is on the path of concat, vstack, batch reassembly
        # and the parallel CSV reader.
        values.extend(
            other._data[].span()[other._offset : other._offset + count]
        )
        self._length = start + count
        self._defined_first = 0
        self._defined_end = -1

    @staticmethod
    def _nulls(length: Int, fill: Self.T) -> Self:
        var result = Self(List[Self.T](length=length, fill=fill.copy()))
        result._bits = _Buffer(List[UInt8](length=(length + 7) // 8, fill=0))
        return result^

    def _broadcast(self, length: Int) raises -> Self:
        if self._length != 1 or length < 0:
            raise Error("Only a scalar result can broadcast")
        # The value is kept once, not written to every row: a reader that
        # needs the rows in memory writes them out then.
        return Self._repeated(self._get(0), length, self._valid(0))


# Validity bitmaps: LSB-first bytes, 1 = valid, as in Arrow. Bits past a
# column's length are unspecified; readers never look at them.


def _bit(bits: Span[UInt8, _], i: Int) -> Bool:
    return (bits[i // 8] >> UInt8(i % 8)) & 1 == 1


def _count_set(bits: Span[UInt8, _], offset: Int, length: Int) -> Int:
    """Set bits in [offset, offset + length): popcount over whole bytes."""
    var count = 0
    var i = 0
    while i < length and (offset + i) % 8 != 0:
        count += Int(_bit(bits, offset + i))
        i += 1
    var byte = (offset + i) // 8
    # Whole 64-bit words first: a byte at a time through the list's checked
    # indexing cost about 3 ns per byte, 3.7 ms to count 10M rows (#333).
    var ptr = bits.unsafe_ptr()
    while length - i >= 64:
        count += Int(
            pop_count(
                ptr.unsafe_offset(byte).unsafe_bitcast[UInt64]().unsafe_load()
            )
        )
        byte += 8
        i += 64
    while length - i >= 8:
        count += Int(pop_count(ptr.unsafe_offset(byte)[]))
        byte += 1
        i += 8
    while i < length:
        count += Int(_bit(bits, offset + i))
        i += 1
    return count


def _pack_bits(valid: List[Bool]) -> List[UInt8]:
    """Pack each group of eight Boolean values into one LSB-first byte,
    eight lanes through one move-mask, where reading each value and
    shifting it in took most of a result column's build (every operator's
    output validity passes through here)."""
    var n = len(valid)
    var bits = List[UInt8](length=(n + 7) // 8, fill=0)
    var source = valid.unsafe_ptr().unsafe_bitcast[UInt8]()
    var target = bits.unsafe_ptr()
    var zero = SIMD[DType.uint8, 8](0)
    var full = n // 8
    for k in range(full):
        var lanes = source.unsafe_offset(8 * k).unsafe_load[width=8]()
        target.unsafe_offset(k).unsafe_store(
            pack_bits[DType.uint8](lanes.ne(zero))
        )
    var i = 8 * full
    if i < n:
        var byte = UInt8(0)
        var shift = UInt8(0)
        while i < n:
            byte |= UInt8(valid[i]) << shift
            i += 1
            shift += 1
        target.unsafe_offset(full).unsafe_store(byte)
    return bits^


def _copy_bits(bits: Span[UInt8, _], offset: Int, length: Int) -> List[UInt8]:
    """Bits [offset, offset + length) rebased to bit 0."""
    var out = List[UInt8](capacity=(length + 7) // 8)
    _append_bits(out, 0, bits, offset, length)
    return out^


def _append_bits(
    mut bits: List[UInt8],
    length: Int,
    incoming: Span[UInt8, _],
    offset: Int,
    count: Int,
):
    """Append bits [offset, offset + count) of incoming after bit `length`.

    Byte-aligned sources merge bytewise (shifted when the destination is not
    byte-aligned); unaligned sources fall back to per-bit copies.
    """
    if count == 0:
        return
    var needed = (length + count + 7) // 8
    if offset % 8 != 0:
        # Clear stale bits above the current length, then set bit by bit.
        if length % 8 != 0:
            bits[len(bits) - 1] &= (UInt8(1) << UInt8(length % 8)) - 1
        while len(bits) < needed:
            bits.append(0)
        for i in range(count):
            if _bit(incoming, offset + i):
                var bit = length + i
                bits[bit // 8] |= UInt8(1) << UInt8(bit % 8)
        return
    var first_byte = offset // 8
    var shift = length % 8
    var full_bytes = count // 8
    var tail_bits = count % 8
    if shift == 0:
        if full_bytes > 0:
            bits.extend(incoming[first_byte : first_byte + full_bytes])
        if tail_bits > 0:
            var mask = (UInt8(1) << UInt8(tail_bits)) - 1
            bits.append(incoming[first_byte + full_bytes] & mask)
        return
    var last = len(bits) - 1
    bits[last] &= (UInt8(1) << UInt8(shift)) - 1
    var source_bytes = (count + 7) // 8
    # Size once, then write every output byte in place. The previous append
    # loop paid a capacity/length update per source byte, which dominates
    # concatenating many record-aligned chunks whose row counts are rarely
    # multiples of eight.
    bits.resize(needed, 0)
    var first = incoming[first_byte]
    bits[last] |= first << UInt8(shift)
    if last + 1 < needed:
        bits[last + 1] = first >> UInt8(8 - shift)

    # For every byte after the first, the destination is the current source
    # shifted left plus its predecessor shifted right. Adjacent SIMD loads
    # provide those pairs without a cross-lane shuffle.
    var full_sources = source_bytes - (1 if tail_bits > 0 else 0)
    var b = 1
    var left_shift = UInt8(shift)
    var right_shift = UInt8(8 - shift)
    while b + 16 <= full_sources:
        var current = incoming.unsafe_ptr().unsafe_offset(first_byte + b)
        var previous = incoming.unsafe_ptr().unsafe_offset(first_byte + b - 1)
        bits.unsafe_ptr().unsafe_offset(last + b).unsafe_store[width=16](
            (current.unsafe_load[width=16]() << left_shift)
            | (previous.unsafe_load[width=16]() >> right_shift)
        )
        b += 16
    while b < source_bytes:
        var byte = incoming[first_byte + b]
        if b == source_bytes - 1 and tail_bits > 0:
            byte &= (UInt8(1) << UInt8(tail_bits)) - 1
        bits[last + b] = (byte << left_shift) | (
            incoming[first_byte + b - 1] >> right_shift
        )
        b += 1
    if last + source_bytes < needed:
        var tail = incoming[first_byte + source_bytes - 1]
        if tail_bits > 0:
            tail &= (UInt8(1) << UInt8(tail_bits)) - 1
        bits[last + source_bytes] = tail >> right_shift


@always_inline
def _validity_at(bits: Pointer[UInt8, _], index: Int) -> Bool:
    """Read a known in-bounds bit from a cached nonempty bitmap."""
    return (bits.unsafe_offset(index // 8)[] >> UInt8(index % 8)) & 1 == 1


# Omit the validity bitmap until the first null needs a cleared bit. An empty validity
# list represents that absence; payload bitmaps always use the raw helpers.
def _validity_bit(bits: Span[UInt8, _], index: Int) -> Bool:
    return len(bits) == 0 or _bit(bits, index)


def _count_valid(bits: Span[UInt8, _], offset: Int, length: Int) -> Int:
    return length if len(bits) == 0 else _count_set(bits, offset, length)


def _copy_validity(
    bits: Span[UInt8, _], offset: Int, length: Int
) -> List[UInt8]:
    if len(bits) == 0:
        return List[UInt8]()
    return _copy_bits(bits, offset, length)


def _append_validity_bit(
    mut bits: List[UInt8], index: Int, valid: Bool, capacity: Int
):
    if len(bits) == 0:
        if valid:
            return
        bits.reserve((capacity + 7) // 8)
        bits.resize((index + 8) // 8, 255)
        # Existing rows are valid; the current null and unused tail are zero.
        bits[len(bits) - 1] &= (UInt8(1) << UInt8(index % 8)) - 1
        return
    if index % 8 == 0:
        bits.append(0)
    var mask = UInt8(1) << UInt8(index % 8)
    if valid:
        bits[len(bits) - 1] |= mask
    else:
        bits[len(bits) - 1] &= ~mask


def _append_validity(
    mut bits: List[UInt8],
    length: Int,
    incoming: Span[UInt8, _],
    offset: Int,
    count: Int,
):
    if count == 0 or (len(bits) == 0 and len(incoming) == 0):
        return
    if len(bits) == 0:
        bits.resize((length + 7) // 8, 255)
    if len(incoming) == 0:
        if length % 8 != 0:
            bits[length // 8] |= UInt8(255) << UInt8(length % 8)
        bits.resize((length + count + 7) // 8, 255)
    else:
        _append_bits(bits, length, incoming, offset, count)


# The fixed-width payload types a gather copies: every numeric storage type
# plus Int128 (decimal).
comptime SCALAR_DTYPES: Array[DType, 13] = [
    DType.int64,
    DType.float64,
    DType.int8,
    DType.int16,
    DType.int32,
    DType.uint8,
    DType.uint16,
    DType.uint32,
    DType.uint64,
    DType.float32,
    DType.int128,
    DType.float16,
    DType.uint128,
]


# Borrowed and owned bitmap buffers share the same span-based kernels.
def _bit(bits: _BufferData[UInt8], i: Int) -> Bool:
    return _bit(bits.span(), i)


def _count_set(bits: _BufferData[UInt8], offset: Int, length: Int) -> Int:
    return _count_set(bits.span(), offset, length)


def _copy_bits(
    bits: _BufferData[UInt8], offset: Int, length: Int
) -> List[UInt8]:
    return _copy_bits(bits.span(), offset, length)


def _validity_bit(bits: _BufferData[UInt8], index: Int) -> Bool:
    return _validity_bit(bits.span(), index)


def _count_valid(bits: _BufferData[UInt8], offset: Int, length: Int) -> Int:
    if bits.repeat:
        # A constant's bitmap: every bit is the repeated byte's.
        return length if bits.repeat.value()[].value != 0 else 0
    return _count_valid(bits.span(), offset, length)


def _same_bits[T: Copyable & Deinitable](a: T, b: T) -> Bool:
    """Whether two values have the same bytes."""
    var x = Pointer(to=a).unsafe_bitcast[UInt8]()
    var y = Pointer(to=b).unsafe_bitcast[UInt8]()
    for i in range(size_of[T]()):
        if x[unsafe_offset=i] != y[unsafe_offset=i]:
            return False
    return True


def _copy_validity(
    bits: _BufferData[UInt8], offset: Int, length: Int
) -> List[UInt8]:
    return _copy_validity(bits.span(), offset, length)


def _append_bits(
    mut bits: List[UInt8],
    length: Int,
    incoming: _BufferData[UInt8],
    offset: Int,
    count: Int,
):
    _append_bits(bits, length, incoming.span(), offset, count)


def _append_validity(
    mut bits: List[UInt8],
    length: Int,
    incoming: _BufferData[UInt8],
    offset: Int,
    count: Int,
):
    _append_validity(bits, length, incoming.span(), offset, count)
