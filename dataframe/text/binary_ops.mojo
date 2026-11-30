"""Binary column kernels behind `Expr.bin()`: byte predicates, sizes,
slices, single bytes and hex/base64 text. A binary column shares the string
layout (offsets into one byte buffer), so each kernel reads rows as byte
spans and never checks UTF-8."""
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.storage.string import StringColumn, StringBuilder
from dataframe.text.bytes import _Bytes
from dataframe.text.byte_encoding import encode_bytes, decode_bytes, digit
from dataframe.dtype import DataType
from dataframe.series import Series


def _pattern(text: String) -> List[UInt8]:
    """The bytes `pattern_text` wrote."""
    var bytes = text.as_bytes()
    var out = List[UInt8](capacity=len(bytes) // 2)
    for i in range(0, len(bytes) - 1, 2):
        out.append(UInt8(digit(bytes[i]) << 4 | digit(bytes[i + 1])))
    return out^


def _flat(input: Series) raises -> Series:
    return input.rechunk() if input.is_chunked() else input.copy()


def _end_row(mut out: StringBuilder):
    """Close the row whose bytes were appended to `out._bytes`."""
    out._offsets.append(Int64(len(out._bytes)))
    out._push_bit(True)


@always_inline
def _matches_at(row: Span[UInt8, _], at: Int, pattern: Span[UInt8, _]) -> Bool:
    for k in range(len(pattern)):
        if row[at + k] != pattern[k]:
            return False
    return True


def binary_predicate(input: Series, which: Int, text: String) raises -> Series:
    """Whether each row contains (0), starts with (1) or ends with (2) the
    pattern `text` holds (`pattern_text`); null rows stay null."""
    var pattern = _pattern(text)
    var flat = _flat(input)
    ref column = flat._data[StringColumn]
    var rows = _Bytes(column)
    var n = len(column)
    var m = len(pattern)
    var bytes = Span(pattern)
    var values = List[Bool](length=n, fill=False)
    var valid = List[Bool](length=n, fill=True)
    var nulls = column.null_count() > 0
    for i in range(n):
        if nulls and not column._valid(i):
            valid[i] = False
            continue
        var row = rows.get(i)
        var size = len(row)
        if m > size:
            continue
        if which == 1:
            values[i] = _matches_at(row, 0, bytes)
        elif which == 2:
            values[i] = _matches_at(row, size - m, bytes)
        elif m == 0:
            values[i] = True
        else:
            var first = pattern[0]
            for start in range(size - m + 1):
                if row[start] == first and _matches_at(row, start, bytes):
                    values[i] = True
                    break
    return Series("", BoolColumn(values, valid))


def binary_size(input: Series, unit: String) raises -> Series:
    """Bytes per row as UInt32, or in `unit` ("kb", "mb", "gb" or "tb",
    each 1024 of the one before) as Float64."""
    var divisor = Float64(1)
    if unit != "b":
        var found = False
        for name in ["kb", "mb", "gb", "tb"]:
            divisor *= 1024
            if name == unit:
                found = True
                break
        if not found:
            raise Error(
                "bin.size unit must be 'b', 'kb', 'mb', 'gb' or 'tb', found '"
                + unit
                + "'"
            )
    var flat = _flat(input)
    ref column = flat._data[StringColumn]
    var rows = _Bytes(column)
    var n = len(column)
    var valid = List[Bool](length=n, fill=True)
    var nulls = column.null_count() > 0
    if unit == "b":
        var sizes = List[UInt32](length=n, fill=0)
        for i in range(n):
            if nulls and not column._valid(i):
                valid[i] = False
                continue
            sizes[i] = UInt32(len(rows.get(i)))
        return Series("", Column[UInt32](sizes^, valid))
    var scaled = List[Float64](length=n, fill=0)
    for i in range(n):
        if nulls and not column._valid(i):
            valid[i] = False
            continue
        scaled[i] = Float64(len(rows.get(i))) / divisor
    return Series("", Column[Float64](scaled^, valid))


def binary_slice(input: Series, offset: Int, length: Int) raises -> Series:
    """Bytes [offset, offset + length) of each row; a negative offset counts
    from the end, length -1 takes the rest, and parts out of range clip."""
    var flat = _flat(input)
    ref column = flat._data[StringColumn]
    var rows = _Bytes(column)
    var n = len(column)
    var nulls = column.null_count() > 0
    var out = StringBuilder(n, column._value_bytes())
    for i in range(n):
        if nulls and not column._valid(i):
            out.append_null()
            continue
        var row = rows.get(i)
        var size = len(row)
        # The window [first, first + length) is clipped to the row; a start
        # before the row is not moved forward, so its end stays put.
        var first = offset if offset >= 0 else size + offset
        var start = min(max(0, first), size)
        var end = size if length < 0 else max(start, min(size, first + length))
        out._bytes.extend(row[start:end])
        _end_row(out)
    return Series("", out^.finish()).with_dtype(DataType.BINARY)


def binary_get(input: Series, index: Int, null_on_oob: Bool) raises -> Series:
    """Byte `index` of each row as UInt8 (negative counts from the end). An
    index outside a row raises, or gives null with `null_on_oob`."""
    var flat = _flat(input)
    ref column = flat._data[StringColumn]
    var rows = _Bytes(column)
    var n = len(column)
    var values = List[UInt8](length=n, fill=0)
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        if not column._valid(i):
            continue
        var row = rows.get(i)
        var at = index if index >= 0 else len(row) + index
        if at < 0 or at >= len(row):
            if null_on_oob:
                continue
            raise Error(
                "bin.get index is out of bounds; use null_on_oob=True to get"
                " null instead"
            )
        values[i] = row[at]
        valid[i] = True
    return Series("", Column[UInt8](values^, valid))


def binary_encode(input: Series, hex: Bool) raises -> Series:
    """Each row as lowercase hex or standard padded base64 text."""
    var flat = _flat(input)
    ref column = flat._data[StringColumn]
    var rows = _Bytes(column)
    var n = len(column)
    var size = column._value_bytes()
    var nulls = column.null_count() > 0
    var out = StringBuilder(n, 2 * size if hex else (size + 2) // 3 * 4)
    for i in range(n):
        if nulls and not column._valid(i):
            out.append_null()
            continue
        encode_bytes(rows.get(i), hex, out._bytes)
        _end_row(out)
    return Series("", out^.finish())


def binary_decode(input: Series, hex: Bool, strict: Bool) raises -> Series:
    """Each row's bytes read as hex or base64 text and decoded. Text that is
    not valid in the encoding raises, or is null when not `strict`."""
    var flat = _flat(input)
    ref column = flat._data[StringColumn]
    var rows = _Bytes(column)
    var n = len(column)
    var nulls = column.null_count() > 0
    var out = StringBuilder(n, column._value_bytes())
    for i in range(n):
        if nulls and not column._valid(i):
            out.append_null()
            continue
        var start = len(out._bytes)
        if decode_bytes(rows.get(i), hex, out._bytes):
            _end_row(out)
            continue
        if strict:
            raise Error(
                "invalid `"
                + ("hex" if hex else "base64")
                + "` encoding found; try setting `strict=False` to ignore"
            )
        out._bytes.resize(start, 0)
        out.append_null()
    return Series("", out^.finish()).with_dtype(DataType.BINARY)
