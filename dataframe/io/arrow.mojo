"""Arrow C Data Interface export and import.

https://arrow.apache.org/docs/format/CDataInterface.html

The interface is two C structs, `ArrowSchema` and `ArrowArray`, allocated by
the consumer and filled by the producer. No Arrow library is involved:
Polars, DuckDB, pyarrow, nanoarrow, or marrow exchange data with us through
these structs directly.

Export shares buffers wherever the layouts already agree, and the exported
array keeps them alive (via reference counts) until the consumer calls
`release`:

| dtype        | format   | export          |
|--------------|----------|-----------------|
| Int64        | `l`      | zero-copy       |
| Float64      | `g`      | zero-copy       |
| String       | `U`      | zero-copy       |
| Datetime     | `ts?:`   | zero-copy       |
| Duration     | `tD?`    | zero-copy       |
| Time         | `ttn`    | zero-copy       |
| Bool         | `b`      | packs values to bits (n / 8 bytes) |
| Date         | `tdD`    | narrows days to Int32 |

Compatible value/offset buffers and validity can be shared. Import copies
by default; copy=False retains read-only foreign buffers and releases their
producer after the last dependent view. Layout conversions still allocate.

Pointers in the C structs are held as `Int` addresses: C pointer fields are
nullable and Mojo `Pointer`s are not.
"""
from std.collections import Dict
from std.memory import (
    Allocation,
    ArcPointer,
    Layout,
    Pointer,
    alloc,
    dealloc,
    unsafe_memcpy,
)
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.buffer import _Buffer, _ForeignOwner, _ReleaseForeign
from dataframe.storage.column import (
    Column,
    _copy_bits,
    _copy_validity,
    _validity_bit,
)
from ..categorical import encode
from dataframe.geo.geometry import from_wkb
from dataframe.storage.field_metadata import (
    _append_metadata,
    _has_extension_name,
    _has_key,
)
from dataframe.geo.metadata import apply_geoparquet_metadata
from ..dtype import CategoricalDictionary, DataType, NUMERIC_DTYPES, is_wide
from ..decimal import pow10
from ..schema import Schema
from dataframe.kernels.hashing import encode_string_rows_parallel
from ..frame import DataFrame
from ..parallel import Job, Pool, worker_count
from std.sys import CompilationTarget
from dataframe.storage.nested import ListColumn, StructColumn
from ..series import Series
from dataframe.storage.string import StringBuilder, StringColumn
from dataframe.storage.string_view import StringView, StringViewStorage


struct ArrowSchema(Movable):
    """`struct ArrowSchema` from the C Data Interface (72 bytes)."""

    var format: Int
    var name: Int
    var metadata: Int
    var flags: Int64
    var n_children: Int64
    var children: Int
    var dictionary: Int
    var release: Int
    var private_data: Int

    def __init__(out self):
        """A released (empty) struct, ready to be filled by a producer."""
        self.format = 0
        self.name = 0
        self.metadata = 0
        self.flags = 0
        self.n_children = 0
        self.children = 0
        self.dictionary = 0
        self.release = 0
        self.private_data = 0


struct ArrowArray(Movable):
    """`struct ArrowArray` from the C Data Interface (80 bytes)."""

    var length: Int64
    var null_count: Int64
    var offset: Int64
    var n_buffers: Int64
    var n_children: Int64
    var buffers: Int
    var children: Int
    var dictionary: Int
    var release: Int
    var private_data: Int

    def __init__(out self):
        """A released (empty) struct, ready to be filled by a producer."""
        self.length = 0
        self.null_count = 0
        self.offset = 0
        self.n_buffers = 0
        self.n_children = 0
        self.buffers = 0
        self.children = 0
        self.dictionary = 0
        self.release = 0
        self.private_data = 0


comptime _SchemaRelease = def(Pointer[ArrowSchema, MutAnyOrigin]) thin abi(
    "C"
) -> None
comptime _ArrayRelease = def(Pointer[ArrowArray, MutAnyOrigin]) thin abi(
    "C"
) -> None

# Field metadata listing an enum's categories, so a schema without data
# still names them. Each category is written as its byte length, ";" and
# its text, the encoding Polars uses under the same key.
comptime ENUM_VALUES_KEY = "_PL_ENUM_VALUES2"

# ArrowSchema.flags
comptime ARROW_FLAG_DICTIONARY_ORDERED: Int64 = 1
comptime ARROW_FLAG_NULLABLE: Int64 = 2


# ---------------------------------------------------------------------------
# Raw memory helpers


def _at[T: AnyType](address: Int) -> Pointer[T, MutAnyOrigin]:
    return Pointer[T, MutAnyOrigin](unsafe_from_address=address)


def _leak[T: Movable](var value: T) -> Int:
    """Move value to the heap and return its address (see _reclaim)."""
    var pointer = alloc(Layout[T](length=1)).unsafe_leak()
    pointer.unsafe_write(value^)
    return Int(pointer)


def _reclaim[T: Movable](address: Int) -> T:
    """Take back a value leaked with _leak and free its memory."""
    var pointer = Pointer[T, MutUntrackedOrigin](unsafe_from_address=address)
    var value = pointer.unsafe_take_pointee()
    dealloc(Allocation[T](unsafe_owned_ptr=pointer, layout=Layout[T](length=1)))
    return value^


def _c_string(var text: String) -> List[UInt8]:
    # Own the terminator with the bytes for callbacks and writable C APIs.
    var bytes = List[UInt8]()
    bytes.extend(text.as_c_string_span().as_bytes_with_nul())
    return bytes^


def _read_c_string(address: Int) -> String:
    if address == 0:
        return ""
    return String(
        unsafe_from_utf8_ptr=Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=address
        )
    )


# ---------------------------------------------------------------------------
# Export


struct _SchemaState(Movable):
    """Private data of an exported ArrowSchema: its strings and children."""

    var format: List[UInt8]
    var metadata: List[UInt8]
    var name: List[UInt8]
    var children: List[Int]  # ArrowSchema* (heap), owned
    var dictionary: Int  # ArrowSchema* (heap), owned; 0 if none

    def __init__(out self, format: String, name: String):
        self.format = _c_string(format)
        self.metadata = List[UInt8]()
        self.name = _c_string(name)
        self.children = List[Int]()
        self.dictionary = 0


def _metadata_pack(keys: List[String], values: List[String]) -> List[UInt8]:
    var result = List[UInt8]()
    var count = len(keys)
    for i in range(4):
        result.append(UInt8((count >> (8 * i)) & 255))
    for k in range(count):
        for text in [keys[k], values[k]]:
            for i in range(4):
                result.append(UInt8((text.byte_length() >> (8 * i)) & 255))
            result.extend(text.as_bytes())
    return result^


def _metadata_length(mut address: Int) raises -> Int:
    # The C interface uses signed Int32 lengths, without alignment promises.
    var length = 0
    for i in range(4):
        length |= Int(_read[UInt8](address, i)) << (8 * i)
    address += 4
    if length > Int(Int32.max):
        raise Error("Negative Arrow metadata length")
    return length


def _copy_metadata(
    schema: ArrowSchema,
) raises -> Optional[ArcPointer[List[UInt8]]]:
    if schema.metadata == 0:
        return None
    var address = schema.metadata
    var count = _metadata_length(address)
    if count == 0:
        return None
    for _ in range(count):
        var length = _metadata_length(address)
        address += length
        length = _metadata_length(address)
        address += length
    var data = List[UInt8](capacity=address - schema.metadata)
    for i in range(address - schema.metadata):
        data.append(_read[UInt8](schema.metadata, i))
    return ArcPointer(data^)


def _metadata_value(schema: ArrowSchema, key: String) raises -> String:
    if schema.metadata == 0:
        return ""
    var address = schema.metadata
    var count = _metadata_length(address)
    var result = String()
    var found = False
    for _ in range(count):
        var key_length = _metadata_length(address)
        var matches = key_length == key.byte_length()
        if matches:
            for i in range(key_length):
                matches = (
                    matches and _read[UInt8](address, i) == key.as_bytes()[i]
                )
        address += key_length
        var length = _metadata_length(address)
        if matches:
            if found:
                raise Error("Duplicate Arrow metadata key: " + key)
            # Only the requested spatial metadata is textual. Unrelated
            # application metadata may contain arbitrary binary bytes.
            result = String(
                StringSpan(from_utf8=_span[UInt8](address, 0, length))
            )
            found = True
        address += length
    return result


def _set_metadata(
    mut schema: ArrowSchema, keys: List[String], values: List[String]
):
    """Set metadata on a schema owned by this exporter."""
    ref state = _at[_SchemaState](schema.private_data)[]
    state.metadata = _metadata_pack(keys, values)
    schema.metadata = Int(state.metadata.unsafe_ptr())


struct _ArrayState(Movable):
    """Private data of an exported ArrowArray.

    `keep` holds a Series sharing the exported buffers, so they outlive the
    source frame; `owned` holds buffers converted for export (Bool bits,
    Date32 values). `children` are heap ArrowArrays released with the parent.
    """

    var keep: List[Series]
    var owned: List[List[UInt8]]
    var buffers: List[Int]  # the `const void**` array
    var children: List[Int]  # ArrowArray* (heap), owned
    var dictionary: Int  # ArrowArray* (heap), owned; 0 if none
    var releases: Int  # optional Int* counter, for tests

    def __init__(out self):
        self.keep = List[Series]()
        self.owned = List[List[UInt8]]()
        self.buffers = List[Int]()
        self.children = List[Int]()
        self.dictionary = 0
        self.releases = 0


def _release_schema(schema: Pointer[ArrowSchema, MutAnyOrigin]) abi("C"):
    var state = _reclaim[_SchemaState](schema[].private_data)
    for child in state.children:
        var pointer = _at[ArrowSchema](child)
        if pointer[].release != 0:
            _call_schema_release(pointer)
        _ = _reclaim[ArrowSchema](child)
    if state.dictionary != 0:
        var pointer = _at[ArrowSchema](state.dictionary)
        if pointer[].release != 0:
            _call_schema_release(pointer)
        _ = _reclaim[ArrowSchema](state.dictionary)
    schema[].release = 0


def _release_array(array: Pointer[ArrowArray, MutAnyOrigin]) abi("C"):
    var state = _reclaim[_ArrayState](array[].private_data)
    for child in state.children:
        var pointer = _at[ArrowArray](child)
        if pointer[].release != 0:
            _call_array_release(pointer)
        _ = _reclaim[ArrowArray](child)
    if state.dictionary != 0:
        var pointer = _at[ArrowArray](state.dictionary)
        if pointer[].release != 0:
            _call_array_release(pointer)
        _ = _reclaim[ArrowArray](state.dictionary)
    if state.releases != 0:
        _at[Int](state.releases)[] += 1
    array[].release = 0


# Function pointers and addresses convert through memory: C fields hold
# addresses (nullable), and Mojo cannot rebind an Int to a function type.


def _schema_release_address() -> Int:
    var callback: _SchemaRelease = _release_schema
    return Pointer(to=callback).unsafe_bitcast[Int]()[]


def _array_release_address() -> Int:
    var callback: _ArrayRelease = _release_array
    return Pointer(to=callback).unsafe_bitcast[Int]()[]


def _call_schema_release(schema: Pointer[ArrowSchema, MutAnyOrigin]):
    var address = schema[].release
    Pointer(to=address).unsafe_bitcast[_SchemaRelease]()[](schema)


def _call_array_release(array: Pointer[ArrowArray, MutAnyOrigin]):
    var address = array[].release
    Pointer(to=address).unsafe_bitcast[_ArrayRelease]()[](array)


def _numeric_format(dtype: DType) -> String:
    """Arrow format characters for the numeric storage types."""
    if dtype == DType.int8:
        return "c"
    if dtype == DType.uint8:
        return "C"
    if dtype == DType.int16:
        return "s"
    if dtype == DType.uint16:
        return "S"
    if dtype == DType.int32:
        return "i"
    if dtype == DType.uint32:
        return "I"
    if dtype == DType.int64:
        return "l"
    if dtype == DType.uint64:
        return "L"
    if dtype == DType.float32:
        return "f"
    if dtype == DType.float16:
        return "e"
    if dtype == DType.float64:
        return "g"
    # Arrow has no 128-bit integer type.
    return ""


def _enum_values_text(categories: List[String]) -> String:
    var text = String()
    for category in categories:
        text += String(category.byte_length()) + ";" + category
    return text^


def _enum_values(text: String) raises -> List[String]:
    """The categories `_enum_values_text` wrote."""
    var categories = List[String]()
    var bytes = text.as_bytes()
    var at = 0
    while at < len(bytes):
        var length = 0
        var digits = 0
        while at < len(bytes) and bytes[at] != UInt8(ord(";")):
            var digit = Int(bytes[at]) - ord("0")
            if digit < 0 or digit > 9:
                raise Error("Invalid enum categories in Arrow metadata")
            length = length * 10 + digit
            digits += 1
            at += 1
        if digits == 0 or at >= len(bytes) or at + 1 + length > len(bytes):
            raise Error("Invalid enum categories in Arrow metadata")
        at += 1
        categories.append(String(StringSpan(from_utf8=bytes[at : at + length])))
        at += length
    return categories^


def _dictionary_values(dtype: DataType) raises -> Series:
    """A categorical's dictionary as a String series (Arrow's dictionary
    values array)."""
    var dictionary = dtype.dictionary()
    var n = len(dictionary[])
    return Series(
        "",
        StringColumn._from_buffers(
            dictionary[].bytes,
            dictionary[].offsets,
            _Buffer(List[UInt8]()),
            0,
            n,
        ),
    )


def _format(dtype: DataType) raises -> String:
    if dtype == DataType.NULL:
        return "n"
    if dtype.is_categorical():
        # Arrow dictionary encoding: the format names the index type; the
        # values ride in the schema's and array's `dictionary` (#106).
        return _format(dtype.code_type())
    if dtype.is_decimal():
        var format = (
            "d:" + String(dtype.precision()) + "," + String(dtype.scale())
        )
        # decimal128 has no width suffix; decimal32 and decimal64 do.
        var width = dtype.decimal_width()
        return format if width == 128 else format + "," + String(width)
    if dtype == DataType.INT128 or dtype == DataType.UINT128:
        # Arrow has no 128-bit integer; a decimal of scale 0 has the same
        # 16-byte layout and holds the values readers can represent.
        return "d:38,0"
    if dtype.is_numeric():
        return _numeric_format(dtype.storage().value())
    if dtype == DataType.BOOL:
        return "b"
    if dtype == DataType.STRING:
        return "U"
    if dtype._is_bytes():
        return "Z"
    if dtype == DataType.DATE:
        return "tdD"
    if dtype == DataType.TIME:
        return "ttn"
    if dtype.is_list():
        return "+L"
    if dtype.is_array():
        return "+w:" + String(dtype.width())
    if dtype.is_struct():
        return "+s"
    var unit = String(dtype.unit()[byte=0])
    if dtype.is_datetime():
        # Arrow's zone rides after the colon; empty means naive.
        return "ts" + unit + ":" + dtype.time_zone()
    if dtype.is_duration():
        return "tD" + unit
    raise Error("Cannot export dtype " + dtype.name() + " to Arrow")


def _fill_schema(mut schema: ArrowSchema, series: Series) raises:
    # The current C adapter publishes the established large_utf8 `U` layout.
    # Native Utf8View output needs Arrow C's final variadic buffer-size array;
    # export uses StringColumn.to_large_utf8() until that complete ABI lands.
    var state = _SchemaState(_format(series.dtype()), series.name())
    var dtype = series.dtype()
    if dtype.is_list_like():
        var child = _leak(ArrowSchema())
        _fill_schema(
            _at[ArrowSchema](child)[],
            series.list_column().child().rename("item"),
        )
        state.children.append(child)
    elif dtype.is_struct():
        var column = series.struct_column()
        for i in range(column.field_count()):
            var child = _leak(ArrowSchema())
            _fill_schema(_at[ArrowSchema](child)[], column.field(i))
            state.children.append(child)
    if series._field_metadata:
        state.metadata = series._field_metadata.value()[].copy()
        if dtype.is_geometry() and not _has_extension_name(state.metadata):
            _append_metadata(
                state.metadata,
                _metadata_pack(
                    ["ARROW:extension:name", "ARROW:extension:metadata"],
                    ["geoarrow.wkb", dtype.geometry_metadata()],
                ),
            )
    if dtype.is_enum():
        var listed = _metadata_pack(
            [String(ENUM_VALUES_KEY)],
            [_enum_values_text(dtype.categories())],
        )
        if len(state.metadata) == 0:
            state.metadata = listed^
        elif not _has_key(state.metadata, ENUM_VALUES_KEY):
            _append_metadata(state.metadata, listed)
    schema.format = Int(state.format.unsafe_ptr())
    schema.name = Int(state.name.unsafe_ptr())
    schema.metadata = Int(state.metadata.unsafe_ptr()) if len(
        state.metadata
    ) else 0
    schema.flags = ARROW_FLAG_NULLABLE
    if dtype.is_enum():
        # An enum's categories are fixed and ordered as declared, which is
        # what an ordered dictionary says; a categorical's are not.
        schema.flags |= ARROW_FLAG_DICTIONARY_ORDERED
    schema.n_children = Int64(len(state.children))
    schema.children = (
        Int(state.children.unsafe_ptr()) if len(state.children) > 0 else 0
    )
    schema.dictionary = 0
    if dtype.is_categorical():
        var values = _leak(ArrowSchema())
        _fill_schema(_at[ArrowSchema](values)[], _dictionary_values(dtype))
        state.dictionary = values
        schema.dictionary = values
    schema.private_data = _leak(state^)
    schema.release = _schema_release_address()
    if dtype.is_geometry() and not series._field_metadata:
        _set_metadata(
            schema,
            ["ARROW:extension:name", "ARROW:extension:metadata"],
            ["geoarrow.wkb", dtype.geometry_metadata()],
        )


def _fill_array(
    mut array: ArrowArray, series: Series, releases: Int = 0
) raises:
    var state = _ArrayState()
    state.releases = releases
    # ArrowArray represents one array; this single-array adapter materializes
    # chunked input explicitly. A stream exporter is a separate interface.
    var materialized = series.rechunk()
    if (
        materialized._data.isa[StringColumn]()
        and materialized._data[StringColumn]._is_view_storage()
    ):
        materialized = Series(
            materialized.name(),
            materialized._data[StringColumn].to_large_utf8(),
        )
    state.keep.append(materialized^)
    ref kept = state.keep[0]
    var length = len(series)
    array.length = Int64(length)
    array.null_count = Int64(series.null_count())
    array.n_children = 0
    array.children = 0
    array.dictionary = 0
    var dtype = series.dtype()
    if dtype == DataType.NULL:
        # Arrow Null has no buffers: nullness is implicit in the type.
        array.offset = 0
    elif kept._data.isa[StringColumn]():
        ref column = kept._data[StringColumn]
        array.offset = Int64(column._offset)
        state.buffers.append(
            Int(column.unsafe_validity()) if len(column._bits[]) != 0 else 0
        )
        state.buffers.append(Int(column._offsets[].unsafe_ptr()))
        state.buffers.append(Int(column._bytes[].unsafe_ptr()))
    elif kept._data.isa[BoolColumn]():
        # Values are already an Arrow bitmap: zero-copy, like every other
        # fixed-width type.
        ref column = kept._data[BoolColumn]
        array.offset = Int64(column._offset)
        state.buffers.append(
            Int(column.unsafe_validity()) if len(column._bits[]) != 0 else 0
        )
        state.buffers.append(Int(column._data[].unsafe_ptr()))
    elif dtype.is_array():
        # fixed_size_list: no offsets; row i's elements are child rows
        # [i * width, (i + 1) * width), a null row's included.
        ref column = kept._data[ListColumn]
        array.offset = 0
        state.owned.append(
            _copy_validity(column._bits[], column._offset, length)
        )
        state.buffers.append(
            Int(state.owned[0].unsafe_ptr()) if len(state.owned[0]) else 0
        )
        var child = _leak(ArrowArray())
        _fill_array(
            _at[ArrowArray](child)[],
            _array_child(column, dtype.width()),
            releases,
        )
        state.children.append(child)
        array.n_children = 1
        array.children = Int(state.children.unsafe_ptr())
    elif kept._data.isa[ListColumn]():
        # large_list: shared Int64 offsets (absolute into the child) plus
        # the whole child exported as one child array; the window is the
        # parent offset.
        ref column = kept._data[ListColumn]
        array.offset = Int64(column._offset)
        state.buffers.append(column.unsafe_validity())
        state.buffers.append(Int(column._offsets[].unsafe_ptr()))
        var child = _leak(ArrowArray())
        _fill_array(_at[ArrowArray](child)[], column.child(), releases)
        state.children.append(child)
        array.n_children = 1
        array.children = Int(state.children.unsafe_ptr())
    elif kept._data.isa[StructColumn]():
        # Fields are exported over the same window, so the struct itself
        # carries a rebased validity and no offset.
        ref column = kept._data[StructColumn]
        array.offset = 0
        state.owned.append(
            _copy_validity(column._bits[], column._offset, length)
        )
        state.buffers.append(
            Int(state.owned[0].unsafe_ptr()) if len(state.owned[0]) else 0
        )
        for i in range(column.field_count()):
            var child = _leak(ArrowArray())
            _fill_array(_at[ArrowArray](child)[], column.field(i), releases)
            state.children.append(child)
        array.n_children = Int64(len(state.children))
        array.children = Int(state.children.unsafe_ptr())
    elif dtype.is_decimal() and dtype.decimal_width() == 64:
        ref column = kept._data[Column[Int64]]
        array.offset = Int64(column._offset)
        state.buffers.append(
            Int(column.unsafe_validity()) if len(column._bits[]) != 0 else 0
        )
        state.buffers.append(Int(column._data[].unsafe_ptr()))
    elif dtype.is_decimal() and dtype.decimal_width() == 32:
        ref column = kept._data[Column[Int32]]
        array.offset = Int64(column._offset)
        state.buffers.append(
            Int(column.unsafe_validity()) if len(column._bits[]) != 0 else 0
        )
        state.buffers.append(Int(column._data[].unsafe_ptr()))
    elif dtype.is_decimal():
        ref column = kept._data[Column[Int128]]
        array.offset = Int64(column._offset)
        state.buffers.append(
            Int(column.unsafe_validity()) if len(column._bits[]) != 0 else 0
        )
        state.buffers.append(Int(column._data[].unsafe_ptr()))
    elif dtype == DataType.DATE:
        # Arrow date32 holds Int32 days; narrow (range-checked) at export.
        ref column = kept._data[Column[Int64]]
        var days = List[UInt8](length=4 * length, fill=0)
        var out = days.unsafe_ptr().unsafe_bitcast[Int32]()
        for i in range(length):
            if not column._valid(i):
                continue
            var day = column._get(i)
            if day < Int64(Int32.min) or day > Int64(Int32.max):
                raise Error("date outside the Arrow date32 range")
            out.unsafe_offset(i).unsafe_store(Int32(day))
        state.owned.append(
            _copy_validity(column._bits[], column._offset, length)
        )
        state.owned.append(days^)
        array.offset = 0
        state.buffers.append(
            Int(state.owned[0].unsafe_ptr()) if len(state.owned[0]) else 0
        )
        state.buffers.append(Int(state.owned[1].unsafe_ptr()))
    else:
        if dtype == DataType.UINT128:
            _check_uint128(kept)
        # Every numeric (and remaining temporal) type is zero-copy.
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            if kept._data.isa[Column[Scalar[D]]]():
                ref column = kept._data[Column[Scalar[D]]]
                array.offset = Int64(column._offset)
                state.buffers.append(
                    Int(column.unsafe_validity()) if len(column._bits[])
                    != 0 else 0
                )
                state.buffers.append(Int(column._data[].unsafe_ptr()))
    if length == 0:
        # A zero-length array reads no values, and a consumer may size its
        # buffers from the length alone, which an offset past their start
        # would overrun.
        array.offset = 0
    if dtype.is_categorical():
        var values = _leak(ArrowArray())
        _fill_array(
            _at[ArrowArray](values)[], _dictionary_values(dtype), releases
        )
        state.dictionary = values
        array.dictionary = values
    array.n_buffers = Int64(len(state.buffers))
    array.buffers = Int(state.buffers.unsafe_ptr()) if len(state.buffers) else 0
    array.private_data = _leak(state^)
    array.release = _array_release_address()


def _check_uint128(series: Series) raises:
    """Raise on a UInt128 value that the decimal(38, 0) it is exported as
    does not hold."""
    ref column = series._data[Column[UInt128]]
    var limit = pow10(38).cast[DType.uint128]()
    for i in range(len(column)):
        if column._valid(i) and column._get(i) >= limit:
            raise Error(
                "uint128 value "
                + String(column._get(i))
                + " has more than the 38 digits Arrow's decimal holds; cast"
                + " the column to string"
            )


def _array_child(column: ListColumn, width: Int) raises -> Series:
    """The child rows of an array column laid out as Arrow's
    fixed_size_list needs them: `width` per row, and null elements beneath
    a null row. What a null row stores is never visible, so it is not
    exported; a consumer sees nulls there rather than stale values."""
    var n = len(column)
    var start = column._start(0) if n > 0 else 0
    var regular = True
    for i in range(n):
        if (
            column._start(i) != start + i * width
            or column._physical_count(i) != width
            or not column._valid(i)
        ):
            regular = False
            break
    if regular:
        return column.child().slice(start, n * width)
    var rows = List[Int](capacity=n * width)
    for i in range(n):
        var at = column._start(i)
        var stored = column._valid(i) and column._physical_count(i) == width
        for k in range(width):
            rows.append(at + k if stored else -1)
    return column.child().take_or_null(rows)


def export_arrow_series(
    series: Series, mut array: ArrowArray, mut schema: ArrowSchema
) raises:
    """Fill consumer-allocated ArrowArray and ArrowSchema structs.

    The consumer owns both structs afterwards and must call each `release`
    once; the exported buffers stay alive until then.
    """
    _export_series(series, array, schema, 0)


def _export_series(
    series: Series,
    mut array: ArrowArray,
    mut schema: ArrowSchema,
    releases: Int,
) raises:
    _fill_schema(schema, series)
    _fill_array(array, series, releases)


def export_arrow_series(
    series: Series, array_address: Int, schema_address: Int
) raises:
    """Export into structs at raw addresses (for C or Python consumers)."""
    export_arrow_series(
        series,
        _at[ArrowArray](array_address)[],
        _at[ArrowSchema](schema_address)[],
    )


def export_arrow(
    frame: DataFrame, mut array: ArrowArray, mut schema: ArrowSchema
) raises:
    """Export a frame as an Arrow struct array (format `+s`), the shape
    used for a record batch."""
    _export_frame(frame, array, schema, 0)


def export_arrow(
    frame: DataFrame, array_address: Int, schema_address: Int
) raises:
    """Export into structs at raw addresses (for C or Python consumers)."""
    export_arrow(
        frame,
        _at[ArrowArray](array_address)[],
        _at[ArrowSchema](schema_address)[],
    )


def _set_struct_schema(mut schema: ArrowSchema, var state: _SchemaState):
    """Fill a "+s" schema; `state` moves to the heap as private data."""
    schema.format = Int(state.format.unsafe_ptr())
    schema.name = Int(state.name.unsafe_ptr())
    schema.metadata = 0
    schema.flags = 0
    schema.n_children = Int64(len(state.children))
    schema.children = Int(state.children.unsafe_ptr())
    schema.dictionary = 0
    schema.release = _schema_release_address()
    schema.private_data = _leak(state^)


def _set_struct_array(
    mut array: ArrowArray, length: Int, var state: _ArrayState
):
    """Fill a struct array; `state` moves to the heap as private data."""
    array.length = Int64(length)
    array.null_count = 0
    array.offset = 0
    array.n_buffers = 1
    array.buffers = Int(state.buffers.unsafe_ptr())
    array.n_children = Int64(len(state.children))
    array.children = Int(state.children.unsafe_ptr())
    array.dictionary = 0
    array.release = _array_release_address()
    array.private_data = _leak(state^)


def _export_frame(
    frame: DataFrame,
    mut array: ArrowArray,
    mut schema: ArrowSchema,
    releases: Int,
) raises:
    var schema_state = _SchemaState("+s", "")
    var array_state = _ArrayState()
    array_state.releases = releases
    array_state.buffers.append(0)  # a struct array has no validity here
    for column in frame._columns:
        var child_schema = _leak(ArrowSchema())
        var child_array = _leak(ArrowArray())
        _fill_schema(_at[ArrowSchema](child_schema)[], column)
        _fill_array(_at[ArrowArray](child_array)[], column, releases)
        schema_state.children.append(child_schema)
        array_state.children.append(child_array)
    # Write through `mut` arguments: after a value is moved, any MutAnyOrigin
    # dereference in the same function counts as a later use of it.
    _set_struct_schema(schema, schema_state^)
    _set_struct_array(array, frame.height(), array_state^)


def export_arrow_schema(schema: Schema, mut target: ArrowSchema) raises:
    """Fill a consumer-allocated ArrowSchema with `schema` as a struct
    schema (format `+s`), the schema export_arrow gives a frame with these
    columns. The consumer must call `release` once."""
    var state = _SchemaState("+s", "")
    for field in schema.items():
        var child = _leak(ArrowSchema())
        _fill_schema(
            _at[ArrowSchema](child)[],
            Series.full_null(field.name, field.dtype, 0),
        )
        state.children.append(child)
    _set_struct_schema(target, state^)


# ---------------------------------------------------------------------------
# Import


def _buffer(array: ArrowArray, index: Int) -> Int:
    return _at[Int](array.buffers + 8 * index)[]


def _import_bits(address: Int, offset: Int, length: Int) -> List[UInt8]:
    """Validity bits [offset, offset + length), rebased; all valid if NULL."""
    if address == 0:
        return List[UInt8](length=(length + 7) // 8, fill=255)
    var first = offset // 8
    var bytes = (offset + length + 7) // 8 - first
    var source = List[UInt8](capacity=bytes)
    source.extend(_span[UInt8](address, first, bytes))
    return _copy_bits(source, offset % 8, length)


def _read[T: TrivialRegisterPassable](address: Int, index: Int) -> T:
    return _at[T](address).unsafe_offset(index)[]


def _span[
    T: TrivialRegisterPassable
](address: Int, start: Int, length: Int) -> Span[T, MutAnyOrigin]:
    return Span[T, MutAnyOrigin](
        unsafe_ptr=_at[T](address).unsafe_offset(start), length=length
    )


def _import_fixed[
    T: TrivialRegisterPassable
](array: ArrowArray, length: Int, offset: Int) -> List[T]:
    """Bulk-copy `length` values starting at `offset` from buffer 1."""
    var values = List[T](capacity=length)
    values.extend(_span[T](_buffer(array, 1), offset, length))
    return values^


def _as_int64[
    T: TrivialRegisterPassable & Intable
](array: ArrowArray, length: Int, offset: Int, scale: Int64 = 1) -> List[Int64]:
    var values = List[Int64](capacity=length)
    var data = _buffer(array, 1)
    for i in range(length):
        values.append(Int64(Int(_read[T](data, offset + i))) * scale)
    return values^


def _int64_column(
    var values: List[Int64], var bits: List[UInt8]
) -> Column[Int64]:
    return Column[Int64](values=values^, bits=bits^)


comptime _INDEX_DTYPES: List[DType] = [
    DType.int8,
    DType.int16,
    DType.int32,
    DType.int64,
    DType.uint8,
    DType.uint16,
    DType.uint32,
    DType.uint64,
]


def _import_dictionary(
    array: ArrowArray,
    schema: ArrowSchema,
    name: String,
    owner: Optional[ArcPointer[_ForeignOwner]] = None,
) raises -> Series:
    """A dictionary-encoded array as a categorical, or as an enum when the
    dictionary is ordered: its values, in order, are then the enum's
    categories. Categories listed in the field's metadata (a schema with no
    data has no dictionary values) make an enum of those. An ordered
    dictionary that holds no values, a null or a repeated value cannot be
    an enum's categories and stays a categorical."""
    var result = _import_categorical(array, schema, name, owner)
    var listed = _metadata_value(schema, ENUM_VALUES_KEY)
    if listed != "":
        return result.cast(DataType.enum(_enum_values(listed)))
    if (schema.flags & ARROW_FLAG_DICTIONARY_ORDERED) == 0:
        return result^
    var values = _import_child(
        _at[ArrowArray](array.dictionary)[],
        _at[ArrowSchema](schema.dictionary)[],
        owner,
    )
    if len(values) == 0 or values.null_count() > 0:
        return result^
    var labels = List[String](capacity=len(values))
    var seen = Dict[String, Bool]()
    for i in range(len(values)):
        var label = values.get(i).string()
        if label in seen:
            return result^
        seen[label] = True
        labels.append(label^)
    return result.cast(DataType.enum(labels))


def _import_categorical(
    array: ArrowArray,
    schema: ArrowSchema,
    name: String,
    owner: Optional[ArcPointer[_ForeignOwner]] = None,
) raises -> Series:
    """A dictionary-encoded array as a categorical (#106). Its indices are
    an integer array and its values a string array. A dictionary of
    distinct, non-null values with indices in range is kept as it is, codes
    included, so a round trip is unchanged; any other is decoded and
    encoded again."""
    var index_array = ArrowArray()
    index_array.length = array.length
    index_array.null_count = array.null_count
    index_array.offset = array.offset
    index_array.n_buffers = array.n_buffers
    index_array.n_children = array.n_children
    index_array.buffers = array.buffers
    index_array.children = array.children
    var index_schema = ArrowSchema()
    index_schema.format = schema.format
    index_schema.name = schema.name
    index_schema.flags = schema.flags
    var indices = _import_child(index_array, index_schema, owner)
    var values = _import_child(
        _at[ArrowArray](array.dictionary)[],
        _at[ArrowSchema](schema.dictionary)[],
        owner,
    )
    if values.dtype().physical() != DataType.STRING:
        raise Error(
            "Arrow dictionaries of "
            + values.dtype().name()
            + " are not supported"
        )
    var count = len(values)
    var flat_indices = indices.rechunk() if indices.is_chunked() else (
        indices.copy()
    )
    var compatible = Bool(owner) and flat_indices._data.isa[Column[UInt32]]()
    var codes = List[UInt32](capacity=0 if compatible else len(indices))
    var valid = List[Bool](capacity=0 if compatible else len(indices))
    var in_range = True
    # Indices are read at their own integer type: a cast to Int64 first was
    # most of a dictionary column's import.
    var typed = False
    comptime for t in range(len(_INDEX_DTYPES)):
        comptime D = _INDEX_DTYPES[t]
        if flat_indices._data.isa[Column[Scalar[D]]]():
            typed = True
            ref index_column = flat_indices._data[Column[Scalar[D]]]
            var data = index_column._ptr()
            var nulls = index_column.null_count() > 0
            for i in range(len(index_column)):
                if nulls and not index_column._valid(i):
                    if not compatible:
                        codes.append(0)
                        valid.append(False)
                    continue
                var index = Int(data[unsafe_offset=i])
                if index < 0 or index >= count:
                    in_range = False
                    break
                if not compatible:
                    codes.append(UInt32(index))
                    valid.append(True)
    if not typed:
        raise Error("Arrow dictionary indices must be integers")
    var distinct = in_range and values.null_count() == 0
    if distinct and count > 1:
        var flat_values = values.rechunk() if values.is_chunked() else (
            values.copy()
        )
        var keys = encode_string_rows_parallel(
            flat_values, True, worker_count(count)
        )
        distinct = keys.count() == count
    if not in_range:
        raise Error("Arrow dictionary index out of range")
    if not distinct:
        var strings = StringBuilder(len(indices))
        for i in range(len(indices)):
            var present = not flat_indices.get(
                i
            ).is_null() if compatible else valid[i]
            if present:
                var code = flat_indices._data[Column[UInt32]]._get(
                    i
                ) if compatible else codes[i]
                var value = values.get(Int(code))
                if value.is_null():
                    strings.append_null()
                else:
                    strings.append(value.string())
            else:
                strings.append_null()
        return encode(Series(name, strings^.finish()))
    var flat = values.rechunk()
    var column = flat._data[StringColumn].to_large_utf8()
    var dictionary = CategoricalDictionary(
        column._bytes, column._offsets._window(column._offset, len(column) + 1)
    )
    if compatible:
        return indices.with_dtype(
            DataType.categorical(dictionary^, distinct=True)
        )
    var any_null = False
    for v in valid:
        any_null = any_null or not v
    # No validity bitmap when nothing is null, as other imports leave it.
    var coded = Column[UInt32](codes^, valid) if any_null else Column[UInt32](
        codes^
    )
    return Series(name, coded^).with_dtype(
        DataType.categorical(dictionary^, distinct=True)
    )


def _import_child(
    array: ArrowArray,
    schema: ArrowSchema,
    owner: Optional[ArcPointer[_ForeignOwner]] = None,
) raises -> Series:
    var extension = _metadata_value(schema, "ARROW:extension:name")
    var result = _import_storage(array, schema, owner)
    if extension == "geoarrow.wkb":
        var metadata = _metadata_value(schema, "ARROW:extension:metadata")
        result = from_wkb(result, "{}" if metadata == "" else metadata)
    result._field_metadata = _copy_metadata(schema)
    return result^


def _required_buffers(format: String) -> Int:
    """The buffers an array of this format has at least (views count their
    sizes buffer and no data buffers)."""
    if format == "n":
        return 0
    if format == "+s" or format.startswith("+w:"):
        return 1
    if format in ["u", "U", "z", "Z", "vu", "vz"]:
        return 3
    return 2


def _import_storage(
    array: ArrowArray,
    schema: ArrowSchema,
    owner: Optional[ArcPointer[_ForeignOwner]] = None,
) raises -> Series:
    var format = _read_c_string(schema.format)
    var name = _read_c_string(schema.name)
    var length = Int(array.length)
    var offset = Int(array.offset)
    if length < 0 or offset < 0 or offset > Int.max - length - 7:
        raise Error("Arrow array length and offset are invalid")

    var required_buffers = _required_buffers(format)
    if (required_buffers > 0 and array.buffers == 0) or array.n_buffers < Int64(
        required_buffers
    ):
        raise Error("Arrow array has fewer buffers than required by its format")

    if array.dictionary != 0 and schema.dictionary != 0:
        return _import_dictionary(array, schema, name, owner)
    if array.dictionary != 0 or schema.dictionary != 0:
        raise Error("Arrow dictionary array without its dictionary")
    if format == "n":
        return Series.full_null(name, DataType.NULL, length)
    # A validity buffer on an array with no nulls (Arrow says 0; -1 is
    # unknown) is dropped: no bitmap is how a column says every row is
    # valid, and the kernels' fast paths take it (Parquet readers attach
    # one to every column, and checked per-row reads of an all-valid
    # bitmap cost a branch per value for nothing).
    var bits = List[UInt8]() if (
        _buffer(array, 0) == 0
        or array.null_count == 0
        or (owner and _borrow_buffer_format(format))
    ) else _import_bits(_buffer(array, 0), offset, length)
    if format.startswith("d:"):
        # "d:precision,scale" is decimal128; a third field names the width.
        var parts = String(format[byte = 2 : format.byte_length()]).split(",")
        if len(parts) < 2 or len(parts) > 3:
            raise Error("Invalid Arrow decimal format " + format)
        var precision = Int(String(parts[0]))
        var scale = Int(String(parts[1]))
        var width = Int(String(parts[2])) if len(parts) == 3 else 128
        var dtype = DataType.decimal(precision, scale, width)
        if width == 64:
            return Series(
                name,
                _fixed_column[Int64](array, length, offset, bits^, owner),
            ).with_dtype(dtype)
        if width == 32:
            return Series(
                name,
                _fixed_column[Int32](array, length, offset, bits^, owner),
            ).with_dtype(dtype)
        return Series(
            name,
            _fixed_column[Int128](array, length, offset, bits^, owner),
        ).with_dtype(dtype)
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        # Arrow has no 128-bit integer format to match.
        if not is_wide(D) and format == _numeric_format(D):
            var column = _fixed_column[Scalar[D]](
                array, length, offset, bits^, owner
            )
            return Series(name, column^)
    if format == "b":
        if owner:
            var prefix = offset % 8
            var data = _foreign_values[UInt8](
                _buffer(array, 1),
                offset // 8,
                (prefix + length + 7) // 8,
                owner.value(),
            )
            return Series(
                name,
                BoolColumn._from_buffers(
                    data,
                    _foreign_validity(array, owner.value()),
                    prefix,
                    length,
                ),
            )

        return Series(
            name,
            BoolColumn(
                values=_import_bits(_buffer(array, 1), offset, length),
                bits=bits^,
                length=length,
            ),
        )
    if format == "vu" or format == "vz":
        return _import_views(array, name, format == "vz", owner)
    if format == "U" or format == "u" or format == "Z" or format == "z":
        # large_utf8/utf8 and large_binary/binary share one layout; binary
        # is tagged so its bytes are never read as text.
        var large = format == "U" or format == "Z"
        var offsets_address = _buffer(array, 1)
        var data = _buffer(array, 2)

        def text_offset(i: Int) {imm large, imm offsets_address} -> Int:
            if large:
                return Int(_read[Int64](offsets_address, i))
            return Int(_read[Int32](offsets_address, i))

        if owner:
            var prefix = offset % 8
            var offsets = _foreign_offsets(array, large, owner.value())
            var previous = offsets[][prefix]
            if previous < 0:
                raise Error("Arrow string offsets must not be negative")
            for i in range(prefix + 1, prefix + length + 1):
                if offsets[][i] < previous:
                    raise Error("Arrow string offsets must not decrease")
                previous = offsets[][i]
            var text = _foreign_values[UInt8](
                data, 0, Int(previous), owner.value()
            )
            var strings = StringColumn._from_buffers(
                text,
                offsets,
                _foreign_validity(array, owner.value()),
                prefix,
                length,
            )
            if format == "Z" or format == "z":
                return Series(name, strings^).with_dtype(DataType.BINARY)
            return Series(name, strings^)
        var first = text_offset(offset)
        var total = text_offset(offset + length) - first
        var text = List[UInt8](capacity=total)
        text.extend(_span[UInt8](data, first, total))
        var offsets = List[Int64](capacity=length + 1)
        for i in range(length + 1):
            offsets.append(Int64(text_offset(offset + i) - first))
        # Text is held as views over the copied bytes, the layout every
        # string kernel reads; binary keeps its offsets.
        var strings = StringColumn(
            bytes=text^, offsets=offsets^, bits=bits^, length=length
        )
        if format == "Z" or format == "z":
            return Series(name, strings^).with_dtype(DataType.BINARY)
        return Series(name, strings._as_views())
    if format == "tdD":
        return Series(
            name, _int64_column(_as_int64[Int32](array, length, offset), bits^)
        ).with_dtype(DataType.DATE)
    if format == "tdm":
        var ms = _import_fixed[Int64](array, length, offset)
        for i in range(length):
            ms[i] = ms[i] // 86_400_000
        return Series(name, _int64_column(ms^, bits^)).with_dtype(DataType.DATE)
    if format == "ttn":
        return Series(
            name,
            _fixed_column[Int64](array, length, offset, bits^, owner),
        ).with_dtype(DataType.TIME)
    if format == "ttu":
        return Series(
            name,
            _int64_column(_as_int64[Int64](array, length, offset, 1000), bits^),
        ).with_dtype(DataType.TIME)
    if format == "ttm":
        return Series(
            name,
            _int64_column(
                _as_int64[Int32](array, length, offset, 1_000_000), bits^
            ),
        ).with_dtype(DataType.TIME)
    if format == "tts":
        return Series(
            name,
            _int64_column(
                _as_int64[Int32](array, length, offset, 1_000_000_000), bits^
            ),
        ).with_dtype(DataType.TIME)
    if format.startswith("ts") and format.byte_length() >= 4:
        if String(format[byte=3]) != ":":
            raise Error("Unsupported Arrow format: " + format)
        # An IANA name or "+HH:MM" after the colon: the values are UTC.
        var dtype = DataType.datetime(
            _unit(format[byte=2]),
            String(format[byte = 4 : format.byte_length()]),
        )
        return Series(
            name,
            _int64_column(
                _ticks(array, length, offset, format), bits^
            ) if format[byte=2]
            == "s" else _fixed_column[Int64](
                array, length, offset, bits^, owner
            ),
        ).with_dtype(dtype)
    if format.startswith("tD") and format.byte_length() == 3:
        var dtype = DataType.duration(_unit(format[byte=2]))
        return Series(
            name,
            _int64_column(
                _ticks(array, length, offset, format), bits^
            ) if format[byte=2]
            == "s" else _fixed_column[Int64](
                array, length, offset, bits^, owner
            ),
        ).with_dtype(dtype)
    if format == "+L" or format == "+l":
        if array.n_children != 1 or schema.n_children != 1:
            raise Error("Arrow list array must have one child: " + name)
        var large = format == "+L"
        var offsets_address = _buffer(array, 1)

        def list_offset(i: Int) {imm large, imm offsets_address} -> Int:
            if large:
                return Int(_read[Int64](offsets_address, i))
            return Int(_read[Int32](offsets_address, i))

        var child_array = _at[ArrowArray](_at[Int](array.children)[])
        var child_schema = _at[ArrowSchema](_at[Int](schema.children)[])
        var child = _import_child(child_array[], child_schema[], owner)
        if owner:
            return Series(
                name,
                ListColumn._from_buffers(
                    _foreign_offsets(array, large, owner.value()),
                    child^,
                    _foreign_validity(array, owner.value()),
                    offset % 8,
                    length,
                ),
            )
        var first = list_offset(offset)
        var last = list_offset(offset + length)
        var offsets = List[Int64](capacity=length + 1)
        for i in range(length + 1):
            offsets.append(Int64(list_offset(offset + i) - first))
        return Series(
            name,
            ListColumn(offsets^, child.slice(first, last - first), bits^),
        )
    if format.startswith("+w:"):
        # fixed_size_list: row i's elements are child rows
        # [i * width, (i + 1) * width), counted from the array's offset.
        var width: Int
        try:
            width = Int(String(format[byte = 3 : format.byte_length()]))
        except:
            raise Error("Invalid Arrow fixed-size list format " + format)
        if width < 0:
            raise Error("Invalid Arrow fixed-size list format " + format)
        if array.n_children != 1 or schema.n_children != 1:
            raise Error("Arrow list array must have one child: " + name)
        var child_array = _at[ArrowArray](_at[Int](array.children)[])
        var child_schema = _at[ArrowSchema](_at[Int](schema.children)[])
        var child = _import_child(child_array[], child_schema[], owner)
        if len(child) < (offset + length) * width:
            raise Error("Arrow fixed-size list child is too short: " + name)
        var offsets = List[Int64](capacity=length + 1)
        for i in range(length + 1):
            offsets.append(Int64(i * width))
        var dtype = DataType.array(child.dtype(), width)
        return Series(
            name,
            ListColumn(
                offsets^,
                child.slice(offset * width, length * width),
                bits^,
            ),
        ).with_dtype(dtype)
    if format == "+s":
        if array.n_children != schema.n_children:
            raise Error("Arrow struct children counts differ: " + name)
        var fields = List[Series]()
        for k in range(Int(array.n_children)):
            var child_array = _at[ArrowArray](
                _at[Int](array.children + 8 * k)[]
            )
            var child_schema = _at[ArrowSchema](
                _at[Int](schema.children + 8 * k)[]
            )
            var child = _import_child(child_array[], child_schema[], owner)
            var prefix = offset % 8 if owner else 0
            fields.append(child.slice(offset - prefix, length + prefix))
        if owner:
            var prefix = offset % 8
            var column = StructColumn(fields^, length=length + prefix)
            column._bits = _foreign_validity(array, owner.value())
            column._offset = prefix
            column._length = length
            return Series(name, column^)
        return Series(name, StructColumn(fields^, bits^, length=length))
    raise Error("Unsupported Arrow format '" + format + "' for column " + name)


def _ticks(
    array: ArrowArray, length: Int, offset: Int, format: String
) raises -> List[Int64]:
    """Timestamp or duration values; seconds become milliseconds, the
    coarsest unit supported here."""
    if String(format[byte=2]) != "s":
        return _import_fixed[Int64](array, length, offset)
    var values = List[Int64](capacity=length)
    var data = _buffer(array, 1)
    var validity = _buffer(array, 0)
    for i in range(length):
        var row = offset + i
        if (
            validity != 0
            and array.null_count != 0
            and (
                _read[UInt8](validity, row // 8) & (UInt8(1) << UInt8(row % 8))
            )
            == 0
        ):
            values.append(0)
            continue
        var seconds = _read[Int64](data, row)
        if seconds > 9223372036854775 or seconds < -9223372036854775:
            raise Error("Arrow seconds value overflows milliseconds")
        values.append(seconds * 1000)
    return values^


def _unit(code: StringSpan) raises -> String:
    if code == "s":
        # Seconds are read as milliseconds (see _ticks).
        return "ms"
    if code == "n":
        return "ns"
    if code == "u":
        return "us"
    if code == "m":
        return "ms"
    raise Error("Unsupported Arrow time unit '" + String(code) + "'")


def _release_imported(mut array: ArrowArray, mut schema: ArrowSchema):
    if array.release != 0:
        _call_array_release(
            Pointer(to=array).unsafe_origin_cast[MutAnyOrigin]()
        )
    if schema.release != 0:
        _call_schema_release(
            Pointer(to=schema).unsafe_origin_cast[MutAnyOrigin]()
        )


def _release_retained_array(context: Int) abi("C"):
    var pointer = _at[ArrowArray](context)
    if pointer[].release != 0:
        _call_array_release(pointer)
    _ = _reclaim[ArrowArray](context)


def _retain_array(mut array: ArrowArray) -> ArcPointer[_ForeignOwner]:
    var held = ArrowArray()
    held.length = array.length
    held.null_count = array.null_count
    held.offset = array.offset
    held.n_buffers = array.n_buffers
    held.n_children = array.n_children
    held.buffers = array.buffers
    held.children = array.children
    held.dictionary = array.dictionary
    held.release = array.release
    held.private_data = array.private_data
    var address = _leak(held^)
    array.release = 0
    array.private_data = 0
    var callback: _ReleaseForeign = _release_retained_array
    return ArcPointer(
        _ForeignOwner(address, Pointer(to=callback).unsafe_bitcast[Int]()[])
    )


def _foreign_values[
    T: TrivialRegisterPassable
](
    base: Int, offset: Int, length: Int, owner: ArcPointer[_ForeignOwner]
) raises -> _Buffer[T]:
    if offset < 0 or length < 0:
        raise Error("Arrow buffer range must be nonnegative")
    if length == 0:
        return _Buffer(List[T]())
    if base == 0:
        raise Error("Arrow array has no values buffer")
    var stride = Int(_at[T](base).unsafe_offset(1)) - base
    if offset > Int.max // stride - length:
        raise Error("Arrow buffer range overflows")
    var address = base + offset * stride
    if address % stride == 0:
        return _Buffer[T].borrowed(address, length, owner)
    # Aligned typed storage is necessary for kernels. Copy raw bytes when
    # the foreign producer does not meet that alignment contract.
    var values = List[T](unsafe_uninit_length=length)
    unsafe_memcpy(
        dest=values.unsafe_ptr().unsafe_bitcast[UInt8](),
        src=_at[UInt8](address),
        count=length * stride,
    )
    return _Buffer(values^)


def _import_views(
    array: ArrowArray,
    name: String,
    binary: Bool,
    owner: Optional[ArcPointer[_ForeignOwner]],
) raises -> Series:
    if array.n_buffers < 3:
        raise Error("Arrow view array must have at least three buffers")
    var length = Int(array.length)
    var offset = Int(array.offset)
    var prefix = offset % 8
    var count = prefix + length
    var address = _buffer(array, 1)
    var descriptors: _Buffer[StringView]
    if count == 0:
        descriptors = _Buffer(List[StringView]())
    else:
        if address == 0:
            raise Error("Arrow view array has no descriptors")
        if offset > Int.max // 16 - length:
            raise Error("Arrow view descriptor range overflows")
        address += (offset - prefix) * 16
        if owner and address % 4 == 0:
            descriptors = _Buffer[StringView].borrowed(
                address, count, owner.value()
            )
        else:
            var views = List[StringView](unsafe_uninit_length=count)
            unsafe_memcpy(
                dest=views.unsafe_ptr().unsafe_bitcast[UInt8](),
                src=_at[UInt8](address),
                count=count * 16,
            )
            descriptors = _Buffer(views^)
    var buffers = List[_Buffer[UInt8]]()
    var total = 0
    var sizes = _buffer(array, Int(array.n_buffers) - 1)
    if array.n_buffers > 3 and sizes == 0:
        raise Error("Arrow view array has no variadic buffer sizes")
    # Copied descriptors that are all inline read no variadic buffer, so
    # none is copied (a null row's descriptor included: it is inline too).
    var external = Bool(owner)
    if not external:
        for i in range(count):
            if not descriptors[][i].is_inline():
                external = True
                break
    for k in range(Int(array.n_buffers) - 3 if external else 0):
        var size = Int(_read[Int64](sizes, k))
        if size < 0 or size > Int.max - total:
            raise Error("Arrow view buffer sizes are invalid")
        var buffer_address = _buffer(array, k + 2)
        if owner:
            buffers.append(
                _foreign_values[UInt8](buffer_address, 0, size, owner.value())
            )
        else:
            if size > 0 and buffer_address == 0:
                raise Error("Arrow view array has no variadic buffer")
            var bytes = List[UInt8](capacity=size)
            if size > 0:
                bytes.extend(_span[UInt8](buffer_address, 0, size))
            buffers.append(_Buffer(bytes^))
        total += size
    var bits = _foreign_validity(array, owner.value()) if owner else _Buffer(
        _import_bits(_buffer(array, 0), offset - prefix, count)
    )
    for i in range(prefix, count):
        var view = descriptors[][i].copy()
        if len(bits[]) > 0 and not _validity_bit(bits[], i):
            # Arrow leaves null descriptors unspecified. Internal string
            # kernels may inspect their lengths, so sanitize unsafe null
            # descriptors while retaining all compatible byte blocks.
            if not view.is_inline():
                var index = Int(view.buffer_index)
                var invalid = view.length > UInt32(Int32.max) or index >= len(
                    buffers
                )
                if not invalid:
                    invalid = Int(view.offset) > len(buffers[index][]) - Int(
                        view.length
                    )
                if invalid:
                    descriptors.writable()[i] = StringView(0, 0, 0, 0)
            continue
        if view.length > UInt32(Int32.max):
            raise Error("Arrow view length exceeds Int32")
        if view.is_inline():
            continue
        var index = Int(view.buffer_index)
        if index >= len(buffers):
            raise Error("Arrow view buffer index out of range")
        var first = Int(view.offset)
        var size = Int(view.length)
        if first > len(buffers[index][]) - size:
            raise Error("Arrow view byte range is out of bounds")
        var bytes = buffers[index][].unsafe_ptr().unsafe_offset(first)
        var expected = UInt32(0)
        for k in range(4):
            expected |= UInt32(bytes[unsafe_offset=k]) << UInt32(8 * k)
        if view.prefix != expected:
            raise Error("Arrow view prefix does not match its bytes")
    var storage = StringViewStorage(
        views=descriptors,
        buffers=buffers^,
        bits=bits,
        length=count,
        total_buffer_bytes=total,
    )
    var strings = StringColumn(storage^).slice(prefix, length)
    return Series(name, strings^).with_dtype(
        DataType.BINARY
    ) if binary else Series(name, strings^)


def _foreign_offsets(
    array: ArrowArray, large: Bool, owner: ArcPointer[_ForeignOwner]
) raises -> _Buffer[Int64]:
    var prefix = Int(array.offset) % 8
    var start = Int(array.offset) - prefix
    var count = prefix + Int(array.length) + 1
    var address = _buffer(array, 1)
    if address == 0 and array.length == 0:
        return _Buffer(List[Int64](length=count, fill=0))
    if large:
        return _foreign_values[Int64](address, start, count, owner)
    var input = _foreign_values[Int32](address, start, count, owner)
    var offsets = List[Int64](unsafe_uninit_length=count)
    for i in range(count):
        offsets[i] = Int64(input[][i])
    return _Buffer(offsets^)


def _foreign_validity(
    array: ArrowArray, owner: ArcPointer[_ForeignOwner]
) raises -> _Buffer[UInt8]:
    var address = _buffer(array, 0)
    if address == 0 or (array.null_count == 0 and array.offset % 8 == 0):
        return _Buffer(List[UInt8]())
    return _foreign_values[UInt8](
        address,
        Int(array.offset) // 8,
        (Int(array.offset) % 8 + Int(array.length) + 7) // 8,
        owner,
    )


def _borrow_buffer_format(format: String) -> Bool:
    if (
        format == "b"
        or format == "ttn"
        or format.startswith("d:")
        or format == "U"
        or format == "u"
        or format == "Z"
        or format == "z"
        or format == "+L"
        or format == "+l"
        or format == "+s"
        or format == "vu"
        or format == "vz"
    ):
        return True
    if (
        format.startswith("ts") or format.startswith("tD")
    ) and format.byte_length() >= 3:
        return format[byte=2] != "s"
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        # Arrow has no 128-bit integer format to match.
        if not is_wide(D) and format == _numeric_format(D):
            return True
    return False


def _fixed_column[
    T: TrivialRegisterPassable
](
    array: ArrowArray,
    length: Int,
    offset: Int,
    var bits: List[UInt8],
    owner: Optional[ArcPointer[_ForeignOwner]],
) raises -> Column[T]:
    if length < 0 or offset < 0:
        raise Error("Arrow array length and offset must be nonnegative")
    if owner:
        var prefix = offset % 8
        var start = offset - prefix
        var count = prefix + length
        var base = _buffer(array, 1)
        var values = _foreign_values[T](base, start, count, owner.value())
        return Column[T]._from_buffers(
            values, _foreign_validity(array, owner.value()), prefix, length
        )
    return Column[T](values=_import_fixed[T](array, length, offset), bits=bits^)


def import_arrow_series(
    mut array: ArrowArray,
    mut schema: ArrowSchema,
    *,
    copy: Bool = True,
) raises -> Series:
    """Import an exported Arrow array, copying payloads by default.

    copy=False retains compatible value, offset and validity buffers.
    Layout conversions still allocate. The input structs are consumed even
    on errors; borrowed buffers release the producer after their last view.
    """
    try:
        if array.release == 0 or schema.release == 0:
            raise Error("Arrow array or schema was already released")
        var owner = Optional[ArcPointer[_ForeignOwner]]()
        if not copy:
            owner = _retain_array(array)
        var result = _import_child(array, schema, owner)
        _release_imported(array, schema)
        return result^
    except e:
        _release_imported(array, schema)
        raise e^


def import_arrow_series(
    array_address: Int,
    schema_address: Int,
    *,
    copy: Bool = True,
) raises -> Series:
    """Import from structs at raw addresses (from C or Python producers)."""
    return import_arrow_series(
        _at[ArrowArray](array_address)[],
        _at[ArrowSchema](schema_address)[],
        copy=copy,
    )


comptime _ARROW_IMPORT_MIN_CELLS = 2_000_000


def _arrow_import_workers(rows: Int, columns: Int) -> Int:
    # M1 4/8/16-worker sweeps found no copy win; eight workers regressed
    # standalone 10M x 8 imports from 22 to 29 ms. Keep macOS serial until
    # another Mac demonstrates a useful crossover.
    comptime if CompilationTarget.is_macos():
        return 1
    return min(columns, worker_count(rows))


struct _ImportColumnJob(Job):
    # Borrowed pointers; the parent exports outlive every worker, even on error.
    var array: Int
    var schema: Int
    var offset: Int
    var length: Int
    var result: List[Series]
    var owner: Optional[ArcPointer[_ForeignOwner]]

    def __init__(
        out self,
        array: Int,
        schema: Int,
        offset: Int,
        length: Int,
        owner: Optional[ArcPointer[_ForeignOwner]],
    ):
        self.array = array
        self.schema = schema
        self.offset = offset
        self.length = length
        self.result = List[Series]()
        self.owner = owner

    def run(mut self) raises:
        var series = _import_child(
            _at[ArrowArray](self.array)[],
            _at[ArrowSchema](self.schema)[],
            self.owner,
        )
        self.result.append(series.slice(self.offset, self.length))


def import_arrow(
    mut array: ArrowArray,
    mut schema: ArrowSchema,
    *,
    copy: Bool = True,
) raises -> DataFrame:
    """Import an exported Arrow record batch, copying by default.

    copy=False shares compatible buffers and retains their
    producer until the last view is destroyed. Layout conversions allocate.
    Workers share the root owner; input structs are consumed even on errors.
    """
    # One-off pool startup loses for cache-resident narrow batches: 3970X,
    # 250k x 2 Int64 values 0.09 -> 0.42 ms; 1M x 2 and 250k x 8 win.
    # Require two million cells before starting a standalone import pool.
    # Stream readers amortize startup across batches with their own pool.
    var columns = Int(array.n_children)
    var rows = Int(array.length)
    var enough = (
        columns > 0
        and rows >= (_ARROW_IMPORT_MIN_CELLS + columns - 1) // columns
    )
    var pool = Pool(_arrow_import_workers(rows, columns) if enough else 1)
    return _import_arrow_with_pool(array, schema, pool, copy=copy)


def _fill_empty_array(mut array: ArrowArray, schema: ArrowSchema):
    """Make `array` a zero-length array shaped like `schema`: every buffer
    points at zeroed bytes (an offset buffer then reads 0), and children
    and the dictionary follow the schema's."""
    var format = _read_c_string(schema.format)
    var state = _ArrayState()
    state.owned.append(List[UInt8](length=16, fill=0))
    var zero = Int(state.owned[0].unsafe_ptr())
    for _ in range(_required_buffers(format)):
        state.buffers.append(zero)
    for k in range(Int(schema.n_children)):
        var child = _leak(ArrowArray())
        _fill_empty_array(
            _at[ArrowArray](child)[],
            _at[ArrowSchema](_at[Int](schema.children + 8 * k)[])[],
        )
        state.children.append(child)
    if schema.dictionary != 0:
        state.dictionary = _leak(ArrowArray())
        _fill_empty_array(
            _at[ArrowArray](state.dictionary)[],
            _at[ArrowSchema](schema.dictionary)[],
        )
    array.length = 0
    array.null_count = 0
    array.offset = 0
    array.n_buffers = Int64(len(state.buffers))
    array.buffers = Int(state.buffers.unsafe_ptr()) if len(state.buffers) else 0
    array.n_children = Int64(len(state.children))
    array.children = Int(state.children.unsafe_ptr()) if len(
        state.children
    ) else 0
    array.dictionary = state.dictionary
    array.release = _array_release_address()
    array.private_data = _leak(state^)


def from_arrow(
    mut array: ArrowArray, mut schema: ArrowSchema, *, copy: Bool = True
) raises -> DataFrame:
    """Another name for `import_arrow`."""
    return import_arrow(array, schema, copy=copy)


def from_arrow(
    array_address: Int, schema_address: Int, *, copy: Bool = True
) raises -> DataFrame:
    """Another name for `import_arrow` on structs at raw addresses."""
    return import_arrow(array_address, schema_address, copy=copy)


def import_arrow_schema(mut schema: ArrowSchema) raises -> Schema:
    """The Schema an exported struct ArrowSchema (format `+s`) describes,
    read with the same type mapping as import_arrow. The struct is
    consumed, even on errors."""
    if schema.release == 0:
        raise Error("Arrow schema was already released")
    var array = ArrowArray()
    _fill_empty_array(array, schema)
    return import_arrow(array, schema).schema()


def _import_arrow_with_pool(
    mut array: ArrowArray,
    mut schema: ArrowSchema,
    mut pool: Pool,
    *,
    copy: Bool = True,
) raises -> DataFrame:
    try:
        if array.release == 0 or schema.release == 0:
            raise Error("Arrow array or schema was already released")
        var format = _read_c_string(schema.format)
        if format != "+s":
            raise Error(
                "Expected an Arrow struct array ('+s'), got '" + format + "'"
            )
        if array.n_children != schema.n_children:
            raise Error("Arrow array and schema child counts differ")
        if _buffer(array, 0) != 0 and array.null_count != 0:
            raise Error("Arrow struct arrays with null rows are not supported")
        var owner = Optional[ArcPointer[_ForeignOwner]]()
        if not copy:
            owner = _retain_array(array)
        var jobs = List[_ImportColumnJob]()
        for k in range(Int(array.n_children)):
            jobs.append(
                _ImportColumnJob(
                    _at[Int](array.children + 8 * k)[],
                    _at[Int](schema.children + 8 * k)[],
                    Int(array.offset),
                    Int(array.length),
                    owner,
                )
            )
        if worker_count(Int(array.length)) > 1 and len(jobs) > 1:
            pool.run(jobs, claim=True)
        else:
            for i in range(len(jobs)):
                jobs[i].run()
        var columns = List[Series](capacity=len(jobs))
        for i in range(len(jobs)):
            columns.append(jobs[i].result.pop())
        var result = DataFrame(columns^, height=Int(array.length))
        var geo = _metadata_value(schema, "geo")
        if geo != "":
            result = apply_geoparquet_metadata(result, geo)
        _release_imported(array, schema)
        return result^
    except e:
        _release_imported(array, schema)
        raise e^


def import_arrow(
    array_address: Int, schema_address: Int, *, copy: Bool = True
) raises -> DataFrame:
    """Import from structs at raw addresses (from C or Python producers)."""
    return import_arrow(
        _at[ArrowArray](array_address)[],
        _at[ArrowSchema](schema_address)[],
        copy=copy,
    )
