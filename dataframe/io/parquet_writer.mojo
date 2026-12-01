"""Incremental Parquet ownership and atomic local output publication."""
from std.ffi import external_call
from std.memory import Pointer
from std.os import remove
from dataframe.frame import DataFrame
from .arrow import (
    ArrowArray,
    ArrowSchema,
    _c_string,
    _read_c_string,
    _release_imported,
    export_arrow,
)
from .native_library import _Library, _load_library, _raise_backend_error


def _parquet_lists(frame: DataFrame) raises -> DataFrame:
    """The frame as the Parquet backend can write it. Its Arrow 24 writer
    rejects a null list row that spans elements (each such row leaves a gap
    in the elements it visits), and a null fixed-size list row always spans
    its width. So array columns go to Parquet as lists of the same elements
    (they read back as lists), and a null list row that stores elements is
    written as an empty one."""
    var out = frame.copy()
    for k in range(out.width()):
        var column = out._columns[k].copy()
        var dtype = column.dtype()
        if not dtype.is_list_like():
            continue
        if dtype.is_array():
            column = column.with_dtype(dtype.physical())
        if column.null_count() > 0:
            var whole = (
                column.rechunk() if column.is_chunked() else column.copy()
            )
            var lists = whole.list_column()
            var rows = List[Int](capacity=len(lists))
            var spans = False
            for i in range(len(lists)):
                var valid = lists._valid(i)
                spans = spans or (not valid and lists._physical_count(i) > 0)
                rows.append(i if valid else -1)
            if spans:
                column = whole.take_or_null(rows)
        out._columns[k] = column^
    return out^


def _validate_path(path: String) raises:
    if path == "" or "\x00" in path:
        raise Error("output path must be nonempty and contain no NUL bytes")


def _validate_schema(frame: DataFrame) raises:
    for name in frame.columns():
        if "\x00" in name:
            raise Error("output column names must not contain NUL bytes")


def _check_schema(expected: DataFrame, actual: DataFrame) raises:
    if expected.columns() != actual.columns():
        raise Error("output batch column names changed")
    for k in range(expected.width()):
        var expected_type = expected._columns[k].dtype()
        var actual_type = actual._columns[k].dtype()
        # Dictionary labels and code order belong to each batch's data;
        # Arrow's dictionary schema describes only index and value types.
        if expected_type.is_categorical() and actual_type.is_categorical():
            continue
        if expected_type != actual_type:
            raise Error(
                "output batch dtype changed: " + expected._columns[k].name()
            )


struct _AtomicOutput(Movable):
    """Own one exclusive temporary file beside the destination until rename."""

    var destination: String
    var temporary: String
    var pending: Bool

    def __init__(out self, destination: String) raises:
        _validate_path(destination)
        self.destination = destination
        self.temporary = ""
        self.pending = False
        # NamedTemporaryFile currently checks existence before an ordinary
        # open. Keep mkstemp's exclusive creation for atomic publication.
        var pattern = _c_string(destination + ".dataframe-XXXXXX")
        var fd = external_call["mkstemp", Int32](pattern.unsafe_ptr())
        if fd < 0:
            raise Error("cannot create temporary output beside " + destination)
        self.temporary = _read_c_string(Int(pattern.unsafe_ptr()))
        self.pending = True
        var closed = external_call["close", Int32](fd)
        _ = pattern^
        if closed != 0:
            raise Error("cannot close temporary output: " + self.temporary)

    def __deinit__(deinit self):
        if self.pending:
            try:
                remove(self.temporary)
            except:
                pass

    def publish(mut self) raises:
        var source = self.temporary.as_c_string_span()
        var destination = self.destination.as_c_string_span()
        if external_call["rename", Int32](source.ptr(), destination.ptr()) != 0:
            raise Error("cannot replace output: " + self.destination)
        self.pending = False


comptime _Open = def(Int, Int, Int, Int64, Int, Int) thin abi("C") -> Int32
comptime _Write = def(Int, Int, Int, Int) thin abi("C") -> Int32
comptime _Close = def(Int, Int) thin abi("C") -> Int32
comptime _Abort = def(Int) thin abi("C") -> None


def _open_writer(
    entry: Int,
    var path: String,
    var compression: String,
    row_group_size: Int,
    mut schema: ArrowSchema,
    mut handle: Int,
    mut error: Int,
) -> Int32:
    var filename = path.as_c_string_span()
    var codec = compression.as_c_string_span()
    var status = Pointer(to=entry).unsafe_bitcast[_Open]()[](
        Int(filename.ptr()),
        Int(Pointer(to=schema)),
        Int(codec.ptr()),
        Int64(row_group_size),
        Int(Pointer(to=handle)),
        Int(Pointer(to=error)),
    )
    _ = path^
    _ = compression^
    return status


def _write_batch(
    entry: Int,
    handle: Int,
    mut array: ArrowArray,
    mut schema: ArrowSchema,
    mut error: Int,
) -> Int32:
    # This mut boundary makes the consuming C import visible to Mojo's
    # ownership analysis; both release fields can change through raw pointers.
    return Pointer(to=entry).unsafe_bitcast[_Write]()[](
        handle,
        Int(Pointer(to=array)),
        Int(Pointer(to=schema)),
        Int(Pointer(to=error)),
    )


def _close_writer(entry: Int, handle: Int, mut error: Int) -> Int32:
    return Pointer(to=entry).unsafe_bitcast[_Close]()[](
        handle, Int(Pointer(to=error))
    )


struct _ParquetWriter(Movable):
    var library: _Library
    var output: _AtomicOutput
    var handle: Int
    var write: Int
    var close: Int
    var abort: Int
    var schema: DataFrame

    def __init__(
        out self,
        frame: DataFrame,
        path: String,
        compression: String = "zstd",
        row_group_size: Int = 1_000_000,
    ) raises:
        _validate_path(path)
        _validate_schema(frame)
        if compression not in ["zstd", "snappy", "uncompressed"]:
            raise Error(
                "write_parquet: unsupported compression: " + compression
            )
        if row_group_size <= 0:
            raise Error("write_parquet: row_group_size must be positive")
        self.library = _load_library()
        self.handle = 0
        self.write = _Library._symbol(
            self.library.handle, "dfq_parquet_writer_write"
        )
        self.close = _Library._symbol(
            self.library.handle, "dfq_parquet_writer_close"
        )
        self.abort = _Library._symbol(
            self.library.handle, "dfq_parquet_writer_abort"
        )
        var entry = _Library._symbol(
            self.library.handle, "dfq_parquet_writer_open"
        )
        self.schema = frame.clear()
        self.output = _AtomicOutput(path)
        var array = ArrowArray()
        var schema = ArrowSchema()
        export_arrow(_parquet_lists(self.schema), array, schema)
        try:
            var error = 0
            var status = _open_writer(
                entry,
                self.output.temporary,
                compression,
                row_group_size,
                schema,
                self.handle,
                error,
            )
            _release_imported(array, schema)
            if status != 0:
                _raise_backend_error(self.library, error, "write_parquet")
        except caught:
            _release_imported(array, schema)
            raise caught^

    def __deinit__(deinit self):
        if self.handle != 0:
            var entry = self.abort
            Pointer(to=entry).unsafe_bitcast[_Abort]()[](self.handle)

    def append(mut self, frame: DataFrame) raises:
        if self.handle == 0:
            raise Error("Parquet writer is closed")
        _check_schema(self.schema, frame)
        var array = ArrowArray()
        var schema = ArrowSchema()
        export_arrow(_parquet_lists(frame), array, schema)
        try:
            var error = 0
            var entry = self.write
            var status = _write_batch(
                entry,
                self.handle,
                array,
                schema,
                error,
            )
            _release_imported(array, schema)
            if status != 0:
                _raise_backend_error(self.library, error, "write_parquet")
        except caught:
            _release_imported(array, schema)
            raise caught^

    def finish(mut self) raises:
        if self.handle == 0:
            raise Error("Parquet writer is closed")
        var handle = self.handle
        self.handle = 0
        var error = 0
        var entry = self.close
        if _close_writer(entry, handle, error) != 0:
            _raise_backend_error(self.library, error, "write_parquet")
        self.output.publish()
