"""Parquet reading.

`read_parquet` is the public entry point. It is served today by
`_read_with_dfparquet`, which loads `libdfparquet` (Arrow C++'s Parquet
reader built with nothing else, behind a small C ABI; see
`native/dfparquet/`) and brings the result in through the Arrow C Data
Interface importer this package already has. The backend's whole contract
is "a path, column names and row groups in, a DataFrame out" plus a
statistics frame per file, so a Mojo-native reader replaces the two
`_..._with_dfparquet` functions and nothing above them changes.

Column types the importer cannot hold are coerced by the reader: dictionary
columns are decoded to their value type, float16 widens to float32, and
string views become strings. A timestamp keeps its time zone. Lists and
structs map recursively;
decimal columns map to decimal and binary columns to binary.

The backend exports an Arrow C stream with one batch per selected row group.
Each batch is imported and released before decoding the next, and the result
retains those buffers as Series chunks. Eager reading still stores the whole
output; temporary Arrow buffers are bounded by a row group instead of a file.

Row-group pruning: `parquet_row_group_statistics` returns one row per row
group with each column's minimum, maximum and null count from the footer,
and `_pruned_row_groups` turns a filter on constant bounds (`col > lit`,
combined with `&` and `|`) into the row groups that can contain a match.
The lazy `scan_parquet` uses both, so a filter decodes only those groups.
A null bound means unknown and never prunes.

The library is looked for in this order:

1. `DATAFRAME_PARQUET_LIBRARY`, a full path to the shared library.
2. `$CONDA_PREFIX/lib/libdfparquet.so` (`.dylib` on macOS).
3. `build/dfparquet/libdfparquet.so` under the working directory, which is
   where `pixi run -e native build-dfparquet` puts it.

Nothing is linked at build time, so a program that never reads Parquet
never needs the library. Once opened it stays open for the process: the
exported batch's release callback lives in the library, and Arrow's thread
pool would otherwise be torn down and rebuilt on every read. The standard
library loads and resolves symbols through `OwnedDLHandle`; its owner is
retained for process lifetime so exported callbacks remain callable.
"""
from .file_sources import has_pattern, resolve_paths
from .dataset_options import DatasetOptions, DatasetSpec
from .native_library import (
    PARQUET_LIBRARY_ENV,
    _Library,
    _load_library,
    _raise_backend_error,
    parquet_library_candidates,
)
from dataframe.storage.buffer import _Buffer
from dataframe.storage.field_metadata import _without_keys
from std.collections import Dict, Optional
from std.math import isnan
from std.ffi import external_call
from std.memory import ArcPointer, Pointer

from ..parallel import Job, Pool, run_jobs
from .arrow import (
    ArrowArray,
    ArrowSchema,
    _read_c_string,
    import_arrow,
    _import_arrow_with_pool,
    _arrow_import_workers,
    export_arrow,
    _release_imported,
    _set_metadata,
    ENUM_VALUES_KEY,
)
from ..expr import (
    AND,
    COL,
    EQ,
    GE,
    GT,
    LE,
    LIT_FLOAT,
    LIT_INT,
    LIT_STRING,
    LT,
    OR,
    Expr,
    Node,
    col,
)
from ..frame import DataFrame, concat, _concat_exact
from dataframe.geo.metadata import geoparquet_metadata
from ..categorical import decode_contiguous
from dataframe.storage.column import Column
from ..dtype import CategoricalDictionary, DataType
from ..series import Series
from ..schema import Schema
from dataframe.storage.string import StringCodes, StringColumn

# int dfq_read_parquet_stream(path, threads, columns, n_columns,
#     row_groups, n_row_groups, out_stream, error_out)
comptime _ReadFn = def(Int, Int32, Int, Int32, Int, Int32, Int, Int) thin abi(
    "C"
) -> Int32
comptime _StreamGet = def(Int, Int) thin abi("C") -> Int32
comptime _StreamError = def(Int) thin abi("C") -> Int
comptime _StreamRelease = def(Int) thin abi("C") -> None


struct _ArrowArrayStream(Movable):
    """Arrow C Stream ABI; callbacks and producer state remain stream-owned."""

    var get_schema: Int
    var get_next: Int
    var get_last_error: Int
    var release: Int
    var private_data: Int

    def __init__(out self):
        self.get_schema = 0
        self.get_next = 0
        self.get_last_error = 0
        self.release = 0
        self.private_data = 0


def _release_stream(mut stream: _ArrowArrayStream):
    if stream.release != 0:
        var callback = stream.release
        Pointer(to=callback).unsafe_bitcast[_StreamRelease]()[](
            Int(Pointer(to=stream))
        )


def _stream_error(mut stream: _ArrowArrayStream) raises:
    var callback = stream.get_last_error
    var message = _read_c_string(
        Pointer(to=callback).unsafe_bitcast[_StreamError]()[](
            Int(Pointer(to=stream))
        )
    )
    raise Error("read_parquet stream: " + message)


# int dfq_row_group_statistics(const char *path, struct ArrowArray *out,
#     struct ArrowSchema *out_schema, char **error_out)
comptime _StatisticsFn = def(Int, Int, Int, Int) thin abi("C") -> Int32
# const char *dfq_arrow_version(void)
comptime _VersionFn = def() thin abi("C") -> Int


def write_parquet(
    frame: DataFrame,
    path: String,
    *,
    compression: String = "zstd",
    row_group_size: Int = 1_000_000,
    partition_by: List[String] = List[String](),
) raises:
    """Write a local Parquet file, replacing it if it exists.

    Compression is zstd (default), snappy or uncompressed. Row groups contain
    at most row_group_size rows. Arrow schema metadata preserves logical
    types, including duration units and nested fields. Requires libdfparquet.
    """
    from .partitioned_parquet import write_partitioned_parquet

    if len(partition_by):
        write_partitioned_parquet(
            frame,
            path,
            partition_by=partition_by,
            compression=compression,
            row_group_size=row_group_size,
        )
        return
    _write_parquet(frame, path, compression, row_group_size, "")


def write_geoparquet(
    frame: DataFrame,
    path: String,
    *,
    primary_column: String = "",
    compression: String = "zstd",
    row_group_size: Int = 1_000_000,
) raises:
    """Write GeoParquet 1.1 WKB with CRS and edge metadata.

    Defaults to the first geometry column as primary. CRS must be PROJJSON,
    OGC:CRS84, or unknown. File bounds are omitted rather than made stale.
    """
    var metadata = geoparquet_metadata(frame, primary_column)
    _write_parquet(frame, path, compression, row_group_size, metadata)


def _write_parquet(
    frame: DataFrame,
    path: String,
    compression: String,
    row_group_size: Int,
    geo: String,
) raises:
    if (
        compression != "zstd"
        and compression != "snappy"
        and compression != "uncompressed"
    ):
        raise Error("write_parquet: unsupported compression: " + compression)
    if row_group_size <= 0:
        raise Error("write_parquet: row_group_size must be positive")
    var library = _load_library()
    # Resolve only for writes, so existing reader-only libraries keep working.
    var writer = _Library._symbol(library.handle, "dfq_write_parquet")
    var array = ArrowArray()
    var schema = ArrowSchema()
    export_arrow(frame, array, schema)
    try:
        if geo != "":
            _set_metadata(schema, ["geo"], [geo])
        var error = 0
        var status = _call_writer(
            writer, path, compression, row_group_size, array, schema, error
        )
        if status != 0:
            _raise_backend_error(library, error, "write_parquet")
        _release_imported(array, schema)
    except e:
        _release_imported(array, schema)
        raise e^


comptime _WriteFn = def(Int, Int, Int, Int, Int64, Int) thin abi("C") -> Int32


def _call_writer(
    writer: Int,
    var path: String,
    var compression: String,
    row_group_size: Int,
    mut array: ArrowArray,
    mut schema: ArrowSchema,
    mut error: Int,
) -> Int32:
    var c_path = path.as_c_string_span()
    var c_compression = compression.as_c_string_span()
    var status = Pointer(to=writer).unsafe_bitcast[_WriteFn]()[](
        Int(c_path.ptr()),
        Int(Pointer(to=array)),
        Int(Pointer(to=schema)),
        Int(c_compression.ptr()),
        Int64(row_group_size),
        Int(Pointer(to=error)),
    )
    _ = path^
    _ = compression^
    return status


def read_parquet(
    source: String,
    *,
    columns: List[String] = List[String](),
    row_groups: Optional[List[Int]] = None,
    use_threads: Bool = True,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Schema = Schema(),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> DataFrame:
    """Read a local Parquet file into a DataFrame.

    `columns` selects fields by name, in the order given; the default reads
    every column. `row_groups` selects row groups by index, in the requested order;
    the default reads them all, and an empty list reads none and returns the
    schema with no rows. Column types map as the Arrow importer maps them:
    integer and float widths are kept, `date32` becomes Date, timestamps
    keep their unit and time zone, and
    strings, booleans and nulls carry over. Dictionary columns arrive as
    plain strings and float16 as float32. A string column the file stores
    dictionary-encoded in every selected row group is still a String
    column, but keeps the dictionary codes beside the strings, and grouping
    by it compares the codes instead of the strings. Lists and structs map recursively;
    decimals and binary map to their own types.

    Selected row groups are decoded one at a time and kept as column chunks.
    The eager result holds all selected rows, while temporary decode buffers
    are bounded by one row group. Rebuild libdfparquet if an older library
    reports that the stream entry point is missing.

    Raises when the file cannot be read, a requested column or row group is
    missing, or the reader library is not installed (see the module notes
    for where it is looked for).
    """
    var options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    from .dataset_scan import read_dataset

    if options.active():
        for i in range(len(columns)):
            if columns[i] == "":
                raise Error("read_parquet: column names must not be empty")
            for j in range(i):
                if columns[j] == columns[i]:
                    raise Error(
                        "read_parquet: column requested twice: " + columns[i]
                    )
        var selected = Optional[List[String]]()
        if len(columns):
            selected = columns.copy()
        return (
            read_dataset(
                DatasetSpec([source], options),
                True,
                columns=selected,
                row_groups=row_groups,
                use_threads=use_threads,
            )
            ._with_statistics()
            ._with_storage_statistics()
        )

    if glob and has_pattern(source):
        return read_parquet(
            [source],
            columns=columns,
            row_groups=row_groups,
            use_threads=use_threads,
            glob=True,
        )
    if source == "":
        raise Error("read_parquet requires a path")
    for i in range(len(columns)):
        if columns[i] == "":
            raise Error("read_parquet: column names must not be empty")
        for j in range(i):
            if columns[j] == columns[i]:
                raise Error(
                    "read_parquet: column requested twice: " + columns[i]
                )
    var groups = List[Int32]()
    var group_count = -1
    if row_groups:
        group_count = len(row_groups.value())
        for g in row_groups.value():
            if g < 0:
                raise Error("read_parquet: row group indices must be >= 0")
            groups.append(Int32(g))
    return (
        _read_with_dfparquet(source, columns, groups, group_count, use_threads)
        ._with_statistics()
        ._with_storage_statistics()
    )


def parquet_row_group_statistics(path: String) raises -> DataFrame:
    """One row per row group of `path`, without decoding any data.

    Columns: `row_group`, `rows`, then `min:<name>`, `max:<name>` (in the
    column's type; null when the footer has no bound or a text bound is not
    exact) and `nulls:<name>` for every column of a flat schema.
    """
    if path == "":
        raise Error("parquet_row_group_statistics requires a path")
    return _statistics_with_dfparquet(path)


def parquet_backend_version() raises -> String:
    """The reader library's Arrow version, for diagnostics."""
    var library = _load_library()
    return _read_c_string(
        Pointer(to=library.version).unsafe_bitcast[_VersionFn]()[]()
    )


# --- row-group pruning ---------------------------------------------------


def _pruned_row_groups(
    statistics: DataFrame, predicate: Expr
) raises -> Optional[List[Int]]:
    """Row groups that may hold a row passing `predicate`, or None when the
    predicate gives no usable bound and every group must be read.

    Handles `col <op> lit` and `lit <op> col` for <, <=, >, >=, == on
    numbers and strings, joined with `&` and `|`. Anything else, including a
    column without statistics, keeps every group. The bounds are compared
    with the package's own expressions on the statistics frame, so type
    rules match the filter's.
    """
    var mask = _bounds_mask(
        statistics, predicate._nodes, len(predicate._nodes) - 1
    )
    if not mask:
        return None
    var groups = List[Int]()
    for g in range(len(mask.value())):
        if mask.value()[g]:
            groups.append(Int(statistics.column("row_group").get(g).int32()))
    if len(groups) == statistics.height():
        return None
    return groups^


def _bounds_mask(
    statistics: DataFrame, nodes: List[Node], index: Int
) raises -> Optional[List[Bool]]:
    ref node = nodes[index]
    if node.op == AND or node.op == OR:
        var left = _bounds_mask(statistics, nodes, node.left)
        var right = _bounds_mask(statistics, nodes, node.right)
        if node.op == AND:
            # A group survives an AND only if it survives both sides; a
            # side without bounds constrains nothing.
            if not left:
                return right^
            if not right:
                return left^
            var out = List[Bool](capacity=len(left.value()))
            for g in range(len(left.value())):
                out.append(left.value()[g] and right.value()[g])
            return out^
        if not left or not right:
            return None
        var out = List[Bool](capacity=len(left.value()))
        for g in range(len(left.value())):
            out.append(left.value()[g] or right.value()[g])
        return out^
    if not (
        node.op == GT
        or node.op == GE
        or node.op == LT
        or node.op == LE
        or node.op == EQ
    ):
        return None
    ref left = nodes[node.left]
    ref right = nodes[node.right]
    var op = node.op
    var name: String
    var literal: Node
    if left.op == COL and _is_literal(right):
        name = left.text
        literal = right.copy()
    elif right.op == COL and _is_literal(left):
        # lit < col is col > lit, and so on.
        name = right.text
        literal = left.copy()
        if op == GT:
            op = LT
        elif op == GE:
            op = LE
        elif op == LT:
            op = GT
        elif op == LE:
            op = GE
    else:
        return None
    # Float bounds leave NaN out, and NaN is above every number: a group
    # may hold NaN rows above its max, so `>`, `>=` and a comparison with
    # a NaN constant rule no group out.
    var bounded = "max:" + name
    if bounded in statistics.columns():
        if statistics.column(bounded).dtype().is_float() and (
            op == GT
            or op == GE
            or (literal.op == LIT_FLOAT and isnan(literal.floating))
        ):
            return None
    var value = Expr([literal.copy()], "literal")
    var low = col("min:" + name)
    var high = col("max:" + name)
    # An unknown bound (null) must keep the group.
    var keep: Expr
    if op == GT:
        keep = (high > value) | high.is_null()
    elif op == GE:
        keep = (high >= value) | high.is_null()
    elif op == LT:
        keep = (low < value) | low.is_null()
    elif op == LE:
        keep = (low <= value) | low.is_null()
    else:
        keep = ((low <= value) | low.is_null()) & (
            (high >= value) | high.is_null()
        )
    try:
        var flags = statistics.select(keep.alias("keep")).column("keep")
        var out = List[Bool](capacity=len(flags))
        for g in range(len(flags)):
            var cell = flags.get(g)
            out.append(True if cell.is_null() else cell.bool())
        return out^
    except:
        # No statistics for this column, or a type the comparison rejects:
        # the filter itself will report a real type error when it runs.
        return None


def _is_literal(node: Node) -> Bool:
    return node.op == LIT_INT or node.op == LIT_FLOAT or node.op == LIT_STRING


# --- the dfparquet backend -----------------------------------------------


def _read_with_dfparquet(
    path: String,
    columns: List[String],
    row_groups: List[Int32],
    group_count: Int,
    use_threads: Bool,
) raises -> DataFrame:
    """Consume one row group at a time and retain imported buffers as chunks.

    Foreign memory is released after each import. The eager result still
    owns the entire output, but Arrow decoding buffers are row-group bounded.
    """
    var stream = _open_parquet_stream(
        path, columns, row_groups, group_count, use_threads
    )
    return _collect_stream(stream, True)


def _open_parquet_stream(
    path: String,
    columns: List[String],
    row_groups: List[Int32],
    group_count: Int,
    use_threads: Bool,
    *,
    local_dictionaries: Bool = False,
) raises -> _ArrowArrayStream:
    """Open the projected row groups, retaining source dictionary codes when available."""
    var library = _load_library()
    var stream = _ArrowArrayStream()
    var error = 0
    var status = Int32(2)
    # An older bridge can still serve a bounded lazy scan through its plain reader.
    var dict_entry = (
        library.read_dict_local if local_dictionaries else library.read_dict
    )
    if dict_entry != 0:
        status = _call_reader(
            dict_entry,
            path,
            columns,
            row_groups,
            group_count,
            use_threads,
            stream,
            error,
        )
    if status == 2:
        # The dictionary reader opened no stream for this projection.
        status = _call_reader(
            library.read,
            path,
            columns,
            row_groups,
            group_count,
            use_threads,
            stream,
            error,
        )
    if status != 0:
        _release_stream(stream)
        _raise_backend_error(library, error, "read_parquet")
    return stream^


# Borrow output structs across foreign calls: raw integer addresses alone do
# not communicate their mutation/lifetime to Mojo's optimizer.
def _stream_next(mut stream: _ArrowArrayStream, mut array: ArrowArray) -> Int32:
    var callback = stream.get_next
    return Pointer(to=callback).unsafe_bitcast[_StreamGet]()[](
        Int(Pointer(to=stream)), Int(Pointer(to=array))
    )


def _stream_schema(
    mut stream: _ArrowArrayStream, mut schema: ArrowSchema
) -> Int32:
    var callback = stream.get_schema
    return Pointer(to=callback).unsafe_bitcast[_StreamGet]()[](
        Int(Pointer(to=stream)), Int(Pointer(to=schema))
    )


def _collect_stream(
    mut stream: _ArrowArrayStream, codes: Bool = False
) raises -> DataFrame:
    """Import arrays and release the stream on EOF and every error path.
    With `codes`, categorical batches (dfq_read_parquet_stream_dict) become
    strings that keep their codes (`_strings_with_codes`)."""
    var frames = List[DataFrame]()
    var pool = Pool(1)
    var initialized = False
    try:
        while True:
            var array = ArrowArray()
            var schema = ArrowSchema()
            try:
                var status = _stream_next(stream, array)
                if status != 0:
                    _stream_error(stream)
                if array.release == 0:
                    break
                # Each schema export has its own release. import_arrow consumes
                # both exports, including when a column type is unsupported.
                status = _stream_schema(stream, schema)
                if status != 0:
                    _stream_error(stream)
                if not initialized:
                    pool = Pool(
                        _arrow_import_workers(
                            Int(array.length), Int(array.n_children)
                        )
                    )
                    initialized = True
                frames.append(_import_arrow_with_pool(array, schema, pool))
            except e:
                _release_imported(array, schema)
                raise e^
        if codes:
            frames = _strings_with_codes(frames^)
        # The backend emits a schema-bearing empty batch for empty inputs.
        var result = _narrow_decimals(concat(frames))
        _release_stream(stream)
        return result^
    except e:
        _release_stream(stream)
        raise e^


def _unfixed(dtype: DataType) raises -> DataType:
    """An enum's dictionary, in the same order, as a plain categorical: a
    file's column reads as String whether Arrow called it ordered or not."""
    if not dtype.is_enum():
        return dtype
    ref held = dtype.dictionary()[]
    return DataType.categorical(
        CategoricalDictionary(held.bytes, held.offsets), distinct=True
    )


def _decode_coded_strings(
    source: Series, enum_or_dictionary: DataType
) raises -> Series:
    """Decode public String values and retain the codes and their exact domain."""
    var chunk = source.rechunk() if source.is_chunked() else source.copy()
    var dictionary = _unfixed(enum_or_dictionary)
    if chunk.dtype().is_enum():
        # Same order, so the codes keep their meaning as UInt32.
        chunk = (
            chunk.with_dtype(chunk.dtype().code_type())
            .cast(DataType.UINT32)
            .with_dtype(_unfixed(chunk.dtype()))
        )
    ref coded = chunk._data[Column[UInt32]]
    var shared = coded._data.copy()
    if coded._offset != 0 or len(coded._data[]) != len(coded):
        var copied = List[UInt32](capacity=len(coded))
        for i in range(len(coded)):
            copied.append(coded._get(i))
        shared = _Buffer(copied^)
    var strings = decode_contiguous(chunk.with_dtype(dictionary))
    if strings.is_chunked():
        strings = strings.rechunk()
    strings._data[StringColumn]._codes = ArcPointer(
        StringCodes(shared, dictionary)
    )
    # The enum's category list does not describe a String column.
    strings._field_metadata = _without_keys(
        source._field_metadata, [String(ENUM_VALUES_KEY)]
    )
    return strings^


struct _CodedStringsJob(Job):
    """Decode one chunk of a dictionary column into strings carrying its
    codes, under the column's final dictionary."""

    var chunk: Series
    var final: DataType
    var result: Series

    def __init__(out self, var chunk: Series, final: DataType):
        self.chunk = chunk^
        self.final = final
        self.result = Series("", Column[UInt32](List[UInt32]()))

    def run(mut self) raises:
        self.result = _decode_coded_strings(self.chunk, self.final)


def _strings_with_codes(var frames: List[DataFrame]) raises -> List[DataFrame]:
    """Each categorical column of a dictionary stream as strings carrying
    their codes, chunks decoded in parallel. A column's codes index one
    running dictionary that only grows, so the last batch's dictionary
    holds every earlier code's value and is the one all batches share."""
    if len(frames) == 0:
        return frames^
    var last = len(frames) - 1
    var jobs = List[_CodedStringsJob]()
    var places = List[Tuple[Int, Int]]()
    for c in range(frames[last].width()):
        var final = frames[last]._columns[c].dtype()
        if not final.is_categorical():
            continue
        for f in range(len(frames)):
            jobs.append(_CodedStringsJob(frames[f]._columns[c].copy(), final))
            places.append((f, c))
    run_jobs(jobs)
    for k in range(len(jobs)):
        frames[places[k][0]]._columns[places[k][1]] = jobs[k].result.copy()
    return frames^


def _statistics_with_dfparquet(path: String) raises -> DataFrame:
    var library = _load_library()
    var array = ArrowArray()
    var schema = ArrowSchema()
    var error = 0
    var status = _call_statistics(library, path, array, schema, error)
    if status != 0:
        _raise_backend_error(library, error, "parquet_row_group_statistics")
    return import_arrow(array, schema)


# Native readers resolve paths and selected names during the call. Borrow
# their NUL-terminated storage from local String owners, letting the stdlib
# reuse or terminate their COW storage. Keep owners through the native call.
# Arrow schema strings retain separate owners.


def _call_reader(
    var entry: Int,
    var path: String,
    columns: List[String],
    row_groups: List[Int32],
    group_count: Int,
    use_threads: Bool,
    mut stream: _ArrowArrayStream,
    mut error: Int,
) raises -> Int32:
    var column_pointers = List[Int](capacity=len(columns))
    var names = columns.copy()
    for i in range(len(names)):
        column_pointers.append(Int(names[i].as_c_string_span().ptr()))
    var columns_address = (
        Int(column_pointers.unsafe_ptr()) if len(column_pointers) > 0 else 0
    )
    var groups_address = (
        Int(row_groups.unsafe_ptr()) if len(row_groups) > 0 else 0
    )
    var status = Pointer(to=entry).unsafe_bitcast[_ReadFn]()[](
        Int(path.as_c_string_span().ptr()),
        Int32(1) if use_threads else Int32(0),
        columns_address,
        Int32(len(column_pointers)),
        groups_address,
        Int32(group_count),
        Int(Pointer(to=stream)),
        Int(Pointer(to=error)),
    )

    _ = column_pointers^
    _ = path^
    _ = names^
    return status


def _call_statistics(
    library: _Library,
    var path: String,
    mut array: ArrowArray,
    mut schema: ArrowSchema,
    mut error: Int,
) raises -> Int32:
    var status = Pointer(to=library.statistics).unsafe_bitcast[
        _StatisticsFn
    ]()[](
        Int(path.as_c_string_span().ptr()),
        Int(Pointer(to=array)),
        Int(Pointer(to=schema)),
        Int(Pointer(to=error)),
    )

    _ = path^
    return status


struct _ParquetBatches(Movable):
    """Own a native stream, including cleanup on early stop and exceptions."""

    var stream: _ArrowArrayStream
    var pending: Optional[DataFrame]
    var offset: Int
    var size: Int
    var pool: Pool
    var pool_ready: Bool

    def __init__(
        out self,
        path: String,
        columns: List[String],
        groups: Optional[List[Int]],
        size: Int,
    ) raises:
        var selected = List[Int32]()
        if groups:
            for group in groups.value():
                selected.append(Int32(group))
        self.stream = _open_parquet_stream(
            path,
            columns,
            selected,
            len(selected) if groups else -1,
            True,
            local_dictionaries=True,
        )
        self.pending = None
        self.offset = 0
        self.size = size
        self.pool = Pool(1)
        self.pool_ready = False

    def __init__(out self, var stream: _ArrowArrayStream, size: Int):
        self.stream = stream^
        self.pending = None
        self.offset = 0
        self.size = size
        self.pool = Pool(1)
        self.pool_ready = False

    def __deinit__(deinit self):
        _release_stream(self.stream)

    def next(mut self) raises -> Optional[DataFrame]:
        if self.pending and self.offset < self.pending.value().height():
            var batch = self.pending.value().slice(self.offset, self.size)
            self.offset += batch.height()
            return batch^
        self.pending = None
        if self.stream.release == 0:
            return None
        var array = ArrowArray()
        var schema = ArrowSchema()
        try:
            if _stream_next(self.stream, array) != 0:
                _stream_error(self.stream)
            if array.release == 0:
                _release_stream(self.stream)
                return None
            if _stream_schema(self.stream, schema) != 0:
                _stream_error(self.stream)
            if not self.pool_ready:
                self.pool = Pool(
                    _arrow_import_workers(
                        Int(array.length), Int(array.n_children)
                    )
                )
                self.pool_ready = True
            # Decimals at the width read_parquet gives them, so batches
            # and the eager reader agree on every column's type.
            var frame = _import_arrow_with_pool(array, schema, self.pool)
            for c in range(frame.width()):
                ref column = frame._columns[c]
                if column.dtype().is_categorical():
                    # Keep this row group’s dictionary with its codes when slicing.
                    column = _decode_coded_strings(column, column.dtype())
            self.pending = _narrow_decimals(frame, parallel=False)
            var batch = self.pending.value().slice(0, self.size)
            self.offset = batch.height()
            return batch^
        except e:
            _release_imported(array, schema)
            _release_stream(self.stream)
            raise e^


struct _NarrowDecimalJob(Job):
    """One chunk of a decimal128 column rewritten at the smallest width
    that holds its declared precision: decimal32 up to 9 digits,
    decimal64 up to 18."""

    var source: Series
    var result: Series

    def __init__(out self, source: Series):
        self.source = source.copy()
        self.result = source.copy()

    def run(mut self) raises:
        ref column = self.source._data[Column[Int128]]
        var n = len(column)
        var source = column._ptr()
        var dtype = self.source.dtype()
        if dtype.precision() <= 9:
            var narrow = List[Int32](unsafe_uninit_length=n)
            var out32 = narrow.unsafe_ptr()
            for i in range(n):
                out32[unsafe_offset=i] = Int32(source[unsafe_offset=i])
            self.result = Series(
                self.source.name(),
                Column[Int32](values=narrow^, bits=column._bits[].copy()),
            ).with_dtype(DataType.decimal(dtype.precision(), dtype.scale(), 32))
            self.result._field_metadata = self.source._field_metadata
            return
        var values = List[Int64](unsafe_uninit_length=n)
        var out = values.unsafe_ptr()
        for i in range(n):
            out[unsafe_offset=i] = Int64(source[unsafe_offset=i])
        self.result = Series(
            self.source.name(),
            Column[Int64](values=values^, bits=column._bits[].copy()),
        ).with_dtype(DataType.decimal(dtype.precision(), dtype.scale(), 64))
        self.result._field_metadata = self.source._field_metadata


def _narrow_decimals(
    frame: DataFrame, *, parallel: Bool = True
) raises -> DataFrame:
    """Decimal columns at the smallest width that holds their declared
    precision (decimal32 up to 9 digits, decimal64 up to 18), as the
    Arrow C++ reader's smallest-decimal option loads them (#472): the
    Arrow C interface carries a Parquet DECIMAL(p, s) as decimal128
    whatever its precision, and at 128 bits every kernel takes its
    slower per-row path, while at 64 bits the typed compare and arithmetic
    kernels apply because precision of at most 18 digits fits in a signed
    64-bit integer.
    One chunk a job; with `parallel=False` the jobs run on the calling
    thread (a batch reader may itself run on a worker)."""
    var jobs = List[_NarrowDecimalJob]()
    var at = List[Int]()
    var chunk_of = List[Int]()
    for c in range(frame.width()):
        ref column = frame._columns[c]
        var dtype = column.dtype()
        if (
            not dtype.is_decimal()
            or dtype.decimal_width() != 128
            or dtype.precision() > 18
        ):
            continue
        var chunks = column.chunks()
        for k in range(len(chunks)):
            if chunks[k]._data.isa[Column[Int128]]():
                jobs.append(_NarrowDecimalJob(chunks[k]))
                at.append(c)
                chunk_of.append(k)
    if len(jobs) == 0:
        return frame.copy()
    if len(jobs) == 1 or not parallel:
        for k in range(len(jobs)):
            jobs[k].run()
    else:
        run_jobs(jobs)
    var columns = frame._columns.copy()
    var j = 0
    while j < len(jobs):
        var c = at[j]
        var pieces = List[Series]()
        while j < len(jobs) and at[j] == c:
            pieces.append(jobs[j].result.copy())
            j += 1
        columns[c] = pieces[0].copy() if len(
            pieces
        ) == 1 else Series._from_chunks(pieces)
    return DataFrame(columns^, height=frame.height())


def read_parquet(
    source: List[String],
    *,
    columns: List[String] = List[String](),
    row_groups: Optional[List[Int]] = None,
    use_threads: Bool = True,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Schema = Schema(),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> DataFrame:
    """Read sorted local file sources, expanding glob patterns by default.

    Strict concatenation requires matching output names, order and dtypes.
    Repeated sources retain repeated rows. Use glob=False for literal paths.
    """
    var options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    from .dataset_scan import read_dataset

    if options.active():
        for i in range(len(columns)):
            if columns[i] == "":
                raise Error("read_parquet: column names must not be empty")
            for j in range(i):
                if columns[j] == columns[i]:
                    raise Error(
                        "read_parquet: column requested twice: " + columns[i]
                    )
        var selected = Optional[List[String]]()
        if len(columns):
            selected = columns.copy()
        return (
            read_dataset(
                DatasetSpec(source, options),
                True,
                columns=selected,
                row_groups=row_groups,
                use_threads=use_threads,
            )
            ._with_statistics()
            ._with_storage_statistics()
        )

    var files = resolve_paths(source, glob)
    var frames = List[DataFrame](capacity=len(files))
    for path in files:
        var frame = read_parquet(
            path,
            columns=columns,
            row_groups=row_groups,
            use_threads=use_threads,
            glob=False,
        )
        frames.append(frame^)
    return _concat_exact(frames)._with_statistics()._with_storage_statistics()
