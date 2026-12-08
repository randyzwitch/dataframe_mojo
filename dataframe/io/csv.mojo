"""CSV reading and writing for native Mojo dataframes.

All public read_csv overloads use the same range-splitting scanner and
typed column builders.
"""
from .file_sources import has_pattern, resolve_paths
from std.collections import Dict, Optional
from .dataset_options import DatasetOptions, DatasetSpec
from .csv_types import CsvField, CsvSchema, CsvOptions, _CsvScanOptions
from .csv_reader import (
    read_csv_explicit,
    read_csv_inferred,
    read_csv_buffer_explicit,
    read_csv_buffer_inferred,
)
from .csv_input import CsvBuffer
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.storage.string import StringColumn
from ..dtype import DataType, NUMERIC_DTYPES
from ..categorical import decode
from ..frame import DataFrame, concat, _concat_exact
from ..series import Series
from dataframe.time.temporal import format_in, zone_of
from dataframe.time.timezone import TimeZone
from ..decimal import format_decimal


def read_csv(
    source: String,
    schema: CsvSchema,
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Dict[String, String] = Dict[String, String](),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> DataFrame:
    """Read CSV through the range-splitting scanner and typed builders.

    Schema names label columns positionally. Null and conversion behavior
    is controlled by the options; CsvField.nullable is metadata, not a
    parsing guard.
    buffer_size remains a positive compatibility argument; mapped reads use
    the pipeline's row-aligned chunk sizing. See docs/dev/csv.md.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        return _read_dataset_csv(
            [source],
            Optional(schema.copy()),
            dataset_options,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            infer_schema_length=100,
            schema_overrides=Dict[String, String](),
            try_parse_dates=False,
        )

    if glob and has_pattern(source):
        return read_csv(
            [source],
            schema,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            glob=True,
        )
    var table = read_csv_explicit(
        source,
        schema,
        has_header=has_header,
        separator=separator,
        quote_char=quote_char,
        comment_prefix=comment_prefix,
        skip_rows=skip_rows,
        n_rows=n_rows,
        columns=columns,
        null_values=null_values,
        ignore_errors=ignore_errors,
        truncate_ragged_lines=truncate_ragged_lines,
        encoding=encoding,
        buffer_size=buffer_size,
    )
    return table^._with_statistics()._with_storage_statistics()


def read_csv(
    source: String,
    schema: List[Tuple[String, DataType]],
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Dict[String, String] = Dict[String, String](),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> DataFrame:
    """Read CSV with ordered (name, dtype) pairs as a concise schema.

    Fields default to nullable=True and ISO temporal parsing, exactly as
    CsvField(name, dtype). Use CsvSchema for per-field configuration.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        return _read_dataset_csv(
            [source],
            Optional(_dataset_csv_schema(schema)),
            dataset_options,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            infer_schema_length=100,
            schema_overrides=Dict[String, String](),
            try_parse_dates=False,
        )

    if glob and has_pattern(source):
        return read_csv(
            [source],
            schema,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            glob=True,
        )
    var fields = List[CsvField](capacity=len(schema))
    for field in schema:
        fields.append(CsvField(field[0], field[1]))
    var explicit = CsvSchema(fields^)
    return read_csv(
        source,
        explicit,
        has_header=has_header,
        separator=separator,
        quote_char=quote_char,
        comment_prefix=comment_prefix,
        skip_rows=skip_rows,
        n_rows=n_rows,
        columns=columns,
        null_values=null_values,
        ignore_errors=ignore_errors,
        truncate_ragged_lines=truncate_ragged_lines,
        encoding=encoding,
        buffer_size=buffer_size,
        glob=glob,
    )


def read_csv(
    source: String,
    *,
    infer_schema_length: Int = 100,
    schema_overrides: Dict[String, String] = Dict[String, String](),
    try_parse_dates: Bool = False,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Dict[String, String] = Dict[String, String](),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> DataFrame:
    """Infer a CSV schema and decode it through the single CSV pipeline.

    Sample 100 rows by default; -1 scans all rows for inference. Temporal
    inference is enabled by try_parse_dates. schema_overrides sets explicit
    output dtypes. See docs/dev/csv.md for the inference rules.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        return _read_dataset_csv(
            [source],
            Optional[CsvSchema](),
            dataset_options,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            infer_schema_length=infer_schema_length,
            schema_overrides=schema_overrides,
            try_parse_dates=try_parse_dates,
        )

    if glob and has_pattern(source):
        return read_csv(
            [source],
            infer_schema_length=infer_schema_length,
            schema_overrides=schema_overrides,
            try_parse_dates=try_parse_dates,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            glob=True,
        )
    var table = read_csv_inferred(
        source,
        infer_schema_length=infer_schema_length,
        schema_overrides=schema_overrides,
        try_parse_dates=try_parse_dates,
        has_header=has_header,
        separator=separator,
        quote_char=quote_char,
        comment_prefix=comment_prefix,
        skip_rows=skip_rows,
        n_rows=n_rows,
        columns=columns,
        null_values=null_values,
        ignore_errors=ignore_errors,
        truncate_ragged_lines=truncate_ragged_lines,
        encoding=encoding,
        buffer_size=buffer_size,
    )
    return table^._with_statistics()._with_storage_statistics()


def read_csv(
    source: CsvBuffer,
    schema: CsvSchema,
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
) raises -> DataFrame:
    """Read an in-memory CSV through the file reader's typed builders.

    Schema names label columns positionally. Null and conversion behavior
    is controlled by the options; CsvField.nullable is metadata, not a
    parsing guard.
    The source is decoded synchronously. buffer_size remains a validated
    compatibility argument. See docs/dev/csv.md.
    """
    var table = read_csv_buffer_explicit(
        source,
        schema,
        has_header=has_header,
        separator=separator,
        quote_char=quote_char,
        comment_prefix=comment_prefix,
        skip_rows=skip_rows,
        n_rows=n_rows,
        columns=columns,
        null_values=null_values,
        ignore_errors=ignore_errors,
        truncate_ragged_lines=truncate_ragged_lines,
        encoding=encoding,
        buffer_size=buffer_size,
    )
    return table^._with_statistics()._with_storage_statistics()


def read_csv(
    source: CsvBuffer,
    schema: List[Tuple[String, DataType]],
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
) raises -> DataFrame:
    """Read CSV with ordered (name, dtype) pairs as a concise schema.

    Fields default to nullable=True and ISO temporal parsing, exactly as
    CsvField(name, dtype). Use CsvSchema for per-field configuration.
    """
    var fields = List[CsvField](capacity=len(schema))
    for field in schema:
        fields.append(CsvField(field[0], field[1]))
    var explicit = CsvSchema(fields^)
    return read_csv(
        source,
        explicit,
        has_header=has_header,
        separator=separator,
        quote_char=quote_char,
        comment_prefix=comment_prefix,
        skip_rows=skip_rows,
        n_rows=n_rows,
        columns=columns,
        null_values=null_values,
        ignore_errors=ignore_errors,
        truncate_ragged_lines=truncate_ragged_lines,
        encoding=encoding,
        buffer_size=buffer_size,
    )


def read_csv(
    source: CsvBuffer,
    *,
    infer_schema_length: Int = 100,
    schema_overrides: Dict[String, String] = Dict[String, String](),
    try_parse_dates: Bool = False,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
) raises -> DataFrame:
    """Infer and decode an in-memory CSV through the shared parser.

    Sample 100 rows by default; -1 scans all rows for inference. Temporal
    inference is enabled by try_parse_dates. schema_overrides sets explicit
    output dtypes. See docs/dev/csv.md for the inference rules.
    """
    var table = read_csv_buffer_inferred(
        source,
        infer_schema_length=infer_schema_length,
        schema_overrides=schema_overrides,
        try_parse_dates=try_parse_dates,
        has_header=has_header,
        separator=separator,
        quote_char=quote_char,
        comment_prefix=comment_prefix,
        skip_rows=skip_rows,
        n_rows=n_rows,
        columns=columns,
        null_values=null_values,
        ignore_errors=ignore_errors,
        truncate_ragged_lines=truncate_ragged_lines,
        encoding=encoding,
        buffer_size=buffer_size,
    )
    return table^._with_statistics()._with_storage_statistics()


def _needs_quotes(text: String, separator: UInt8, null_value: String) -> Bool:
    """Quote when unquoted output would re-read differently."""
    if text.byte_length() == 0 or text == null_value:
        return True
    for b in text.as_bytes():
        if b == separator or b == 34 or b == 10 or b == 13:
            return True
    return False


def _quoted(text: String) -> String:
    return '"' + text.replace('"', '""') + '"'


def _render_field(
    text: String,
    is_string: Bool,
    style: String,
    separator: UInt8,
    null_value: String,
) -> String:
    if style == "always" or (style == "non_numeric" and is_string):
        return _quoted(text)
    if style == "never":
        return text
    if _needs_quotes(text, separator, null_value):
        return _quoted(text)
    return text


def _cell_text(series: Series, row: Int, zone: TimeZone) raises -> String:
    """Canonical text for a valid cell; floats use the round-trip form, and
    zone-aware datetimes carry their UTC offset (`zone` is the column's)."""
    if series.is_chunked():
        var part = series._chunk_at(row)
        return _cell_text(part[0], part[1], zone)
    if series.dtype().is_categorical():
        return series.get(row).string()
    if series.dtype().is_decimal():
        return format_decimal(series._decimal_raw(row), series.dtype().scale())
    if series.dtype().is_temporal():
        return format_in(
            series._data[Column[Int64]]._get(row), series.dtype(), "", zone
        )
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if series._data.isa[Column[Scalar[D]]]():
            var value = series._data[Column[Scalar[D]]]._get(row)
            comptime if D.is_floating_point():
                # Use the recognized `NaN` spelling; lowercase `nan` infers a
                # string in both libraries (#368).
                if value != value:
                    return "NaN"
            return String(value)
    if series._data.isa[BoolColumn]():
        return "true" if series._data[BoolColumn]._get(row) else "false"
    return String(series._data[StringColumn]._get(row))


def _cell_valid(series: Series, row: Int) raises -> Bool:
    if series.is_chunked():
        var part = series._chunk_at(row)
        return _cell_valid(part[0], part[1])
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if series._data.isa[Column[Scalar[D]]]():
            return series._data[Column[Scalar[D]]]._valid(row)
    if series._data.isa[Column[Int128]]():
        return series._decimal_valid(row)
    if series._data.isa[BoolColumn]():
        return series._data[BoolColumn]._valid(row)
    return series._data[StringColumn]._valid(row)


struct _CsvWriter:
    var separator: String
    var separator_byte: UInt8
    var quote_style: String
    var null_value: String
    var line_terminator: String
    # Each column's time zone (UTC unless zone-aware), loaded once.
    var zones: List[TimeZone]

    def __init__(
        out self,
        frame: DataFrame,
        separator: String,
        quote_style: String,
        null_value: String,
        line_terminator: String,
    ) raises:
        if separator.byte_length() != 1:
            raise Error("CSV separator must be a single byte")
        var byte = separator.as_bytes()[0]
        if byte == 34 or byte == 10 or byte == 13:
            raise Error("CSV separator cannot be a quote, CR, or LF")
        if (
            quote_style != "necessary"
            and quote_style != "always"
            and quote_style != "non_numeric"
            and quote_style != "never"
        ):
            raise Error(
                "quote_style must be necessary, always, non_numeric, or never"
            )
        if line_terminator != "\n" and line_terminator != "\r\n":
            raise Error("line_terminator must be LF or CRLF")
        for b in null_value.as_bytes():
            if b == byte or b == 34 or b == 10 or b == 13:
                raise Error(
                    "null_value cannot contain the separator, quotes, or"
                    " line breaks"
                )
        self.separator = separator
        self.separator_byte = byte
        self.quote_style = quote_style
        self.null_value = null_value
        self.line_terminator = line_terminator
        self.zones = List[TimeZone]()
        for c in range(frame.width()):
            self.zones.append(zone_of(frame._columns[c].dtype()))

    def header(self, frame: DataFrame) -> String:
        var line = String()
        for c in range(frame.width()):
            if c > 0:
                line += self.separator
            line += _render_field(
                frame._columns[c].name(),
                True,
                self.quote_style,
                self.separator_byte,
                self.null_value,
            )
        return line + self.line_terminator

    def row(self, frame: DataFrame, row: Int) raises -> String:
        var line = String()
        for c in range(frame.width()):
            if c > 0:
                line += self.separator
            ref column = frame._columns[c]
            if not _cell_valid(column, row):
                line += self.null_value
                continue
            var is_string = (
                column.dtype() == DataType.STRING
                or column.dtype().is_categorical()
                or column.dtype() == DataType.BOOL
            )
            line += _render_field(
                _cell_text(column, row, self.zones[c]),
                is_string,
                self.quote_style,
                self.separator_byte,
                self.null_value,
            )
        return line + self.line_terminator


def to_csv_string(
    frame: DataFrame,
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_style: String = "necessary",
    null_value: String = "",
    line_terminator: String = "\n",
) raises -> String:
    """Render the whole frame as CSV text; use write_csv for large frames."""
    _reject_nested(frame)
    var writer = _CsvWriter(
        frame, separator, quote_style, null_value, line_terminator
    )
    var out = String()
    if has_header:
        out += writer.header(frame)
    for row in range(frame.height()):
        out += writer.row(frame, row)
    return out^


def write_csv(
    frame: DataFrame,
    path: String,
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_style: String = "necessary",
    null_value: String = "",
    line_terminator: String = "\n",
    buffer_size: Int = 65536,
) raises:
    """Stream a frame to a UTF-8 CSV file that read_csv reads back exactly.

    With the defaults, nulls are empty unquoted fields and empty strings are
    written as "" so they stay distinct. Output is flushed in chunks of about
    buffer_size bytes, so memory does not grow with the frame.
    """
    _reject_nested(frame)
    if buffer_size <= 0:
        raise Error("CSV buffer_size must be positive")
    # A categorical is written as its values (#106).
    var data = frame.copy()
    for i in range(len(data._columns)):
        if data._columns[i].dtype().is_categorical():
            data._columns[i] = decode(data._columns[i])
    var writer = _CsvWriter(
        data, separator, quote_style, null_value, line_terminator
    )
    with open(path, "w") as file:
        var chunk = String()
        if has_header:
            chunk += writer.header(data)
        for row in range(data.height()):
            chunk += writer.row(data, row)
            if chunk.byte_length() >= buffer_size:
                file.write(chunk)
                chunk = String()
        if chunk.byte_length() > 0:
            file.write(chunk)


def _reject_nested(frame: DataFrame) raises:
    for field in frame.schema():
        if field.dtype._is_bytes():
            # CSV has no declared encoding for raw bytes.
            raise Error(
                "CSV cannot hold binary columns: "
                + field.name
                + "; cast to string or use Parquet or Arrow"
            )
        if field.dtype.is_nested():
            raise Error(
                "CSV cannot hold list or struct columns: "
                + field.name
                + " is "
                + field.dtype.name()
            )


def read_csv(
    source: List[String],
    *,
    infer_schema_length: Int = 100,
    schema_overrides: Dict[String, String] = Dict[String, String](),
    try_parse_dates: Bool = False,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Dict[String, String] = Dict[String, String](),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> DataFrame:
    """Read sorted local file sources, expanding glob patterns by default.

    Strict concatenation requires matching output names, order and dtypes.
    Repeated sources retain repeated rows. Use glob=False for literal paths.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        return _read_dataset_csv(
            source,
            Optional[CsvSchema](),
            dataset_options,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            infer_schema_length=infer_schema_length,
            schema_overrides=schema_overrides,
            try_parse_dates=try_parse_dates,
        )

    var files = resolve_paths(source, glob)
    var frames = List[DataFrame](capacity=len(files))
    var total = 0
    for path in files:
        var remaining = max(0, n_rows - total) if n_rows >= 0 else n_rows
        var frame = read_csv(
            path,
            infer_schema_length=infer_schema_length,
            schema_overrides=schema_overrides,
            try_parse_dates=try_parse_dates,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=remaining,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            glob=False,
        )
        total += frame.height()
        frames.append(frame^)
    return _concat_exact(frames)._with_statistics()._with_storage_statistics()


def read_csv(
    source: List[String],
    schema: List[Tuple[String, DataType]],
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Dict[String, String] = Dict[String, String](),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> DataFrame:
    """Read sorted local file sources, expanding glob patterns by default.

    Strict concatenation requires matching output names, order and dtypes.
    Repeated sources retain repeated rows. Use glob=False for literal paths.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        return _read_dataset_csv(
            source,
            Optional(_dataset_csv_schema(schema)),
            dataset_options,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            infer_schema_length=100,
            schema_overrides=Dict[String, String](),
            try_parse_dates=False,
        )

    var files = resolve_paths(source, glob)
    var frames = List[DataFrame](capacity=len(files))
    var total = 0
    for path in files:
        var remaining = max(0, n_rows - total) if n_rows >= 0 else n_rows
        var frame = read_csv(
            path,
            schema,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=remaining,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            glob=False,
        )
        total += frame.height()
        frames.append(frame^)
    return _concat_exact(frames)._with_statistics()._with_storage_statistics()


def read_csv(
    source: List[String],
    schema: CsvSchema,
    *,
    has_header: Bool = True,
    separator: String = ",",
    quote_char: String = '"',
    comment_prefix: String = "",
    skip_rows: Int = 0,
    n_rows: Int = -1,
    columns: List[String] = List[String](),
    null_values: List[String] = List[String](),
    ignore_errors: Bool = False,
    truncate_ragged_lines: Bool = False,
    encoding: String = "utf8",
    buffer_size: Int = 65536,
    glob: Bool = True,
    hive_partitioning: Bool = False,
    hive_schema: Dict[String, String] = Dict[String, String](),
    include_file_paths: String = "",
    missing_columns: String = "raise",
    extra_columns: String = "raise",
    union_by_name: Bool = False,
) raises -> DataFrame:
    """Read sorted local file sources, expanding glob patterns by default.

    Strict concatenation requires matching output names, order and dtypes.
    Repeated sources retain repeated rows. Use glob=False for literal paths.
    """
    var dataset_options = DatasetOptions(
        hive_partitioning=hive_partitioning,
        hive_schema=hive_schema,
        include_file_paths=include_file_paths,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        union_by_name=union_by_name,
        glob=glob,
    )
    if dataset_options.active():
        return _read_dataset_csv(
            source,
            Optional(schema.copy()),
            dataset_options,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=n_rows,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            infer_schema_length=100,
            schema_overrides=Dict[String, String](),
            try_parse_dates=False,
        )

    var files = resolve_paths(source, glob)
    var frames = List[DataFrame](capacity=len(files))
    var total = 0
    for path in files:
        var remaining = max(0, n_rows - total) if n_rows >= 0 else n_rows
        var frame = read_csv(
            path,
            schema,
            has_header=has_header,
            separator=separator,
            quote_char=quote_char,
            comment_prefix=comment_prefix,
            skip_rows=skip_rows,
            n_rows=remaining,
            columns=columns,
            null_values=null_values,
            ignore_errors=ignore_errors,
            truncate_ragged_lines=truncate_ragged_lines,
            encoding=encoding,
            buffer_size=buffer_size,
            glob=False,
        )
        total += frame.height()
        frames.append(frame^)
    return _concat_exact(frames)._with_statistics()._with_storage_statistics()


def _dataset_csv_schema(
    fields: List[Tuple[String, DataType]]
) raises -> CsvSchema:
    var output = List[CsvField]()
    for field in fields:
        output.append(CsvField(field[0], field[1]))
    return CsvSchema(output^)


def _read_dataset_csv(
    paths: List[String],
    schema: Optional[CsvSchema],
    options: DatasetOptions,
    *,
    has_header: Bool,
    separator: String,
    quote_char: String,
    comment_prefix: String,
    skip_rows: Int,
    n_rows: Int,
    columns: List[String],
    null_values: List[String],
    ignore_errors: Bool,
    truncate_ragged_lines: Bool,
    encoding: String,
    buffer_size: Int,
    infer_schema_length: Int,
    schema_overrides: Dict[String, String],
    try_parse_dates: Bool,
) raises -> DataFrame:
    from .dataset_scan import read_dataset

    if buffer_size <= 0:
        raise Error("CSV buffer_size must be positive")
    var scan = _CsvScanOptions(
        has_header,
        separator,
        quote_char,
        comment_prefix,
        skip_rows,
        null_values.copy(),
        ignore_errors,
        truncate_ragged_lines,
        encoding,
        infer_schema_length,
        schema_overrides.copy(),
        try_parse_dates,
    )
    _ = scan.reader(n_rows)
    var spec = DatasetSpec(paths, options)
    var selected = Optional[List[String]]()
    if len(columns):
        selected = columns.copy()
    return (
        read_dataset(
            spec,
            False,
            schema=schema,
            scan=scan,
            columns=selected,
            limit=n_rows,
        )
        ._with_statistics()
        ._with_storage_statistics()
    )
