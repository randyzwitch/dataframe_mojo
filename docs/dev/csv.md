# CSV ingestion contract

`read_csv(path, schema, ...)` reads typed columns; `read_csv(path, ...)`
infers their types. Both use one native Mojo pipeline: mapped input, quote-aware record scanning, borrowed field splitting,
typed builders, and chunk-preserving assembly. There is no alternate legacy
reader. Uncompressed input has no Python, Arrow, Polars, Rayon or jemalloc
runtime dependency.

## Local datasets and compressed input

Path-based `read_csv` and `scan_csv` accept a path, a list of paths, or glob
patterns. Files are processed in sorted path order; `read_csv(..., n_rows=n)`
limits their combined output. Both APIs expose these dataset options:

| Option | Default | Meaning |
|---|---|---|
| `glob` | `True` | expand path patterns; disable for literal pattern characters |
| `hive_partitioning` | `False` | add fields from `key=value` directories |
| `hive_schema` | empty `Dict[String, String]` | override partition fields with `"Int64"` or `"String"` |
| `include_file_paths` | `""` | name an additional String field containing each source path |
| `missing_columns` | `"raise"` | use `"insert"` to fill missing fields with typed nulls |
| `extra_columns` | `"raise"` | use `"ignore"` to discard fields absent from the first file |
| `union_by_name` | `False` | include all fields by name, overriding missing/extra controls |

Shared required fields still need compatible dtypes. Explicit CSV schemas
continue to label source fields by position. See [multiple local files](datasets.md)
for schema alignment, partition inference, escaping, and pruning rules.

CSV path readers and owned byte buffers accept gzip and zstd input. Content
magic takes precedence over filename extensions, and concatenated members or
frames are supported. Full reads validate the compressed tail; a row limit
can stop before unread data is validated. Compressed input requires the native
`libdfparquet` transport included in the Git package. From a source checkout,
prepare it with `pixi run prepare-native`. See [compressed CSV](datasets.md#compressed-csv).

## In-memory input

Use `CsvBuffer` to distinguish CSV text from a filesystem path:

```mojo
from dataframe import CsvBuffer, read_csv

var source = CsvBuffer("id,label\n1,alpha\n2,beta\n")
var frame = read_csv(source)
```

A `List[UInt8]` also converts to a CSV buffer when passed to `read_csv`.
Explicit `CsvSchema` and ordered name/type pairs work with either memory
source, as do inference, projection, row limits, delimiters, quoting,
comments, null tokens and conversion options. String arguments continue to
identify paths; wrap CSV text explicitly in `CsvBuffer`.

Constructing a buffer snapshots a byte list; buffer copies then share those
owned immutable bytes. Decoding is synchronous through
the same typed builders as the file fallback, and returned columns own their
values after the source is destroyed. `buffer_size` is still validated but
does not divide a memory source into separate decode jobs.

## Schema and records

For a concise explicit schema, pass ordered `(name, dtype)` pairs:

```mojo
read_csv("sales.csv", schema=[("region", DataType.STRING), ("amount", DataType.FLOAT64)])
```

This is equivalent to `CsvSchema([CsvField("region", DataType.STRING),
CsvField("amount", DataType.FLOAT64)])`. Each field defaults to
`nullable=True` and the standard ISO temporal format. Parameterized types,
such as `DataType.datetime("ms")`, work wherever the explicit schema supports
them. Use `CsvField` when a field needs a custom temporal format or metadata.
All reader options and positional name/type validation are shared with the
explicit schema API. An empty or duplicate-name shorthand schema raises.

`CsvSchema` is ordered, non-empty and has unique names. Construct fields with
`CsvField.int64`, `.float64`, `.bool`, `.string`, `.categorical`, `.date`,
`.datetime`, `.time`, or `CsvField(name, dtype)` for any supported numeric width. Explicit schema
names label columns by position, including when the file has different header
names. `CsvField.nullable` remains accepted metadata; it does not prohibit null
CSV values; validity is represented separately from the values.

Use `CsvField.categorical("region")`, `CsvField("region", DataType.CATEGORICAL)`,
or `("region", DataType.CATEGORICAL)` to read dictionary-encoded strings.
The decoder builds UInt32 codes and a dictionary of distinct values directly,
without materializing a String column first. Decode chunks build their own
dictionaries; assembly unifies their codes. Supplied dictionary contents are
not a restriction on incoming values: the reader builds dictionaries from the
CSV values. Categorical fields share String escaping, encoding, null-token
and quoted-empty behavior. `scan_csv(path, schema)` supports the same fields.
Categorical is never inferred; a `schema_overrides` entry of `"categorical"`
is also an explicit request for this decoder.

Empty and header-only files produce zero rows with an explicit schema. Short
records are padded with nulls. Extra fields raise unless truncation or a partial
projection permits skipping the remaining source fields. LF, CRLF, missing
final newlines, quoted separators, doubled quotes and multiline fields are
supported. Quote handling uses the same rules in field splitting and typed building; the old
strict tokenizer's rejection rules and error priority are not retained.
The UTF-8 BOM is removed only at the beginning of the input.

Temporal fields accept an optional format; an empty format selects the existing
ISO temporal converter. The writer emits ISO text. Temporal conversion uses
this library's existing parser and supports the formats that parser recognizes.
`CsvSchema.of(frame)` retains temporal types.

## Nulls and conversion

Bare empty fields are null. A quoted empty string remains an empty String;
empty numeric or Boolean fields are null. `null_values` tokens match quoted
as well as unquoted contents, in every column. Consequently, quoting a literal
null token does not protect it when that token is configured as null.

Integers use the pinned `atoi_simd` algorithm, with exact destination-width
checks and no floating-point intermediate. Signed fields accept `+` and `-`;
unsigned fields reject all negative spellings, including `-0`. Floats use the
EmberJSON's Mojo Float32 parser and the standard Float64 constructor. Float32
conversion preserves target-precision rounding, including halfway and subnormal
values. A CSV syntax adapter accepts leading `+`, leading zeroes, `.5`, `1.`,
case-insensitive NaN/infinity spellings, and overflow to signed infinity.
Numeric builders strip
leading ASCII spaces and tabs; String content is preserved after CSV unquoting.
Booleans recognize case-insensitive `true` and `false`.

`ignore_errors=True` replaces failed conversions with null in the affected
field; it does not drop the entire record. Structural errors may still raise.
Errors include record/field context where conversion provides it; their text
is not a compatibility interface.

Strict UTF-8 validation checks each chunk once when the complete source schema
contains a String or Categorical column, even if that column is not projected.
`utf8-lossy` replaces invalid text byte sequences with U+FFFD. Numeric-only input still
passes through the numeric grammar checks.

## Schema inference

The default sample is **100 rows**; `infer_schema_length=-1` samples the whole
input. Inference and decoding share the same mapped input. Boolean, Int64,
Float64 and String candidates are selected from the text's numeric and
Boolean grammar. Leading
zeroes do not force String, and an integer-shaped value can infer Int64 then
fail range checking during decoding. Null fields are ignored; an all-null
column defaults to String. Mixed integer/float candidates become Float64.

`try_parse_dates=True` enables temporal inference; the default is False.
`schema_overrides` maps names to dtype strings and overrides inferred types.
Unknown names are ignored; invalid dtype names for known columns
raise. Duplicate header names gain `_duplicated_N` suffixes to make them unique; headerless
columns are `column_1`, `column_2`, and so on. Empty inferred input raises an error. Use explicit types or a longer sample when later values
cannot be represented by the inferred dtype.

## Options and input ownership

| Option | Default | Meaning |
|---|---|---|
| `has_header` | `True` | consume the first content record as a header |
| `separator` | `","` | one byte other than CR or LF |
| `quote_char` | `'"'` | one byte, or `""` to disable quoting |
| `comment_prefix` | `""` | skip matching comment lines |
| `skip_rows` | `0` | skip CSV records before the header, respecting quoted newlines |
| `n_rows` | `-1` | limit returned rows; asynchronous decoding can read beyond the limit |
| `columns` | all | select source columns for decoding |
| `null_values` | none | additional null tokens for every column |
| `ignore_errors` | `False` | null-fill failed conversions |
| `truncate_ragged_lines` | `False` | ignore fields beyond the schema width |
| `encoding` | `"utf8"` | strict UTF-8 or `"utf8-lossy"` |
| `buffer_size` | `65536` | positive compatibility argument; it does not select a tokenizer or bound memory |

Uncompressed regular files are mapped. Sources that cannot be mapped are
read into owned bytes and passed to the same decoder. That fallback is not a bounded-memory
streaming API. Chunk boundaries come from the record scanner, independently
of `buffer_size`. Numeric buffers and StringView storage transfer into output
columns. Results may retain multiple chunks; `rechunk()` explicitly requests
contiguous storage.

`scan_csv(path, ...)` and `scan_csv(path, schema, ...)` take the same options
except `n_rows`, `columns` and `buffer_size`, which the plan supplies (a
`head` becomes `n_rows`; projection pushdown chooses the columns). The
inferred-schema overload also takes `infer_schema_length`,
`schema_overrides` and `try_parse_dates`. Invalid options raise when
`scan_csv` is called. The options reach the reader however the plan runs:
the materializing executor, a filter run on each decoded range, streaming
batches, and the zero-row schema probe, so every one gives `read_csv`'s
frame. Streaming batches stop early for a `head` only when there is no
`comment_prefix`, since a comment line is a line but not a row; with
comments the slice above the scan still limits the result.

## Writing

`write_csv(frame, path, has_header=True, separator=",", quote_style="necessary",
null_value="", line_terminator="\n", buffer_size=65536)` writes UTF-8 CSV in
bounded output batches; `to_csv_string(frame, ...)` returns the same text.
The writer's `buffer_size` still controls its output batching.

With default null markers, writing and then reading with `CsvSchema.of(frame)`
round-trips supported values, including NaN, infinities, signed zero, empty
strings, nulls, temporal values and multiline text. Custom null tokens that
also occur as literal values cannot be distinguished by quoting alone.

- Nulls are written as unquoted `null_value`.
- `necessary` quotes empty strings, separators, quotes, CR/LF and null-token
  collisions. Embedded quotes are doubled.
- `always` quotes every non-null field; `non_numeric` quotes strings, Booleans
  and headers; `never` writes raw text and may not re-read correctly.
- Output line endings may be LF or CRLF.

For a lazy query, `plan.sink_csv(path, ...)` accepts the same formatting
options as `write_csv`, plus `batch_size=65536` and `optimize=True`. It writes
ordered execution batches with one header when `has_header=True`, including
for an empty result. It stages output beside the destination and replaces the
file only after successful completion; an error preserves an existing file.
A scan can safely sink to its own input path. See [lazy output](lazy.md#file-sinks)
and [dataset output](datasets.md#output) for execution memory requirements.

CSV output is uncompressed. Remote URLs, per-column null tokens, custom
input EOL bytes and Arrow stream export are not exposed by this API.
