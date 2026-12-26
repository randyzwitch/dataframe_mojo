# Arrow interchange

`dataframe` speaks the [Arrow C Data Interface][cdi]: two C structs,
`ArrowSchema` and `ArrowArray`, that any Arrow implementation can read and
fill. Polars, DuckDB, pyarrow, nanoarrow, and marrow can exchange data with a
`DataFrame` this way. No Arrow library or Python is involved at run time.

For Arrow IPC/Feather files and IPC streams, see [IPC I/O](ipc.md). For a split-first model preparation example using IPC and FeatureMatrix, see [model-ready numeric features](model-inputs.md).

[cdi]: https://arrow.apache.org/docs/format/CDataInterface.html

```mojo
from dataframe import ArrowArray, ArrowSchema, export_arrow, import_arrow

var array = ArrowArray()
var schema = ArrowSchema()
export_arrow(frame, array, schema)       # frame -> Arrow struct array ("+s")
var copy = import_arrow(array, schema)   # Arrow struct array -> frame
```

`import_arrow(..., copy=False)` and `import_arrow_series(..., copy=False)`
can retain compatible value, offset and validity buffers instead of copying them.
The input structs are consumed, and their array release callback runs after
the last borrowing column, slice, or exported view is destroyed. Schemas and
field metadata are copied before their schema callbacks run. The producer
must leave borrowed buffers unchanged until release; use the default
`copy=True` for an independent snapshot.

Borrowing covers fixed-width numeric/decimal/temporal values, Boolean and
validity bitmaps, string/binary bytes and large offsets, Arrow `vu`/`vz` view
descriptors and byte blocks, list offsets/children, struct fields, and
compatible UInt32 categorical codes and dictionary labels. Mutation first
detaches borrowed or shared buffers into owned storage. Conversions still
allocate: 32-bit offsets widen to Int64, other dictionary index widths become
UInt32, unsupported temporal units scale, and unaligned typed values are
byte-copied to aligned storage. Unsafe null view descriptors are sanitized
into owned descriptors. These fallbacks retain other compatible buffers.

IPC eager reads and lazy scans use borrowing internally. Compressed input
retains decoded Arrow buffers; compatible uncompressed mapped input retains
the mapping. Explicit C Data imports continue to default to `copy=True`.

`export_arrow_series` and `import_arrow_series` do the same for one column.
Each function also has an overload taking the structs' raw addresses (`Int`),
for structs owned by C or Python. From Mojo code, prefer the `mut` struct
overloads so the compiler can see the structs being read and written.

A frame exports as a struct array (format `+s`) with one child per column:
the shape pyarrow imports with `RecordBatch._import_from_c` and Polars with
`pl.from_arrow`.

## Types

| dtype | Arrow format | export | import also accepts |
|---|---|---|---|
| Int8–Int64 | `c` `s` `i` `l` | zero-copy | |
| UInt8–UInt64 | `C` `S` `I` `L` | zero-copy | |
| Float32, Float64 | `f` `g` | zero-copy | |
| String | `U` large_utf8 | shares conventional buffers; views materialize | `u` utf8 (offsets widened), `vu` utf8_view |
| Binary | `Z` large_binary | shares conventional buffers; views materialize | `z` binary (offsets widened), `vz` binary_view |
| Categorical | `I` indices, `U` dictionary | codes and dictionary share buffers | any integer indices; supported string values |
| Bool | `b` bool | zero-copy | |
| Date | `tdD` date32 | days narrowed to Int32 | `tdm` date64 |
| Datetime(unit, time_zone) | `ts{m,u,n}:<zone>` timestamp | zero-copy | `tss:<zone>` (as ms) |
| Duration(unit) | `tD{m,u,n}` duration | zero-copy | `tDs` (as ms) |
| Time | `ttn` time64[ns] | zero-copy | `ttu`, `ttm`, `tts` |
| Array(inner, width) | `+w:<width>` fixed_size_list | child exported as `width` rows per row, nulls beneath a null row | |

List and struct children import recursively. Large-list offsets can be
shared; ordinary list offsets widen to Int64. Struct validity remains
independent from child validity. Export shares validity where the window
layout agrees; struct exports rebase parent validity and export sliced
fields. Date export narrows Int64 days to Int32. A fixed-size list imports as an array
over its child, with offsets `i * width`. IPC and Parquet both
keep the array type.

A zone-aware datetime exports its zone after the colon (`tsu:Europe/Paris`,
`tsu:+05:30`) and holds UTC values, as Arrow requires; import reads the zone
back and raises when the zone database does not know it.

A categorical exports as Arrow dictionary encoding: its UInt32 codes are the
index array and its dictionary the `dictionary` array (large_utf8). Import
keeps a producer's dictionary and codes when the values are distinct and
non-null and every index is in range, so a dictionary array round-trips
unchanged; otherwise the values are decoded and encoded again. A Parquet file
written from a categorical reads back as String.

Unsupported formats raise an error naming the format. Lists and structs,
including null parent rows and dictionaries in nested children, are supported.

## Lifetimes and ownership

- **Export.** The caller owns the two structs, and the exporter fills them.
  The exported buffers are reference-counted and stay alive until the
  consumer calls each struct's `release` exactly once, even if the source
  frame is destroyed first. The consumer may move child arrays out (as pyarrow
  does) and release the parent early. Each child keeps its own buffers alive
  until its own `release`.
- **Import.** By default, import copies values into new buffers and releases
  both producer structs. With `copy=False`, compatible payload buffers share
  one retained parent-array owner. Each buffer keeps that owner alive, and
  its callback runs exactly once after the last view is gone. Error paths
  release any partial result and every consumed export. Importing an already
  released struct (`release == NULL`) raises.
- Exported buffers must not be modified by the consumer. The same buffers may
  back other columns and frames.

## Cost

At 1,000,000 rows (Threadripper 3970X):

| column | export | import |
|---|---|---|
| Int64 / Float64 / String / Bool | 0.18 ms | 0.7 / 0.7 / 1.7 / 0.2 ms |

Zero-copy export only fills the structs and counts nulls with a popcount.
The historical import timings above use copying imports. They do not measure
`copy=False` or mapped IPC borrowing.

## Testing

[`test_arrow.mojo`](../../tests/interchange/test_arrow.mojo) and
[`test_arrow_edges.mojo`](../../tests/interchange/test_arrow_edges.mojo) exercise typed
cells, offset buffers, nested/dictionary layouts, arbitrary field metadata,
malformed inputs and exactly-once release callbacks. Expected values come from
independent fixtures and typed literals. Run `pixi run test --contracts io.arrow`.

After the interchange suite, `pixi run -e oracle test-interchange-oracles`
validates independent PyArrow fixtures and consumes actual Parquet/GeoParquet
writer artifacts. The [coverage guide](design/test-coverage-plan.md) describes boundary
and lifetime evidence; a roundtrip alone does not establish interoperability.

Large record batches can copy columns in parallel on Linux. Release remains
owned by the caller after all jobs finish; Parquet reuses the pool between
row groups. Apple platforms import serially.

## Field metadata and extensions

Arrow field metadata is copied on import and owned independently of the producer.
Keys and values remain arbitrary bytes, including embedded NULs and non-UTF-8
bytes. Exported schemas own their metadata until their release callback runs.
Metadata on supported nested list and struct fields follows their child Series.

Unknown extension types use their supported storage dtype and retain both
`ARROW:extension:name` and `ARROW:extension:metadata`. A consumer with the
extension registered can reconstruct it. `geoarrow.wkb` additionally receives
geometry validation; other extensions, including other GeoArrow encodings,
remain opaque. This does not add support for otherwise unsupported storage
layouts.

Projection, aliases, rename, filter, sort, take (including null extension),
slice, chunk views, and rechunk preserve field metadata. Vertical concatenation
requires identical key/value pairs, independent of their order; conflicting or
missing metadata raises. Known geometry extension declarations are compared
through their normalized logical dtype, so freshly constructed and imported
geometry columns can agree. Diagonal concatenation assigns the existing column's
metadata to inserted null rows. Computed results and dtype-changing conversions
have no general metadata-preservation guarantee; explicit logical retagging
clears metadata when the dtype changes, avoiding stale extension declarations.
`from_wkb` and `to_wkb` replace/remove extension declarations while retaining
unrelated application metadata. Root schema application metadata is outside
this field-metadata contract.

Run registered/unknown extension and field-metadata contracts with
`pixi run test --contracts io.arrow`.

## Python notebook with Mojo SQL

The [Arrow SQL notebook](../../examples/notebook/arrow_sql.ipynb) creates a
sliced PyArrow RecordBatch with nullable string keys and integer values,
imports it into Mojo, runs the library's `sql()` API and returns an ordered
grouped result as a PyArrow RecordBatch. The notebook checks both copy and
borrow imports after the producer's Python object is destroyed, and checks the
returned data after closing the Mojo input frame.

From the root of the checkout, build the example bridge and run the same
checks without a notebook server.

```sh
mkdir -p build/notebook
pixi run --locked mojo build --emit shared-lib -O0 -j 1 -I providers/cpu -I . \
    examples/notebook/arrow_sql.mojo -o build/notebook/arrow_sql.so
pixi run --locked -e oracle python examples/notebook/arrow_sql.py build/notebook/arrow_sql.so
pixi run --locked -e oracle python examples/notebook/test_arrow_sql.py build/notebook/arrow_sql.so
```

To run interactively, open `examples/notebook/arrow_sql.ipynb` in a Jupyter
environment using a Python kernel with PyArrow installed. Run all cells with
the notebook directory as the working directory. The bridge uses Python's
standard `ctypes` and Arrow's C Data structs; no Python bindings package or
serialization step is needed. Keep the loaded shared library alive while
exported batches remain live, since their Arrow release callbacks execute
code in that library.
