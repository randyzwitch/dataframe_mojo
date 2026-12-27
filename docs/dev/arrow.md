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

## Python and PyArrow round trip

The files in [`examples/notebook`](../../examples/notebook) move a table
from Python into Mojo, compute a result there and return it to PyArrow.
Nothing is serialized on the way: both sides read the same Arrow buffers
through the C Data Interface.

| File | Role |
|---|---|
| [`arrow_sql.mojo`](../../examples/notebook/arrow_sql.mojo) | The bridge: three C functions that import a batch, run a query and release the frame. |
| [`arrow_sql.py`](../../examples/notebook/arrow_sql.py) | Loads the bridge with `ctypes`, sends a PyArrow RecordBatch and checks the result. |
| [`test_arrow_sql.py`](../../examples/notebook/test_arrow_sql.py) | Unit tests for both import modes and for error recovery. |
| [`arrow_sql.ipynb`](../../examples/notebook/arrow_sql.ipynb) | The same steps as a notebook. |

### Setup and run

Only this example needs PyArrow. The library itself, and every Mojo program
that uses it, runs without Python. The `oracle` Pixi environment adds
PyArrow next to the Mojo toolchain; the default environment does not have
it.

From the root of the checkout, build the bridge as a shared library, then
run the example and its tests:

```sh
mkdir -p build/notebook
pixi run --locked mojo build --emit shared-lib -O0 -j 1 -I providers/cpu -I . \
    examples/notebook/arrow_sql.mojo -o build/notebook/arrow_sql.so
pixi run --locked -e oracle python examples/notebook/arrow_sql.py build/notebook/arrow_sql.so
pixi run --locked -e oracle python examples/notebook/test_arrow_sql.py build/notebook/arrow_sql.so
```

The example prints the result once per import mode:

```text
copy=True: {'region': ['east', 'west', None], 'total': [5, 7, None], 'purchases': [2, 1, 0], 'mean_price': [1.5, 3.0, 0.25]}
copy=False: {'region': ['east', 'west', None], 'total': [5, 7, None], 'purchases': [2, 1, 0], 'mean_price': [1.5, 3.0, 0.25]}
```

To run interactively, open `examples/notebook/arrow_sql.ipynb` in a Jupyter
environment using a Python kernel with PyArrow installed. Run all cells with
the notebook directory as the working directory.

### What moves, and who owns it

The input batch has a string column, an integer column and a float column.
Each has a null. The batch is a slice: its first and last rows are padding
that stays in the buffers but lies outside the batch, so every column starts
at offset 1.

1. **Python exports.** `batch._export_to_c` fills an `ArrowArray` and an
   `ArrowSchema` struct. The structs hold pointers to PyArrow's buffers and
   a `release` callback. Nothing is copied.
2. **Mojo imports.** `import_arrow(array, schema, copy=...)` takes over both
   structs. From here Mojo is responsible for calling `release`, and Python
   must not call it again. The example asserts that both `release` fields
   are cleared after the call.
   - With `copy=True`, the default, Mojo copies every column into its own
     buffers and calls `release` before `import_arrow` returns. The frame
     does not depend on Python afterwards.
   - With `copy=False`, Mojo reads PyArrow's buffers in place and keeps the
     `release` callback. It calls it when the last column, slice or
     exported view that uses those buffers is destroyed.
3. **The Python batch goes away.** The example deletes its RecordBatch and
   checks through a weak reference that the object is gone. With
   `copy=False` the buffers are still allocated, because the `release`
   callback Mojo holds keeps them alive. The example shows this with
   `pa.total_allocated_bytes()`: after the batch is deleted the count is
   back to its starting value for a copying import and above it for a
   borrowing one. It returns to the starting value when the frame is
   closed.
4. **Mojo computes.** The bridge runs a grouped SQL query with `sql()`.
5. **Mojo exports.** `export_arrow` fills two structs that Python owns. The
   result's buffers are reference-counted and stay alive until PyArrow
   calls `release`, even though the Mojo frame is destroyed first.
   `RecordBatch._import_from_c` takes over the structs.
6. **Python checks.** After the producer and the Mojo frame are both gone,
   the example compares the result's schema and its values with the
   expected ones.

The result's `release` callback is code inside the shared library. Keep the
library loaded for as long as any batch it returned is alive.

### When a conversion allocates

`copy=True` always allocates: one new buffer per column buffer.

`copy=False` allocates nothing for the columns in this example. Mojo stores
these layouts the same way Arrow does:

| Column | Arrow type | With `copy=False` |
|---|---|---|
| `region` | `large_string` | bytes, 64-bit offsets and validity read in place |
| `amount` | `int64` | values and validity read in place |
| `price` | `float64` | values and validity read in place |

The slice costs nothing either: the offset is kept and the padding rows are
skipped.

A borrowing import still allocates where the layouts differ. The common
case from Python is `pa.string()`, whose offsets are 32-bit: Mojo widens
them into a new 64-bit offsets buffer and still reads the string bytes in
place. The example uses `pa.large_string()` to avoid that. The full list is
at the top of this page.

Exporting the result does not copy fixed-width columns: the exported
structs point at the frame's buffers. A string column that Mojo holds as
views is first written out as offsets and bytes, as the Types table above
says.
