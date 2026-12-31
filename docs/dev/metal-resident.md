# Reuse a Metal snapshot on Apple silicon

Use a snapshot when several queries read the same data. A resident frame copies
the selected columns into private device buffers once. Embedding search
can also read immutable Float32 values directly on Apple silicon. Each subsequent call
uses those buffers and returns a host result. Changes to the original data
require a new snapshot. Keep the original row order if you use returned row
positions to gather other columns.

Copying is the default. Use `ResidentFrame(frame, map_input=True)` to map
eligible owned, contiguous
numeric, temporal, decimal and dictionary-code buffers on Apple silicon. Mapping retains the backing
allocation, including through filtered views of a slice. It charges whole
pages against the memory limit. Chunked, foreign-backed or repeated buffers
use the upload path, as do mappings that cannot fit the budget. A copy can
still fail if the budget is too small.

These experimental types belong to the Apple Metal provider. They are
explicit, synchronous and intended for one caller at a time. The ordinary
`LazyFrame.collect(engine="auto")` API still chooses placement independently.
Use that API for general expressions, automatic CPU fallback or a one-off
query. A snapshot rejects incompatible inputs, unsupported operations and
insufficient budgets with an error.

Use `snapshot.collect()` to return the stored columns as a host dataframe,
including after one or more calls to `filter`. This works after the source
frame goes out of scope. The snapshot reads up to 65,536 rows at a time,
reducing that window to fit its remaining budget. Filters run on Metal.
For windows of 256 rows or more with sufficient scratch space, Metal
packs the filter bits, counts matches and keeps the selected row positions
on the device. The host reads eight bytes for the count and status. Each
requested column then returns only the values and validity bytes for the
requested page in input order. Skipped matches and gaps between selected
rows do not cause extra payload reads. For example, a four-row Int64
page within one such window reads 44 bytes including status and validity.

When a page includes String or Binary fields, even windows smaller than
256 rows keep positions on Metal if scratch space permits. A skipped row
can contain megabytes of text. With a tight budget the snapshot may instead
read the positions back. In that case it copies each contiguous run of
matching text rows separately, skipping the gaps. Small numeric windows
can use a host gather. Empty
windows skip column downloads. Budget for the final host dataframe
separately. Use `select` for a summary to avoid reading back rows.

For a preview use
`snapshot.filter(col("score") > 3).collect(columns=["score"], offset=1, limit=5)`.
This skips the first matching row and returns up to five more, stopping
after the window that supplies the fifth row. A predicate may read a field
omitted from the result. An empty column list requests every field.
The offset must be nonnegative. Omit the limit or use `-1` for all
remaining matches. A zero limit returns just the requested schema.

## Repeated summaries and ranking

Save the following as `build/resident_example.mojo` in a checkout.

```mojo
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe_metal.resident import ResidentFrame
from dataframe_metal.embeddings import ResidentEmbeddings


def main() raises:
    var frame = DataFrame([Series("score", Column[Int32]([3, 9, 4]))])
    var data = ResidentFrame(frame, memory_limit_bytes=16 * 1024 * 1024)
    for cutoff in [3, 4, 8]:
        print(data.select(col("score").sum(), predicate=col("score") > cutoff))
    print(data.select([
        col("score").count().alias("n"),
        col("score").mean().alias("average"),
        col("score").std(ddof=1).alias("sample_sd"),
    ]))
    print(frame.take(data.topk_indices("score", 2)))
    print(data.filter(col("score") > 3).collect())
    print(data.transfers())
    print(data.memory_info().peak_reserved)

    var child = Series("values", Column[Float32]([1, 0, 0, 1, -1, 0]))
    var vectors = Series("embedding", ListColumn([0, 2, 4, 6], child^))
    var index = ResidentEmbeddings(
        vectors.cast(DataType.array(DataType.FLOAT32, 2))
    )
    print(index.search([1, 0], 2))
    print(index.search([1, 0, 0, 1], 2, metric="distance"))
    print(index.search([1, 0], 2, mask=List[UInt8]([UInt8(0), 1, 1])))
    print(index.transfers())
```

```sh
pixi run --locked mojo build -O3 -j 1 --target-accelerator=metal:1 -I . build/resident_example.mojo -o build/resident_example
build/resident_example
```

`ResidentFrame` can store and return nullable signed and unsigned integers
through 64 bits, Float16, Float32, Float64, Date, Datetime, Duration and
Time. It also preserves categorical and enum codes with their dictionaries
and Decimal32 and Decimal64 coefficients with their precision and scale.
The dictionary stays on the host. These columns are payloads for collection.
Ranking and arithmetic cannot treat their stored integers as measurements.
Decimal128 is unsupported.

String and Binary fields can accompany a numeric ranking or filter key.
For example, `snapshot.filter(col("score") > 0).topk("score", 10,
columns=["label"])` can return text labels without retaining the source
frame. String and Binary payloads are always copied, including with
`map_input=True`. Each field stores the valid bytes and four bytes per
offset, including the final offset. The high bit marks nulls. This limits
each packed field to 2,147,483,647 bytes. Construction charges temporary
host packing space as well as the retained buffers.

For device-selected pages and ranked results, Metal computes the output
offsets and gathers the matching bytes. It reads back four bytes per output
offset and the requested payload, with at most 1 MiB of payload in flight
per transfer. Contiguous pages can copy the byte range directly. The
compact offsets and staging buffers must fit the remaining snapshot
budget. The final host dataframe has its own storage. Text fields support direct counts. They cannot
serve as numeric ranking keys or arithmetic operands.

### Summarizing Float64 measurements

A single `select` can summarize up to four Float64 columns with direct
`sum`, `mean`, `min`, `max`, `nan_min`, `nan_max`, `arg_min`, `arg_max`,
`count`, `len` and `null_count` expressions. These can share one result with
Int32, Int64 and Float32 summaries, supported covariance and correlation
pairs, and direct counts on any snapshot field. Positions refer to the filtered result and
include selected null rows. Equal extrema keep the first position.

```mojo
var price = col("price")
var stats = snapshot.filter(col("units") > 0).select(
    [price.min().alias("low"), price.arg_max().alias("peak_row")]
)
```

For example, a single call can return both a price and a unit count.

```mojo
var report = snapshot.filter(col("units") > 0).select([
    price.mean().alias("mean_price"),
    col("units").sum().alias("units_sold"),
    price.null_count().alias("missing_prices"),
])
```

Metal computes each selection once per window. Float64 fields, direct
counts and pairs can share a packed selection. If the query also needs
the ordinary numeric grid, each consumer reads the same UInt32 flags.
The window budget covers the selection and the largest sequential
consumer. Float64 returns partial results for at most 128 rows each. The largest partial uses five
64-bit words on the device and five on the host. Windows shrink to fit
the remaining budget. No measurement column is downloaded.

Sums and means require a proof that regrouping additions preserves
the CPU result. Nonfinite inputs and uncertain rounding raise an
error. For automatic CPU replay, use a lazy query on the source
dataframe. Extrema and counts do not require this proof.

### Filtering on missing values

Use `col("reading").is_null()` and `col("reading").is_not_null()` on
any stored column. For example,

```mojo
var gaps = snapshot.filter(col("reading").is_null() | col("station").is_null())
var missing = gaps.select(col("reading").len().alias("rows"))
var preview = gaps.collect(columns=["timestamp"], limit=10)
```

The [validity kernel](../../dataframe_metal/accelerator/gpu/resident_predicate.mojo)
reads the high bit of each String or Binary offset or the validity bitmap
for a fixed-width field. A missing bitmap means all values are present.
Empty strings, NaNs and zero values are present unless explicitly marked
null. The kernel needs no descriptor upload. A numeric filter can instead
fuse a validity test into the existing numeric expression.

These tests work in mixed Boolean expressions and support paged collection,
row positions, summaries and numeric Top-K. Filtered arithmetic summaries and rankings
using a separate mask still need space for it across all rows.
Testing a computed expression for nulls has separate planner limits.

### Filtering resident text

Deferred text predicates can feed `selected_indices()`, projected
or paged `collect()`, `select()` summaries and both Top-K methods on a numeric key.
For example, `snapshot.filter(col("label").str().starts_with("EU-")).topk("score", 10)`
ranks the matching rows without downloading labels to test the prefix.
The filter reads the snapshot's packed directory and payload on Metal.
The [kernel](../../dataframe_metal/accelerator/gpu/resident_predicate.mojo)
uses the same literal, membership, comparison and bounded regex rules as
[direct text filters](metal-api.md#compiled-regex-programs). Binary fields
support literal prefix, suffix and containment tests. Use explicit null tests or
null-safe comparisons to select missing rows.

A second resident string column can supply a different prefix, suffix or
literal search term for each row. For example,
`snapshot.filter(col("label").str().starts_with(col("region"))).selected_indices()`
reads both columns from the existing snapshot. Neither payload nor a
pattern descriptor needs uploading. Null arguments remain unknown under
negation. Present strings can use up to 65,536 bytes for the source and
256 for the pattern. The snapshot records the maximum valid width on
upload and checks both columns before running the filter. Per-row regexes
and computed patterns are unsupported on resident snapshots.

For a fixed pattern each window uploads a predicate descriptor padded to whole eight-byte
words, with a minimum of one word. A host copy and a device copy remain
charged until the mask is consumed. Small selections may additionally
upload one four-byte prefix per 256 rows during ticket compaction.
The source text and offsets are never uploaded again.

Combine text, binary, Boolean and numeric conditions with `&`, `|`
and `~`. Chaining two filters intersects their results. For example,

```mojo
var region = col("label").str().starts_with("EU-")
var positive = col("score") > 0
var a = snapshot.filter(region | positive).selected_indices()
var b = snapshot.filter(~(region & positive)).collect()
```

In the first query a missing label can pass if the score is positive.
In the second query a missing label with a positive score is excluded.
The [planner](../../dataframe_metal/resident_predicate.mojo) applies
negation to individual tests before combining their true rows, so that
negating an unknown result cannot select it. Null-safe comparisons such as
`eq_missing` follow their own two-valued rules.

The mixed planner accepts up to 16 terms. Existing numeric and regex
limits apply to the underlying tests. Simple conjunctions intersect
each text result with one selection buffer. A nested Boolean expression
reuses buffers when a subexpression has been consumed. For instance,
`(a | b) | c` needs two buffers, and `a | (b | c)` needs three.
On SIMD32, packed page gathers and masked summaries use one bit per
row in each live buffer. Unpacked masks use four bytes per row. Preflight
counts all descriptors and the maximum number of live buffers before
the first launch. An unsupported resident request raises an error
because the snapshot has no host execution fallback.

A filtered collection can compare a temporal column with a literal
of exactly the same type, including unit and time zone. Float64 payloads
retain their original bits. General arithmetic summaries use Int32, Int64
or Float32. Direct row and validity counts work across snapshot types. Project just the columns you need before constructing it. Pass one expression or
a list to `select` for a one-row result. Give each output a distinct name.
A single scan can summarize up to four distinct numeric values using
`sum`, `count`, `mean`, `min`, `max`, `var` and `std`. Use `count` for valid
values and `null_count` for missing ones. A fused filtered `null_count` uses one
field for the matching row count. Wider direct counts use separate scans. Variance and standard deviation
default to a sample estimate and accept `ddof=0` for a population estimate.
An empty or insufficient sample yields a null estimate.

For supported Int32, Int64 and Float32 expressions, the summary scan
also evaluates conditions and casts. For example,
`when(col("units") > 0).then(col("sales") + 1).otherwise(0).sum()`
checks the addition only on selected rows with positive units. Use
`col("sales").cast(DataType.INT32, strict=False).count()` to count
valid conversions. A strict conversion error raises and the snapshot
remains available for another query.

### Counting rows and missing values

Use `col("label").len()` for all selected rows, `count()` for valid
values and `null_count()` for missing ones. Each returns Int64.
Direct counts apply to every stored column type, including String, Binary,
Boolean, categorical, enum, temporal and decimal columns. They can be
combined with numeric summaries. The four-field limit applies to numeric
value scans. Wider direct count lists use separate validity reductions.

An unfiltered length is available from the snapshot metadata. For a
[validity scan](../../dataframe_metal/accelerator/gpu/resident_counts.mojo),
the GPU reads the validity bitmap or the high bits of text offsets.
It counts both selected and valid rows, so multiple aliases and a
missing count for the same column share one scan. With no bitmap,
a fixed-width column has as many valid values as selected rows.
A scan returns eight bytes per block for at most 1,024 blocks. Device
and staging buffers are charged together and released between columns.
Neither the string bytes nor the numeric values need to be read back.

### Counting under a memory limit

A filter followed only by direct counts can use packed selection windows
on Apple silicon. The dedicated count path caps each window at 4,194,304
rows and reduces it to fit the available memory. Each live mask takes
four bytes per 32 rows, rounded up. Alongside the predicate descriptors,
the minimum scratch allocation includes a one-byte placeholder and 21
bytes for the reduction. If even one word per live mask cannot fit, the
request fails before the first predicate upload.

For example, with 102 bytes free after the snapshot upload, a filter
such as `col("s").is_null() | col("x").is_null()` uses two ten-word
masks. One block can count all 320 rows of the window by striding over
the input. The last window can be shorter. The host adds the partial
totals across windows. This limit applies to the dedicated count path.
Small fused numeric summaries and counts mixed with arithmetic still
use their own reduction limits.

### Measuring filtered counts

The [count benchmark](../../benchmarks/metal/bench_resident_counts.mojo)
filters rows with a missing String label or UInt64 reading. It counts rows,
present labels and missing readings. Each answer is checked against CPU.
Run one size at a time with the Metal package on the import path.

```sh
pixi run --locked mojo build -O3 -j 1 --target-accelerator=metal:1 -I build/placement-package benchmarks/metal/bench_resident_counts.mojo -o build/bench-counts
for n in 16384 262144 1048576; do
    DATAFRAME_THREADS=4 build/bench-counts "$n" 9
done
```

On an M1 Mac mini running macOS 26.5.2 and Mojo 1.3.0 with four CPU
workers, median milliseconds over nine serial rounds were as follows.
One warmup round was excluded and the first route rotated each round.
All routes start with an existing host frame or snapshot and return a
three-column, one-row host frame. Fresh includes snapshot construction.
Gather downloads both selected fields from a reused snapshot before CPU
aggregation. Bounded allows 8 KiB of scratch above the retained inputs.

| Rows | CPU | Gather | Reused snapshot | Bounded | Fresh |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 0.209 | 2.390 | 0.880 | 0.888 | 2.644 |
| 262,144 | 1.413 | 14.201 | 1.118 | 9.717 | 8.199 |
| 1,048,576 | 4.681 | 56.408 | 1.484 | 35.771 | 24.749 |

For 329,553 matches in the largest input, the snapshot held 16,309,104
bytes. The following counters cover a single query per reused snapshot.
Peak is the maximum logical reservation in that snapshot's scope, including
setup. It does not measure process RSS or the final host result.

| Route | Downloaded bytes | Launches | Waits | Peak bytes |
|---|---:|---:|---:|---:|
| Gather | 5,003,405 | 144 | 64 | 16,943,053 |
| Reused snapshot | 16,384 | 5 | 2 | 16,587,638 |
| Bounded | 704 | 165 | 66 | 16,317,294 |

All three reused routes uploaded zero bytes during the query. Packing
smaller windows saved memory but required more waits. CPU was faster
than constructing a new snapshot at all three sizes. Reusing the snapshot
paid off on the two larger inputs with the default budget. These specific
measurements do not set an automatic placement threshold.

### Sharing a selection across summaries

A text or binary condition can be passed to `filter` or as the `predicate`
argument to `select`. A mixed example with Int32 `x` and `y` is

```mojo
var totals = snapshot.filter(col("label").str().starts_with("EU-")).select(
    [col("x").sum().alias("total"), corr(col("x"), col("y")).alias("r")],
    predicate=col("y") > 0,
)
```

For a bundle like this one, ordinary reductions read zero-or-one flags
and [covariance and correlation](../../dataframe_metal/resident_pairs.mojo)
use the same flags directly. With a finite memory limit the
[snapshot](../../dataframe_metal/resident.mojo) chooses a row window
that fits the live masks, metadata and largest reduction buffer. Each mask
uses one bit per row on SIMD32, rounded up to a whole 32-bit word,
or four bytes per row otherwise. Each distinct ordered pair
adds one reduction launch per window. The host reads partial results and
combines integer totals, exact Float32 bins and moment sums before rounding
or applying sample corrections. Neither row payloads nor masks return to
the host.

Direct counts share these windows. A null count of a supported computed
expression subtracts its valid count from the selected row count.
Without a memory limit, mixed summaries
share one selection for the entire call. Text can filter the numeric fields
but cannot be a numeric measure itself.

Both forms also accept a supported numeric `predicate` on a summary-compatible column. A single
sum with a range on the same column retains the specialized sum kernel.
When the full set of partial sums would exceed the memory limit, this
kernel reuses the same device columns in windows. A single 256-row block
needs 41 bytes of scratch for Int32 or Int64 and 25 bytes for Float32,
including host staging. The final result applies the minimum valid count
and the Int64 range check across all windows.

Multi-field numeric summaries also use smaller windows when needed,
including with a filter on a separate numeric column. The field grid
evaluates the numeric predicate directly and carries the accumulated
counts, extrema, sums and moment data across windows.

General summaries upload query metadata and read partials for host finishing.
They reuse the device columns. If precision checks require CPU evaluation,
the snapshot raises an error. Use the original frame for CPU evaluation.

`topk_indices` accepts a signed or unsigned integer through 64 bits,
Float16, Float32, Float64, Date, Datetime, Duration or Time. Temporal keys
use their stored ticks. The limit ranges from 1 through 1,024. It defaults to descending order and nulls first.
Set `descending=False` or `nulls_last=True` as needed. Equal keys keep
their original order. Floating-point NaNs rank above numbers, while positive and
negative zero tie. The indices refer to the complete snapshot.

Ranking reserves 24 bytes per candidate across two sets of runs. Each
group keeps up to K candidates, capped by the snapshot length. There are
at most 128 groups, one per 128 rows for K up to 128 or per 1,024 rows
for larger K. Budget separately for the filter mask, index readback and
any projected fields.

Use `snapshot.topk("score", 10, columns=["id", "when"])` to retrieve
the winning rows in rank order. Filter and sort keys can stay out of the
projection. Omit `columns` to read all snapshot fields. The method uses
the same ordering, key types and limits as `topk_indices`. If fewer than
ten rows pass the filter, it returns only those rows.

Metal keeps the winning indices while it gathers each requested payload.
The host reads the index list and one small buffer of values and validity
per projected field. Filter descriptors still upload for each request.
Scratch space is reused across fields, and a wide projection adds one
synchronization per field. Use `topk_indices` when positions alone suffice.

## Chain filters before summaries or Top-K

```mojo
    var eligible = data.filter(col("score") >= 4).filter(col("score") < 10)
    print(eligible.select(col("score").mean()))
    print(frame.take(eligible.topk_indices("score", 2)))
    print(frame.take(eligible.selected_indices()))
```

Each `filter` returns a view sharing the original device buffers, budget
and counters. The view keeps those buffers alive even if the original
snapshot goes out of scope. Predicates combine with AND and may use
different columns. Null predicates do not select a row.

Filters execute when you request a result. A summary tests the predicates
during its scan. Top-K builds a temporary device mask and downloads only
the bounded row positions. Positions still refer to the original frame.
The view reruns its predicates on each call. It never materializes the
filtered table. Unsupported combinations raise at the terminal call.

Use `selected_indices()` when a host frame has text or other payloads
that you left out of the snapshot. Keep the same row order on both sides.
The device compacts matching positions in input order. The host receives
counts and the selected positions. Filtering uses windows of up to
4,194,304 rows, reduced to fit the snapshot's remaining device budget.
Positions refer to the original snapshot, even after several windows or
filters. The final host list can still contain one index per source row.
Calling this method without predicates returns all positions on the host.

## Grouping retained columns

Use `group_by` followed by `agg` to summarize a snapshot without collecting
the filtered rows. For example, with Int32 columns named `store` and
`units` and an Int64 column named `sales`, run

```mojo
var by_store = snapshot.filter(col("units") > 0).group_by(
    "store", maintain_order=True
)
var result = by_store.agg([
    col("sales").sum().alias("total"),
    col("sales").null_count().alias("missing"),
    col("units").len().alias("rows"),
])
```

A grouped view retains the original device columns and any mapped input
owners. Group on one to four Boolean, integer, Float16, Float32, Float64,
temporal, Decimal32, Decimal64, categorical, enum, String or Binary columns.
Each key keeps
its logical dtype, including the time zone, decimal scale or dictionary.
The grouping kernel treats both signs of zero as equal and emits one
canonical NaN key. Categorical dictionaries must have stopped growing.
Repeated labels form one group even when their stored codes differ. The
result uses the first dictionary code for each label and keeps unused labels.
Collecting the snapshot still returns its original codes. Each aliased key
adds a length word and two codes per 64-bit word to the group metadata.
The alias tables together may use up to 32 MiB across host and device.
An out-of-range code in a selected group raises an error.

For example, group sales by city with
`snapshot.group_by("city", maintain_order=True).agg(col("sales").sum())`.
Metal reads the retained offsets and bytes directly. Equal hashes still
require byte-for-byte equality, including embedded zeros. Nulls and empty
values form different groups. The scan can mix text and fixed-width keys
without building a row-sized encoding table. It gathers offsets and bytes
only for the winning key rows.

Key equality uses the physical storage of the column. This does not
enable arithmetic on categorical codes or temporal ticks. The numeric
group planner accepts up to four distinct Int32, Int64 or Float32 measures.

Measures can include supported conditional expressions and casts. For
example, `when(col("units") > 0).then(col("sales") + 1).otherwise(0).sum()`
evaluates the addition only for positive quantities. A checked overflow in
a selected branch raises. A non-strict cast produces a null for an invalid
value, so `count()` skips it and `null_count()` includes it.

Simple numeric filters run inside the group scan. For other supported
resident filters, including string and binary matches and null tests, Metal
computes a selection once and reuses it if the group table grows. For
example, `snapshot.filter(col("city").str().starts_with("San")).group_by("store").agg(col("sales").sum())`
groups only matching rows. On SIMD32 devices each live mask uses one
bit per row, rounded up to a whole 32-bit word. Other devices use four
bytes per row per mask. Budget separately for the table and predicate metadata. If a later table
reservation fails, the query releases the masks and the snapshot stays usable.

Use sums, means, extrema, counts, null counts,
lengths, variance and standard deviation. For example, include
`col("units").var(0).alias("population_variance")` and
`col("units").std(1).alias("sample_sd")` in the same aggregation.
Each measure shares its counts, sums and sums of squares across aliases.
The result is null when the valid count does not exceed the requested
degrees of freedom. A group whose variance needs CPU adjudication raises
an error. The original frame can still evaluate the query on CPU.

Null keys form groups unless `drop_null_keys=True`. The
result follows first occurrence when `maintain_order=True`.

Metal scans the retained buffers, starting with room for 256 groups.
It doubles the table on overflow up to 65,536 groups per table. If the
next table exceeds the snapshot budget or the largest table fills up,
Metal rescans the snapshot for disjoint hash partitions. It reuses the
selection and the last table size that fit. Rows with equal keys always
reach the same partition. A hash collision still requires a key comparison.

Each retry reads the table partials for host finishing. Metal gathers
keys using one first-row position per group. The host combines the final
rows in first-occurrence order. Neither the input columns nor a list of
all input positions needs to be uploaded again.

Budget for the smallest table, its readback and any selection buffers.
The result and its ordering must fit in host memory.

A partition can split on up to 24 leading bits of its 32-bit hash. This leaves
at most 256 distinct hash values per final partition. Distinct keys with
the same hash can still overflow a table. In that case, as for unsupported
plans and uncertain floating-point accumulation, the operation raises.
The snapshot cannot replay input rows on CPU.

## Correlation and covariance

For resident Int32 columns, request Pearson correlation and covariance
together for each ordered pair. Each compatible pair group shares one scan.
A single select list may mix different pairs with ordinary numeric summaries.
The result columns stay in the requested alias order. The ordinary summaries
use the existing resident summary path, and every path reuses resident buffers
and the same deferred filters. Only rows passing the filters with both pair
values valid contribute. Repeated expressions over the same ordered pair are
grouped together. Reversing a pair creates a separate group.

```mojo
from dataframe import col, corr, cov
from dataframe_metal.resident import ResidentFrame


def association(data: ResidentFrame) raises:
    var x = col("visits")
    var y = col("orders")
    var a = col("discounts")
    var b = col("returns")
    print(data.filter(x > 0).select([
        col("revenue").sum().alias("revenue_sum"),
        corr(x, y).alias("visit_order_r"),
        cov(x, y, ddof=0).alias("visit_order_cov"),
        corr(a, b).alias("discount_return_r"),
        col("revenue").count().alias("revenue_count"),
    ]))
```

All output aliases must be distinct, including names shared between paired
statistics and ordinary summaries. Duplicate names raise before any pair work
is submitted. A pair group still requires Pearson correlation or covariance
with nonnegative ddof over the same ordered pair of resident Int32 columns.

When a filtered selection requests only pairs and optional direct counts,
each window uses one bit per row per live mask on SIMD32 devices. A pair
scan reads that mask and ignores rows missing either value. A count still
uses its own column's validity. Each ordered pair downloads nine Int64
totals per workgroup. Metal can reduce the group count to fit the budget.
The minimum scratch for one pair scan is 149 bytes including readback,
in addition to the filter descriptors, masks and one placeholder byte.
A smaller budget that cannot fit one mask word per live mask and one
workgroup fails before the filter launches. See the
[window tests](../../tests/execution_modes/test_metal_resident.mojo).

Centering uses exact integer arithmetic across all windows before Float64 finishing.
Correlation is NaN for fewer than two pairs or a constant column.
Covariance is null with no pairs, zero for a nonempty sample no larger
than `ddof`, and otherwise uses the divisor `count - ddof`. The default
`ddof` is one. Use the original frame with the CPU engine for other
numeric types, Spearman correlation or mixed bundles. Automatic placement
does not use this path.

## Search a fixed-width array column

Pass a Float32 array series directly, for example
`ResidentEmbeddings(frame.column("embedding"))`. Construction validates the
coordinates once. For numeric feature columns, use
`ResidentEmbeddings.from_matrix(FeatureMatrix[DType.float32](frame))`.
The index reads the dense buffer directly without constructing per-row
lists or offsets. Each row must be contiguous. A column-major matrix with
multiple rows and columns raises. Make an explicit row-major matrix first.
By default Metal maps the pages of an eligible immutable
child column, and the index holds that storage until the index is released.
A slice can keep its entire backing allocation alive. Chunked arrays may
need an initial rechunk. The index copies foreign buffers and falls back
to a copy when mapping is unavailable or the mapped pages exceed its
budget. Pass `zero_copy=False` to request a private device copy.

`index.is_zero_copy()` reports the placement of the validated matrix.
`index.memory_info().mapped_input` includes whole pages. Mapped values
contribute no matrix upload bytes. Query vectors and masks still transfer
on each search.

Each call accepts a flat list of one or more consecutive
query vectors of the same width, or an empty list for an empty result.
The optional mask has one byte per source row. Nonzero bytes include the
row for all queries in this call. You can derive the mask from metadata.

| Metric | Result order |
|---|---|
| `cosine` (default) | Highest similarity first. Zero vectors have no direction and are omitted. |
| `inner_product` | Highest dot product first. |
| `distance` | Smallest Euclidean distance first. |

The result contains zero-based `query` and `row` positions and a Float32
`score`. Each query returns up to 128 hits, limited by K and the eligible
row count. Ties use ascending source position. A query with no eligible
rows contributes no records. All eligible candidates are scored. Floating
point rounding can affect the order of near ties.

Use non-null rows with non-null elements, widths from 1 through 4096 and
fewer than 2,147,483,647 total elements per matrix or query batch.
Coordinates must be zero or have finite magnitude between 1e-6 and 1e6.
These bounds keep the squared norms and their product in Float32 range.
For other inputs use the ordinary array expressions.

## Lifetime and measurement

Release a snapshot by letting its owner go out of scope. There is no
global cache of user data. Each snapshot has its own budget. The smaller
of `memory_limit_bytes` and `DATAFRAME_ACCEL_MEMORY_LIMIT` applies when
both are set. Size the combined workload for the Mac's available memory.
`memory_info()` reports logical reservations and process pressure. Host
dataframe storage and the full physical GPU footprint are separate from
the snapshot budget. `transfers()` returns cumulative uploaded bytes,
downloaded bytes, launch count and wait count.

Search reuses ranking scratch across the queries in a batch. It downloads
only the final K keys and row positions, including padding, with one wait.
Time construction, first search and subsequent searches separately.
The [comparison program](../../benchmarks/metal/bench_resident.mojo) checks
answers against the library's CPU vector fold and a dense CPU loop. It
also compares repeated filtered sums with rebuilding the snapshot.

```sh
pixi run --locked mojo build -O3 -j 1 --target-accelerator=metal:1 -I . benchmarks/metal/bench_resident.mojo -o build/bench-resident
DATAFRAME_THREADS=4 build/bench-resident 65536 768 7
```
