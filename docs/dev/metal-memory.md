# Memory accounting on Apple silicon

Mojo GPU buffers and CPU allocations use unified physical memory on Apple
silicon. The OS footprint already includes resident allocations and may
include mapped input pages, so adding the scope's buffer counters to it
would double count overlapping memory.

## Process memory

`dataframe.storage.memory_limit.memory_observation()` returns a
`MemoryObservation` with these byte counts:

- `owned` is the same dataframe-owned allocation count as `memory_usage()`.
- `resident` is Linux anonymous RSS, from `/proc/self/statm`.
- `footprint` is macOS physical process footprint, from `proc_pid_rusage`.
- `limit` is the configured process memory limit from `memory_limit()`.

`resident_kind` identifies the platform observation as `linux-anonymous-rss`,
`macos-physical-footprint`, or `unavailable`. A zero OS counter indicates
that no reading was available for that counter. `effective_used()` returns
the maximum of owned, resident and footprint bytes. `headroom()` returns
remaining process limit bytes, clamped at zero.

The frame returned by `LazyFrame.profile()` includes `peak_reserved_bytes`.
This is the largest checked or reserved capacity in any one provider scope
for that observation, including preflight checks. A CPU-only observation
has zero. Use the maximum across rows to find the largest scope. Summing
these values would combine potentially overlapping or reused storage.

## Query scope memory

`dataframe_metal.accelerator.gpu.query_scope.Scope.memory_info()` returns a
`ScopeMemory` diagnostic snapshot. Collect it after submitted work and
reservation changes have settled. All numeric fields are in bytes.

| Field | Meaning |
| --- | --- |
| `live_reserved` | Outstanding query budget reservations. |
| `peak_reserved` | Maximum checked or reserved capacity, including preflights. |
| `budget` | Query device memory budget, or -1 for unlimited. |
| `budget_headroom` | Budget minus current reservations, or -1 for unlimited. |
| `owned_device` | Classified query-owned device buffers, including uploaded inputs and active scratch. |
| `mapped_input` | Classified logical device mappings of existing host input pages. |
| `host_staging` | Classified budget reservations for temporary host storage, including shared result pages. |
| `retained_output` | Classified device result allocations retained by typed column owners and aliases. |
| `other_reserved` | Remaining reservations, including operations whose individual buffer categories are not tracked. |
| `idle_scratch` | Cached idle device buffer bytes in the service scratch pool, outside this query's reservations. |
| `process` | Current `MemoryObservation`. |

The four classified live counters and `other_reserved` sum to
`live_reserved` at a quiescent point. Each classified counter also has its
own `peak_` counterpart. Individual category peaks can occur at different times.
`peak_host_staging` includes typed readback capacity preflights, even where
those temporaries do not have a live reservation. Peak and live counters
measure logical capacity and can include page rounding or checked capacity
that was never allocated. Aliases keep the owner's reservation live until
the last owner is released. Idle scratch is service-wide and may be reused
by later queries.

## Limits and overlap

The process limit checks dataframe-owned host allocations and OS process
memory observations where supported. Linux uses anonymous RSS and excludes
file-backed mappings. macOS uses physical footprint, which can reflect
unified GPU activity. The limit enforcement caches OS readings for roughly
one millisecond. The device budget checks query reservations, including
mapped pages, scratch and staging capacity accounted for by each operation.
Neither limit guarantees headroom for every runtime, allocator, or
external-library allocation.

Process footprint is the aggregate pressure observation. Scope reservations
and idle pool bytes explain logical contributors, including shared input
mappings which can have overlapping host and GPU views. The diagnostics
cannot decompose physical footprint exactly into mapped, staging, retained,
and idle bytes.

## Standalone row filters

A standalone filter first tries the whole predicate input, including a packed
mask when needed. If a checked device reservation exceeds the limit, it
drains the outstanding work, releases the window and tries an upload instead
of a whole-page mapping. Further budget refusals halve the row window.
Completed windows contribute their original row positions in input order.
The host gathers the projected payload once after the last successful window.

This bounds device reservations. Host input, selected row positions and the
final result can still grow with the data. An upload that cannot fit even one
row propagates the budget refusal to the caller. Other execution errors are
propagated immediately. Explicit mask-format probes keep a single window so
their reported allocation remains comparable.

## Counting missing values

Use a lazy query to count missing values without copying text, wide
numbers or nested children to the device. For example,

```mojo
var missing = col("label").is_null() | col("reading").is_null()
var query = frame.lazy().filter(missing).select_exprs([
    col("reading").len().alias("rows"),
    col("label").count().alias("present"),
    col("reading").null_count().alias("gaps"),
    col("label").has_nulls().alias("any_missing"),
])
var report = query.profile(accelerator=MetalRuntime())
```

The [planner](../../dataframe_metal/validity_summary.mojo) accepts a
frame scan, optional filters on direct columns using `is_null()`,
`is_not_null()`, `&`, `|` and `~`, and a final selection of direct
counts. The filter operations have two possible outcomes per row. This
rule does not extend to comparisons that can also return null.
A null list or struct is missing. A valid parent with a null child is
present. Empty strings, NaNs and infinities are present unless their
validity bit is clear.

The [kernel](../../dataframe_metal/accelerator/gpu/validity_summary.mojo)
combines 32 rows per lane and returns one selected count plus one valid
count per distinct measure per block of up to 8,192 rows. Aliases reuse
the same counts. The host packs the source validity bits across slices
and chunk boundaries and fills in any omitted all-valid bitmaps. It adds
the block totals and computes missing counts by subtraction.

The route allows up to 16 distinct validity inputs, 64 instructions and
16 simultaneous operands. It requires a bitmap input or text match. Small
native numeric and Boolean queries and specialized Float64 summaries
keep their existing routes. A length with no predicate or other measures
does not require a bitmap. More general expressions can use another
plan or execute on CPU.

A window covers at most 1,048,576 rows. Let W be the number of 32-row
words rounded up, B the number of 256-word blocks rounded up, F the
number of bitmap inputs, M the number of distinct counted fields and
P the number of filter instructions. The combined input, partials and
host staging reserve `8 * (P + M + W * F + B * (M + 1))` bytes.
The planner reduces the window under a memory limit. If one word per
field cannot fit, forced Metal raises a budget error before launching.
Automatic placement can replay a budget failure on CPU. This route has
no automatic calibration entry yet. Check the last operator's device and completed launches
in the [routing example](../../examples/metal_api_profile.mojo).

### Counting after a numeric filter

To count missing labels for rows with a positive score, use
`frame.lazy().filter(col("score") > 0).select(col("label").null_count())`.
The [row filter planner](../../dataframe_metal/row_filter_plan.mojo)
checks the predicate. A supported compound numeric or Boolean predicate
can supply the whole selection. Supported comparisons can also be
combined with null tests on other fields. A temporal comparison still
requires an exact match on logical type, unit and time zone.

The predicate uploads its inputs in copied windows, packing adjacent
logical chunks into a single segment. Metal writes a selection bit per
row. The count kernel reads the packed words before the inputs and mask
are released. Counted columns only supply validity unless they also
participate in the comparison. Nested columns use parent validity.

The budget includes one placeholder byte, device and host predicate
descriptors, the filter input buffers, four selection bytes per 32 rows
rounded up, and the count buffers described above. The input estimate
allows ten bytes per row per predicate column to cover values and
validity. Windows shrink to fit before submission. The execution key
includes the numeric predicate signature. No automatic placement
threshold is assigned.

### Combining text matches and missing values

A count query can combine text, binary and native numeric comparisons
with null tests using `&`, `|`, `~` or successive calls to `filter`.
For example, to count unknown readings in the selected region while
retaining unlabeled rows, use

```mojo
var region = col("label").str().starts_with("EU-") | col("label").is_null()
var counts = frame.lazy().filter(region).select_exprs([
    col("reading").len().alias("rows"),
    col("reading").null_count().alias("unknown"),
])
```

The comparison can use the [bounded regex engine](metal-api.md#compiled-regex-programs)
or supported literal tests. Null tests can use other columns. Negation
moves to individual comparisons before they produce match flags. For
example, negating a prefix test leaves missing labels unselected, while
`ne_missing` can include them.

To narrow the same query to high scores, use
`frame.lazy().filter(region & (col("score") > 80))` before selecting
the counts. A combined program accepts up to 16 match or native
predicate results in addition to the validity inputs. A compound native
predicate that fits a single row filter uses one result.

The provider ends each window at the earliest participating text chunk
boundary. It checks every window before the first launch and repeats the
walk during execution to keep the host plan bounded. Every text match
reserves eight bytes per offset including the end offset, the payload,
the validity bytes and the literal or compiled program. Each of the last
three buffers takes at least one byte. The shared selection buffer holds
four bytes per row per text match and a packed bit per row per native
predicate, rounded up to whole 32-bit words. The provider counts these
alongside the native inputs, descriptors and validity reduction buffers.
A single row that exceeds the budget fails before submission.

The validity kernel reads the flags directly in groups of 32 and returns
partial counts. A counted field may cross a chunk boundary inside any
window. Only fields used in text comparisons need their offsets and
payload uploaded.

## Text-filtered summaries

To calculate sales for product codes ending in digits, use a filter and
request the summaries together.

```mojo
var sales = col("sales")
var query = frame.lazy().filter(
    col("product").str().contains("[0-9]+$")
).select_exprs([
    sales.sum().alias("total"),
    sales.count().alias("present"),
    sales.mean().alias("average"),
])
var result = query.profile(accelerator=MetalRuntime())
```

For a single supported UTF-8 or binary predicate and direct Int32, Int64
or Float32 measures, Metal reuses the flags from one predicate launch per
text window. A combined predicate can also include numeric comparisons
and null checks, including null tests on wide or nested columns. For
example, the following query includes unlabeled sales above a threshold.

```mojo
var product = col("product")
var keep = product.str().starts_with("EU-") | product.is_null()
var query = frame.lazy().filter(keep).filter(col("sales") > 100).select_exprs([
    col("sales").sum().alias("total"),
    col("sales").mean().alias("average"),
])
```

The [same filter limits](#combining-text-matches-and-missing-values)
apply across chained filters. One additional kernel per window combines
the predicate results with the relevant validity bits. It writes one
32-bit flag per row for all measures to share. A filter on nullness
alone reads just the relevant bitmaps. Pure native predicates keep their
existing routes.

Each distinct measure needs one reduction launch per window. Sum,
mean, count, length, null count, minimum and maximum share those results.
Repeated storage, arbitrary expressions and grouped summaries have separate
eligibility rules. This route requires at most 2,147,483,647 input rows.

Only partials return to the host. Each block writes 64 bytes per measure,
plus 96 bytes for a Float32 sum or mean. For example, if the column is Int64
and the window has 1,024 rows, the three outputs above need one 64-byte
partial even if all rows match. The host combines the partials and checks
integer overflow and whether Float32 accumulation order can change the
answer. An unsafe result requires CPU replay.

All text windows must fit before the first submission. The device budget
accounts for all predicate inputs, filter flags and the combined selection.
It also covers one numeric measure at a time and the descriptor and result
buffers including staging. Check the final
profile row for a used Metal result, completed launches and download bytes.
The [regression tests](../../tests/execution_modes/test_metal_text_summary.mojo)
include independently chunked inputs and an oversized final row.

## Filtered variance and standard deviation

You can request variance and standard deviation on the same direct
Int32, Int64 or Float32 columns as the [other summaries](#text-filtered-summaries).
Each measure shares its scan with its sum, mean, extrema and counts.

```mojo
var sales = col("sales")
var query = frame.lazy().filter(
    col("region").str().starts_with("EU-") & (col("units") > 0)
).select_exprs([
    sales.mean().alias("average"),
    sales.var(0).alias("population_variance"),
    sales.std(1).alias("sample_sd"),
])
```

The provider combines partial sums and squares across all windows before
centering. It skips missing values and returns null when the valid count
does not exceed the requested nonnegative degrees of freedom. For
integers the scan preserves ordinary sums separately from the rounded
values that enter the CPU variance calculation. For Float32 the device
accumulates exact sum and square bins. Both use the existing
[statistical checks](design/metal-moments.md) for nonfinite inputs,
sensitive centering and accumulation precision. A CPU replay can still
be necessary even when every device launch completes.

A finite memory limit also enables windows for direct native moments
without a text filter. An unfiltered scan reads the full range without
allocating flags per row. The largest partial per block is 128 bytes for
integer moments and 308 bytes for Float32 moments, including the ordinary
summary fields. The budget reserves both device and host copies, plus
the descriptor, one measure upload and the current filter buffers. Extra
aliases and degrees of freedom reuse the partials. See the
[window tests](../../tests/execution_modes/test_metal_text_summary.mojo)
for fragmented columns, tight budgets and fallback checks.

## Filtered covariance and correlation

A public query can request several covariance and Pearson correlation
outputs for the same ordered pair of direct Int32 columns. For example,
to compare predicted and measured values on one subset, use

```mojo
var predicted = col("predicted")
var measured = col("measured")
var keep = col("region").str().starts_with("EU-") | col("priority").is_null()
var query = frame.lazy().filter(keep).select_exprs([
    corr(predicted, measured).alias("pearson"),
    cov(predicted, measured, ddof=0).alias("population_covariance"),
])
```

With a [combined filter](#combining-text-matches-and-missing-values)
or a finite memory budget, the provider uses bounded windows. It copies
each distinct measure once per window and excludes rows missing either
measure. A self-pair needs one measure buffer. Simple, unrestricted
Int32 inputs keep the existing mapping option. Each window returns
nine signed 64-bit words per block for the entire result, independent
of the number of aliases and degrees of freedom.

The host adds the count, sums, and split square and product sums in
Int128. Centering happens once across the full selection before Float64
division. This avoids averaging per-window statistics and can differ in
the last bits from CPU floating-point accumulation. Fewer than 2^31
input rows are supported. With no complete pairs, correlation is NaN
and covariance is null. A nonempty sample with no remaining degrees
of freedom returns zero covariance.

The budget includes predicate storage, the combined mask if needed,
up to six bytes per row per distinct Int32 measure including validity,
five placeholder bytes and 144 bytes per partial block for device and
host combined. All windows must fit before submission. A limit applies
to a full scan as well as a filtered query. The
[public pair tests](../../tests/execution_modes/test_metal_public_pairs.mojo)
check window boundaries, sliced inputs and memory refusal.

## Device-limited ordering

With a finite `MetalRuntime(memory_limit_bytes=...)`, the general sorter
budgets for key slices, their validity bits, comparison codes, two row-index
buffers and the readback. It uploads slices to avoid mapping whole pages.
The keys can be any mix of eligible numeric, temporal and packed Boolean
columns, even when their chunk boundaries differ. If one row exceeds the
budget, the sorter declines before submitting a kernel.

Metal sorts each run. The host merges original row positions, comparing keys
in order and keeping the earlier row on ties. For a prefix of K rows, it
keeps at most K positions from each run and each intermediate merge. When
a single run fits, quantiles can read just the requested ranks. With several
runs, the host selects those ranks after merging the prefixes. The same
sorter supports ordinal rank, ordered payloads, value counts, grouped
quantiles and grouped head and tail.

When several runs are needed, the sorter estimates retained ticket bytes
as four times the smaller of the input length and K times the number of
merge levels, counting the initial run level. The host merge threshold
is the finite device budget clamped to 48 KiB through 64 MiB. Below or
at that threshold, one sorted prefix per level stays in memory.

Above the threshold, [temporary files](../../dataframe_metal/ticket_file.mojo)
hold only UInt32 row positions. The host merges adjacent sorted prefixes
in passes, using two 4,096-ticket input pages and one output page. At most
two anonymous files coexist. Allow up to eight bytes of temporary storage
per input row, plus filesystem overhead. The files close on success and
error. Creation, seek, flush and short I/O failures raise errors.
The merge reads the original keys to break ties in input order. Quantiles
read just the requested final positions, including duplicates.

The input, requested output tickets and final frame still need host memory.
The device limit covers GPU allocations and their charged staging buffers.
It does not cap host merge pages, operating system file caches or final
results. The separate filtered Top-K path has its own limits. See the [run tests](../../tests/execution_modes/test_metal_sort_runs.mojo)
and [ordering tests](../../tests/execution_modes/test_metal_general_sort.mojo).

## String join keys

If either side of a String key pair includes plain text, the host builds
an exact label lookup for that pair. The lookup charges the UTF-8 byte
length plus 32 bytes per distinct label against a 32 MiB allowance.
This limits bytes and cardinality. The allocator and hash table can use
additional host memory. Exceeding the allowance requests CPU replay.
The whole-input route uses nullable Int32 IDs for both inputs. With
a finite device budget, [windowed joins](#duplicate-key-joins) use the
same label allowance per String field. Each field has its own lookup.
When the build fits, its labels define the lookup once. When both sides
are sliced, each probe slice defines a fresh lookup for all build slices
it visits. The other side can only look up IDs. Labels absent from the
lookup receive a reserved ID that cannot match the defining side.

The windowed route reads the actual UTF-8 values even for dictionary
chunks. Codes local to one chunk are never compared with codes from
another. This can add host work when the dictionaries already agree.
Only the current slices need temporary ID arrays.

For semi and anti joins, only build labels enter the lookup. Each probe
window uses those IDs, reserving a separate value for an unknown label.
One lookup per plain key pair stays live across windows. A tuple that also
includes a pair with dictionaries on both sides still needs the full probe
for that pair's translation table.

## Semi and anti joins

The sorted [membership path](../../dataframe_metal/semijoin.mojo)
encodes each key as validity and value planes. It sorts build tickets
once and searches for the first equality encountered by each probe.
Duplicate keys do not create a list of matching pairs. The GPU compacts
the flags into tickets for a host gather. The result retains the input
order of the preserved side on this path.

For native or host-encoded keys, the probe uses windows of at most 262,144 rows.
A device limit reduces that width and disables page mappings. The bound
allows 26 bytes per field per row for two UInt64 planes, the native value
and its validity, plus eight bytes per build row for two sort buffers
and twelve per probe row for flags, scan counts and output tickets.
The build must fit along with one probe row and control storage.
An explicit Metal request raises a budget error if this cannot fit.
Host tickets and gathered columns still scale with the kept row count.

Pairs with dictionaries on both sides require a joint label domain and both encoded
inputs must fit. This route charges the translation table separately.
A single Int32 or Int64 key keeps the existing hash path, including
its capacity checks. No membership path spills to disk.

## Regex class storage

The [class matcher](metal-api.md#unicode-character-classes) charges
the compiled pattern in every text window. A plain ASCII class or
greedy ASCII run uses 19 bytes plus the prefix and suffix. Extended
classes add six bytes for repetition bounds and interval count,
then six bytes per interval containing non-ASCII values. A property
such as `\w` can require considerably more space than its pattern
text. The complete table and one input row must fit the budget.
Text summaries retain the flags on Metal and download partials.

## Regex program storage

The [compiled route](metal-api.md#compiled-regex-programs) reserves
four header bytes, six per instruction and twelve per alphabet interval.
The largest encoded table is 98,692 bytes. Each interval contains a
scalar cut, assertion context and a 64-bit mask of the instructions
that can consume it. Text windows include the table in their reservation
before any submission. The kernel uses two fixed arrays of 64 UInt32
states per lane in thread-private storage. They require no query buffer.
The budget covers the explicit device and staging allocations. Host
compiler storage and compiler-managed private memory are outside it.

Whole exact repetitions can use a [literal table](metal-api.md#compiled-regex-programs)
of at most 256 bytes. When a shorter alternative can also start a longer
one, each lane can use 257 private UInt16 endpoints (514 bytes). Each
step indexes offsets relative to the shortest possible prefix of that
length. This bounds scratch space by the difference between the longest
and shortest possible matches, even when the match spans thousands of bytes.

For [first-match captures](metal-api.md#regex-captures), each lane
keeps two 64-entry arrays of UInt64 endpoint pairs in private storage.
A row with three requested fields needs six UInt32 output words on
the device and another six in staging. It downloads 24 bytes. The
planner checks all chunks before submission and shortens windows to
fit the compiled table, native bytes, offsets, validity and every
requested field. The host allocates the final strings and validity.

For [match lists and splits](metal-api.md#match-lists-and-splits), a
window of B bytes over R rows needs B + R UInt32 words on the device
and the same number in staging. The extra word per row keeps the final
boundary separate from the next row, even for consecutive empty strings.
A zero word means no match starts at that byte. Other words give a
one-based end offset relative to the row. Each window is consumed before
reading the next one. The final host list and child bytes are separate
from this device budget.

For [regex replacement](metal-api.md#regex-replacement), G distinct
referenced capture groups require (1 + 2G) × (B + R) UInt32 words on
each side. A repeated reference reuses the same span, and group zero
already has a start and end in the match table. Each group adds one byte
to the uploaded program. The host expands templates into the final string
column. A replacement can increase that column beyond the input size.

## Floating-point rolling sums and means

For unweighted trailing and centered windows on Float16, Float32 or
Float64 columns, Metal adds binary64 values in software and returns
sums and counts. The host rounds sums back to the input type and divides
means in Float64. With no valid measurements both results are null,
including when the minimum count is zero. Windows clip to the input
boundaries. An even centered window has one extra position on the left.

For widths through 255, a kernel evaluates complete 16-row groups and
the two edges directly. From 256 onward, Metal builds the full 16-way
tree for each tile. Tree nodes align to the input row positions across
chunk and tile boundaries. Outputs with the same source, width and
centering reuse that tree and its sum and count readback.

Each tile covers at most 65,536 outputs and includes up to one window
minus one row of additional input. Each input row uses 32 bytes including
host staging. Short windows use another 32 bytes per output. Tree
windows use 48 bytes per output including its bounds, plus 16 bytes per
complete internal node. A device limit reduces the tile width. Every
floating window must fit at least one output and its entire input range
before the first submission. Temporary host bounds and decoded partials
are limited to one tile. Final host columns scale with the frame.
Weighted windows stay on the CPU. This route has no automatic price.

## Rolling extrema

The [segment tree](../../dataframe_metal/accelerator/gpu/extrema_tree.mojo)
handles up to 262,144 output rows in a tile. It includes the surrounding
input rows needed for complete windows. For duration windows the planner
measures the largest backward and forward reach, including duplicate
timestamps. Both sides can contain values at the current timestamp.

Each input row needs one to three eight-byte comparison words, space for
two eight-byte tree nodes, the native value and its validity. Duration
windows add the clock and two bounds. Each output needs a four-byte
ticket on the device and another in the readback buffer. The reported
download is four bytes per output row. With a device budget the provider
uses copied slices, shortens the output tile, and checks that at least one
output plus its surrounding rows fits before submission. The conservative
bound can include the longest reaches from two different clock windows.
Host positions and gathered output still scale with the result.

### Calendar clock storage

For a calendar period on a zoned clock, a month shift on a naive
timestamp or a mixed month and day period on Date, the provider uploads
the sorted Int64 clock followed by one Int64 lower bound per row.
The lower bounds also need a temporary host copy through upload. The
total clock reservation is 24 bytes per input row, including any halo
around a tile. Fixed elapsed periods and whole months on Date compute
starts on the device and need only the original clock.

The extrema tree and short order-statistic kernels reduce tile width
under a finite budget. Wider indexed ranks and quantiles need the
complete clock. The [tests](../../tests/execution_modes/test_metal_rolling_by.mojo)
check a 4 KiB budget and rejection when even one tile cannot fit.

## Rolling order statistics

For spans up to 32 rows, [local selection](../../dataframe_metal/accelerator/gpu/short_window.mojo)
handles native orders that would otherwise build a full index. It uses
the same tile boundaries and surrounding input rows as the extrema path.
The kernel keeps at most 32 positions per lane. It needs one to three
eight-byte comparison words per input row and three four-byte words per
output row, plus the matching readback buffer. Duration windows also need
the clock and bounds. The provider reserves space for native values and
validity and copies slices under a budget. The host finishes each tile
in order, so seeded ranks keep one generator and interpolation converts
only the tile and its surrounding rows.

[Indexed rolling windows](metal-api.md#rolling-medians-quantiles-and-ranks)
keep one wavelet matrix for the query. Its 33 levels each use two UInt32
words per 32 indexed rows and one total. Two UInt32 partition buffers
and block counts support construction. Dense ranks index three times
the source row count for the values and the two occurrence planes.
Time windows reserve two more UInt32 words per source row for bounds.

For non-Int32 inputs, the query reserves another eight bytes per row for
the sorted permutation and the position assigned to each row. A temporary
sort buffer adds four bytes per row, plus eight bytes per comparison
plane per row and the mapped or uploaded inputs. The sort releases its
temporary buffers before the index partitions the keys. The permutation
stays on Metal. The provider downloads three UInt32 words per output row
and accounts for both the device result and its staging buffer. The host
can also rechunk or convert the original column for interpolation. That
host work and the final result need memory outside the device budget.
There is no spill path.

## Floating-point time windows

For a direct `rolling_sum_by` or `rolling_mean_by` with a non-null
Date or Datetime index, the host uses the CPU calendar rules to find
each range. Unordered timestamps require a stable sort and an inverse
permutation. The index, bounds and ordering arrays occupy host memory
proportional to the input. Null timestamps retain the CPU error path.

The GPU builds complete 16-way nodes over each batch of measurements.
Nodes align with the original positions in time order even when an
input chunk or batch splits a node. Each range combines whole nodes
before individual rows, matching the CPU's addition order. Float16 and
Float32 sums narrow on the host. Means return Float64. Outputs sharing
a source, index, period and endpoints reuse the sums and counts.

A batch holds at most 65,536 outputs. Each input costs 32 bytes for the
value and validity on host and device. Each complete tree node costs
another 16 device bytes. Each output costs 48 bytes including its packed
bounds and readback. A batch without inputs uses a 16-byte placeholder.
Under a device limit the batch shrinks until its input span and outputs
fit. All individual ranges must fit before any submissions. Automatic
placement has no price for this path.

## As-of joins

For example, find the last quote for each trade on the same venue.

```mojo
var matched = trades.lazy().join_asof(
    quotes.lazy(), on="time", by=["symbol", "venue"], strategy="backward"
)
```

The search keys must have the same dtype. Signed and unsigned integers
through 64 bits use exact integer distances, including across the sign
boundary. Date, Datetime and Duration use their stored ticks. Metal reads
Float16, Float32 and Float64 keys as bits. It compares floating distances
in software binary64 so a fractional tolerance and subnormal values keep
their meaning. Signed zeros tie. NaNs sort last, and a tolerance excludes
any match whose distance is NaN. At equal distances the higher key wins.

Ordered, non-null right keys without groups use the direct Metal search.
For groups, unsorted keys or missing right timestamps, the host prepares
a [stable index](../../dataframe_metal/asof_search_plan.mojo) with the
CPU library's bucket builder. Group columns can mix matching numeric,
Boolean, temporal and string dtypes. Categorical and string labels are
unified before grouping. Any null group component prevents a match.
For nearest searches, missing right timestamps can interrupt a run of
duplicates or prevent an exact match. Metal reads the same per-row
limits that the CPU library uses for those cases.

Metal searches up to 65,536 left rows at a time. With a finite device
budget the provider copies keys at their physical width to avoid page
rounding and reduces the batch size to fit. The right keys and group
bounds stay on the device across batches. A single left row must fit
alongside them. The limit covers device and host ticket buffers,
host gather positions, key validity, and any device group IDs in that
batch. The host gathers payload chunks as each batch finishes, preserving
left row order without a full column of match positions.

Indexed searches upload one Int32 ID per left row, two Int32 bounds
per group and, for nearest with missing right keys, one extra Int32
per retained right key. The budget includes staging for these arrays.
The host index, key permutation and result also need memory proportional
to input or output size. This path has no disk spill or automatic timing
estimate. A nonempty right input with no valid timestamps stays on CPU.
Each input must have fewer than 2³¹ − 1 rows. Grouped inputs must also
fit that limit together.

## Duplicate-key joins

A sorted equijoin can have a small input and a large result. For example,
128 rows on each side with the same key produce 16,384 matches. Their two
UInt32 row-index arrays occupy 131,072 bytes before gathering any columns.

With a finite device budget, the sorted path divides the pairs into
batches when both arrays cannot fit together. Materialized joins also use
batches above 65,536 pairs. Each pair needs eight bytes. A batch can
start partway through one key's matches. The host validates probe order,
duplicate order and unmatched rows across boundaries. It gathers one page
at a time into output column chunks, reusing the ticket arrays. Small
device batches share a page to avoid creating a chunk for every row.
The two host ticket arrays together use at most 512 KiB on this path.

For materialized joins on supported keys, the probe input can itself
exceed the device budget. When the build fits, the device encodes and sorts
it once. Each successive slice of the probe reuses that order. The host
restores global probe positions before gathering. Right joins probe from
the right. Full joins defer the unmatched build tail until all slices have
finished. Uniqueness validation still runs over the original inputs.

This route budgets for both UInt64 comparison planes per field, native
uploads and bitmaps, both build sort buffers, a probe slice, its scan
scratch and at least one output pair.

The planner also accounts for native inputs while encoding the build.
If that peak or the cost of keeping the build alongside one probe row
exceeds the device budget, the join can slice both inputs. For each probe slice
Metal visits build slices in reverse order, sorting each one and locating
matching ranges. A [temporary file](../../dataframe_metal/join_ranges.mojo)
holds the build positions for each slice with hits and a 20-byte link for
each matching probe and slice. Each probe keeps just one link in memory.
Reading those links restores ascending build order. The host gathers up
to 4,096 pairs at once and emits an unmatched probe only after checking
every build slice. The file closes before the next probe slice.

This path trades repeated sorting, disk I/O and additional launches for
bounded intermediate storage. It needs space for one probe slice's file,
at most four bytes per build row plus 20 bytes per probe in that slice
per build slice. Both input frames, the final columns and a full join's
matched build bitmap still need host memory. There is a UInt32 output
limit. See the
[batch boundary tests](../../tests/execution_modes/test_metal_equijoin_pairs.mojo)
and the [64 KiB join test](../../tests/execution_modes/test_metal_equijoin.mojo).

## Grouping join results

For an eligible inner join followed immediately by a grouped reduction,
the unlimited path reads both original inputs through row indices.
A finite device budget enables [paged replay](../../dataframe_metal/join_group_pages.mojo).
The same join windows used for materialized output produce validated
pairs in join order. A single page stays in memory. Larger selections
use two anonymous files, four bytes per match on each side. This is in
addition to any match-range file used during the join.

After the join releases its buffers, the host gathers just the referenced
keys and measurements from up to 4,096 pairs at a time. The page size
decreases with the budget and number of inputs. Each page updates the
same GPU group table, including exact Float32 sum bins. The earliest
position for each group is relative to the entire join. Replaying those
positions recovers the group labels in first-seen order.

Retained selections and grouped inner joins share the same reduction
kernels. A measurement can supply a sum, mean, minimum, maximum, count,
null count and length. The host divides the wide total by the valid
count for a mean. An all-null group has a null mean and null extrema.
A sum below its minimum count is null even when the mean is valid.

Int64 extrema require a second pass over the same rows. Metal first
finds the winning signed high words, then compares unsigned low words
only for matching high words. This can double page reads and uploads.
The second pass looks up existing groups and leaves counts and sums
unchanged. Ambiguous Float32 rounding, NaN payloads and signed-zero
ties follow the same CPU adjudication rules as ordinary grouping.

The first table has up to 64 slots. If that fills, the reducer clears the
partial state, doubles capacity and replays the input, up to the largest
table that fits alongside a page. Each table supports at most 65,536
distinct groups. If a larger table would exceed either limit, the host
partitions the tickets and runs a fresh table for each part.

A partition boundary uses a differing bit of an integer key or its
validity. Equal keys always go to the same child, including nulls.
This avoids splitting a sum across parts or merging rounded results.
Children record the original join position alongside both tickets,
using 12 bytes per pair when spilled. The smaller child runs first.
The host restores first-seen order by sorting one position per output
group. This also works when the total number of groups exceeds one
table's limit.

The joined row count must be less than Int32.max. The host needs both
input frames, the final results and their ordering, and disk space for
temporary tickets. Partitioning can repeat I/O and GPU uploads. While
splitting, the old files can coexist with both new ones. The budget
must still hold one table slot, one input page and dispatch metadata.

## Standalone grouping

When a finite budget blocks the ordinary group table or a full-table
retry, a direct numeric scan can reuse the paged reducer. It also retries
a table with more than 65,536 groups. The initial scan generates row
positions on demand. A split stores only the input row position, which
also determines first-seen order. Temporary files use four bytes per
row per spilled partition level. The internal `group_spill_bytes` timing
counter tracks those writes separately from join files.

This retry requires an accepted unfiltered group plan, one or two
Int32 or Int64 keys, and up to four direct Int32, Int64 or Float32
measurements in supported single-chunk host columns. It supports the
same summaries as the paged reducer when the ordinary planner accepts
them. The host holds the source and the final result. The device still
needs room for one page, one slot and dispatch metadata. Other layouts,
arithmetic errors and unsupported expressions retain their existing
behavior.

## Diagnosing a rejected readback

A live input mapping and a private copy can coexist with the original CPU
column. At zero `budget_headroom`, a host readback that needs temporary
storage can still fail even when the process has free memory. The caller can
keep using the original frame on CPU. A device operator can also synchronize,
recycle its private scratch and release the reservation before retrying a
readback. The released bytes become available to the query even when the
service keeps the allocation idle for a later query.

The [combined pressure test](../../tests/execution_modes/test_mojo_gpu_scratch_pool.mojo)
checks both limits, a rejected readback and a successful retry with the same
input owners. It also checks reuse on the next query. Physical footprint
can fluctuate independently of the query, so the test checks the headroom
calculation without requiring a particular change in OS-reported bytes.

### Measuring public counts

The [public count benchmark](../../benchmarks/metal/bench_public_counts.mojo)
filters nullable region labels by prefix, then keeps scores above 50 and
counts total, valid and missing UInt64 readings. The text column has two
unequal chunks. Every second or every 32nd row gets the prefix before
nulls are applied. The benchmark checks each answer against a CPU result
and independently derived counts. Inputs start in host memory.

```sh
pixi run --locked python scripts/build_package.py --output build/placement-package --provider metal
pixi run --locked mojo build -O3 -j 1 --target-accelerator=metal:1 -I build/placement-package benchmarks/metal/bench_public_counts.mojo -o build/bench-public-counts
unset DATAFRAME_ACCEL_MEMORY_LIMIT
for pass in 1 2; do
    for rows in 16384 262144 1048576; do
        for stride in 2 32; do
            DATAFRAME_HANDOFF_CALIBRATION='' DATAFRAME_THREADS=4 build/bench-public-counts "$rows" "$stride" 10
        done
    done
done
```

The M1 Mac mini ran macOS 26.5.2, Mojo 1.3.0 (421b1046) and four CPU
workers. Both passes used the same package at `bf62c97`. Each process
rotated the first route per round. The table shows median elapsed
milliseconds for 20 serial measurements per cell, excluding round zero
in each process. The first forced Metal call in each process took 39.4 to 60.6
ms. This includes initial GPU setup after the CPU reference run.
The timer covers collection through the final host answer. Input
construction, validation and profiling run outside it.

| Rows | Stride | Selected | CPU | Auto | Metal | Metal 1 MiB | Split |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 2 | 3,155 | 0.159 | 0.146 | 1.851 | 1.853 | 2.142 |
| 16,384 | 32 | 197 | 0.151 | 0.145 | 1.845 | 1.827 | 1.996 |
| 262,144 | 2 | 50,552 | 0.707 | 0.696 | 3.102 | 7.639 | 5.197 |
| 262,144 | 32 | 3,160 | 0.639 | 0.635 | 3.104 | 7.685 | 3.116 |
| 1,048,576 | 2 | 202,245 | 1.969 | 1.988 | 7.239 | 26.352 | 14.764 |
| 1,048,576 | 32 | 12,639 | 1.839 | 1.768 | 7.213 | 26.261 | 6.288 |

**Split** collects the score and reading columns after the Metal text
filter and runs the remaining filter and counts on CPU. The other
routes request the entire query in one call. Automatic placement
reported `missing_calibration` with zero launches. CPU execution was
faster than either forced Metal path for every input here. These
measurements do not set a placement threshold.

The largest input produced the following device counters. For split,
only the first collection uses Metal. The peak is the maximum logical
reservation within a scope, separate from process footprint.

| Route | Completed launches | Waits | Upload bytes | Download bytes | Peak bytes |
|---|---:|---:|---:|---:|---:|
| Metal, either stride | 6 | 4 | 20,316,492 | 1,032 | 15,467,952 |
| Metal 1 MiB, either stride | 90 | 60 | 20,321,184 | 1,184 | 1,048,570 |
| Split, stride 2 | 6 | 4 | 15,876,123 | 1,813,948 | 10,934,061 |
| Split, stride 32 | 6 | 4 | 15,876,123 | 128,736 | 10,091,453 |

For the large input, combining the filters cut readback at both
selectivities. It took less time than split with frequent matches and
more time with sparse matches. The combined query uploads score data
across the whole input. The split query only gathers scores for rows
that passed the prefix test. The 1 MiB cap traded lower reservations
for more windows and waits.

### Base64 decoding

The decoder processes contiguous String or Binary chunks in row windows.
For a window with N rows and B source bytes, it reserves 8 × (N + 1)
bytes for input offsets, at least one byte for the input payload and
8 × N bytes on both host and device for decoded lengths. The output
buffer on each side holds at most 3 × floor(B / 4) bytes, with a
one-byte minimum on the device. The host compacts the decoded spans
into the final Binary column and applies validity. A malformed row
raises in strict mode and becomes null otherwise.

Each quartet consumes at least four bytes even when whitespace is
present. Rounding the input offsets down to quartet boundaries gives
nonoverlapping output spans without an additional sizing kernel. One
row must fit the budget. All chunks are checked before the first launch.
