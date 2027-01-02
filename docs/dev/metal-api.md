# CPU API and Metal execution audit

Start with the inventory of public names, which
`python3 scripts/metal_api.py build/api.json` writes to
`build/metal-api-inventory.md` after `pixi run docs-check`. Locate a call there,
then check the whole query against the table below. For example,
`Series.sum()` is eager, `col("price").sum()` builds an expression, and
`frame.lazy().select(col("price").sum()).profile(accelerator=MetalRuntime())`
can show whether a particular sum actually used the GPU. A supported sum
does not imply a supported projection, dtype, grouping key or input layout.

## How the inventory was built

The original baseline was `c4a16fc` on Apple M1 with Mojo 1.3.0.
[#2373](https://github.com/randyzwitch/dataframe_mojo/pull/2373) brought
the initial audit and the associated provider changes into `main`.
The generator uses the [API reference](../../scripts/api_docs.py) export
rules, including operators, constructors, overloads, selectors and dtype
aliases. Provider-only methods appear in this guide separately. The generator
joins names to an explicit list of provider routes. A route applies to a
family of overloads with explicit exclusions, such
as ordered versus positional row numbers and keyless versus keyed joins. Use the CSV to
investigate a specific signature. The generated inventory includes a
digest of the sorted signature and route rows. Changing a parameter type
or default now requires review even when all counts stay the same.
A new operation on an existing lazy namespace starts as **Unmatched**
until its route is reviewed. An unknown owner or stale rule fails generation.
The inventory is a source audit. It cannot substitute for execution tests.
Public optimizer and handoff checks run separately.

On a fresh checkout, `--check` compares the exported signatures, route
assignments and category counts with the review recorded below. It also
checks the full local inventory if one exists. Generate it first to browse
the routes and export a CSV of individual signatures.

```sh
pixi run --locked docs-check
pixi run --locked python scripts/metal_api.py build/api.json --csv build/metal-api.csv
pixi run --locked python scripts/metal_api.py build/api.json --check
```

When a signature or route changes, review the CSV and the provider gates,
then update the counts and copy the SHA-256 comment from the generated
inventory into this guide. Keep the full generated files under `build/`.

## Reading the results

<!-- Ordered signature and route inventory SHA-256 6a86c73e7bf26e2b3b0674c8e2fb8c76393392f77997d53eb23b0d47ede6c55a -->

The reviewed API includes 1,970 signatures and aliases across 1,460
qualified names. The classification is per signature. A single supported
argument combination qualifies a signature for a conditional route.

| Classification | Count | What to expect |
|---|---:|---|
| Conditional | 708 | At least one shape can reach Metal. Check the dtype, input layout, row and memory limits, and surrounding plan. |
| Eager | 747 | No public device request on this call. This includes LazyFrame.describe, which collects internally. |
| Host | 375 | Includes I/O, storage, opaque callbacks, and operations that change metadata or layout. |
| Planning | 134 | Builds or inspects expressions, types or plans. |
| Dispatch | 6 | Requests an engine or profiles execution. |

Of the 15 string overloads added in [#2387](https://github.com/randyzwitch/dataframe_mojo/pull/2387),
ten are eager Series methods. Three predicate overloads can run on
Metal when both arguments are direct UTF-8 columns. For example,
`col("body").str().starts_with(col("part"))` compares each row with its
own prefix. Suffix checks and `contains(col("part"), literal=True)` work
the same way. A null on either side gives a null result. A filter drops
these rows even when the predicate is negated.

The [row matcher](../../dataframe_metal/row_text.mojo) accepts a single
projection or filter over a frame with raw UTF-8 arrays. Filters require
flat payloads. Chunks can start at different rows. Each source value may
use up to 65,536 bytes and each pattern up to 256. The device compares
bytes in batches of at most 65,536 rows and 8 MiB, returning one flag per
row. The host applies validity, gathers filtered rows in input order and
reserves four ticket bytes per input row for a filter. Automatic placement
has no cost estimate.

With `contains(col("part"))`, each row chooses a regular expression.
The host compiles a table of up to 128 distinct live patterns per plan,
with up to 4 MiB of bytecode in total. The existing 64-instruction
limit applies to each compiled program. [Fixed repetitions and choices](#compiled-regex-programs)
can use a compact table instead. Metal selects the program for each row
and returns one byte per result. Invalid syntax gives a null when
`strict=False`. Strict errors, valid programs outside the supported
subset and tables over either limit go to the CPU before any launch.

The two expression overloads for replacement can read a different value
from each row. For example, `col("body").str().replace_all("x", col("name"))`
uses a fixed nonempty literal. The pattern and each replacement may use
up to 256 bytes. Metal finds non-overlapping matches. The host inserts
the corresponding UTF-8 bytes, propagating nulls even on rows without a
match. Source and replacement chunks can have different boundaries.
The existing 1 MiB expansion bound per window uses the widest replacement
in the input.

For a fixed regex such as `replace_all("(a+)", col("template"))`,
the host parses the row templates and requests only the capture groups
they reference. Metal finds the non-overlapping matches and captures.
The host expands each template with those spans, preserving nulls,
optional groups, named references and escaped dollars. The same
64-instruction program limit and 256-byte input pattern and template
limits apply. Empty literal patterns also use this path. Computed
replacement expressions and unsupported programs stay on CPU.

The three new overloads of `list` in [#2406](https://github.com/randyzwitch/dataframe_mojo/pull/2406)
can construct a list from two direct Int32 columns on Metal. Pass two names,
two expressions, or a list of expressions. For example, `list("x", "y")`
always produces two elements per row, including a null element for a
missing value. The existing gather kernel requires unchunked inputs of
at most 1,048,576 rows. Two List(Int32) columns can also form a pair,
with up to 4,194,304 stored Int32 elements across both operands. The
host builds the outer pairs and inner offsets. Metal gathers the leaf
values and their validity. The result preserves null lists, empty lists
and null elements separately. With no leaf values no launch is needed.
Mixed depths, wider pairs and other arities stay on CPU.
The changes to 17 existing signatures for `iter_rows`, `pivot` and
`value_counts` leave their execution categories unchanged.

The host tests in [#2243](https://github.com/randyzwitch/dataframe_mojo/pull/2243)
cover seven callback overloads, frame clearing and column insertion, list
offset construction and fixed-array retagging. A CPU result with no device
submission is expected for these standalone operations. Arithmetic on Float64 logarithms,
arbitrary regexes, general zoned calendar operations,
unrestricted device-resident pipelines and spilling arbitrary grouped expressions remain
outside the verified routes.

## What can reach a kernel

The [public lazy entry points](../../dataframe/lazy_api.mojo) pass eligible
regions through the [provider](../../dataframe_metal/provider.mojo).
[Handoff](../../dataframe_metal/handoff.mojo) checks the shape of each
region. SQL, selectors and shorthand expressions can lower to these same
regions. No separate coverage is implied by an additional spelling.
The tests linked below are representative contracts for each family.

The table uses *device tensor exchange* for passing existing device
allocations between libraries. To send a CPU feature matrix to a Metal
consumer, [export a DLPack copy](feature-matrix.md#metal-dlpack-export).
The provider allocates a new buffer. In the reverse direction,
[import a synchronized Metal buffer](feature-matrix.md#metal-dlpack-import)
into owned dataframe columns. A snapshot can also
[export selected float columns](feature-matrix.md#exporting-resident-columns)
as a column-major copy after filtering out missing observations. These interfaces do not share existing allocations.

| Workload | Candidate shape | Common boundary | Planner and test |
|---|---|---|---|
| Row filtering | Native Int32, Int64 and Float32 comparisons accept matching typed literals on either side. Supported Boolean predicates. Null-aware comparisons, numeric membership in eligible reductions and bounded compound predicates | General regex, arbitrary callbacks, unrepresentable literals, unsupported layouts | [Filter](../../dataframe_metal/row_filter_plan.mojo) · [tests](../../tests/execution_modes/test_metal_row_filter.mojo) |
| Derived features | Bounded arithmetic, casts, fills, clipping and conditional expressions feeding compatible reductions | General materialized value projections, arbitrary math functions, host-defined functions | [Typed expressions](../../dataframe_metal/typed_expression_plan.mojo) · [tests](../../tests/execution_modes/test_metal_expression_trees.mojo) |
| Grouping and aggregation | Compatible numeric bundles, up to four native keys or one or two [string keys](#grouping-on-utf-8-labels), 65,536 groups per table with [partitioned retries](metal-memory.md#standalone-grouping) for eligible numeric scans | Grouping sets beyond the bounded Int32 route, excessive group counts, unsupported output mixtures | [Grouping](../../dataframe_metal/group_plan.mojo) · [tests](../../tests/execution_modes/test_metal_grouped_reductions.mojo) |
| Float64 logarithms | `log()`, `log(base)`, `log10()` or `log1p()` of a native column with optional negation and absolute value on either side. | Approximate result. Tests check two units in the last place and IEEE special cases. | [Exponent sweep](../../tests/execution_modes/test_metal_double_projection.mojo) |
| Float64 projection | Add, subtract, multiply or divide two native Float64 columns, or apply negation, absolute value, sign, floor, ceiling, truncation or zero-place rounding to one. | One expression over at most two columns and Float64 literals. The device computes on UInt64 encodings. Host code combines validity masks. | [Bit-level comparisons](../../tests/execution_modes/test_metal_double_projection.mojo) |
| Float64 summaries | [Sums, means, counts, extrema and positions](#float64-sums-and-means), including bounded arithmetic and filters | Mixed dtypes, unsupported expressions or order-sensitive totals | [Planner](../../dataframe_metal/double_reduce.mojo) · [tests](../../tests/execution_modes/test_metal_double_reduce.mojo) |
| Float64 and ordering | Direct binary64 comparisons, ordered positions, exact distinct and supported grouped means | Arbitrary grouped expressions and mixed-precision arithmetic | [Ordered](../../dataframe_metal/ordered_plan.mojo) · [tests](../../tests/execution_modes/test_metal_float64_selection.mojo) |
| Statistics | Native variance and standard deviation with [bounded mixed filters](metal-memory.md#filtered-variance-and-standard-deviation) and checked CPU finishing where needed | Unsupported grouped quantile shapes, general covariance and correlation expressions, nonfinite or unstable inputs | [Moments](../../dataframe_metal/moment_plan.mojo) · [tests](../../tests/execution_modes/test_metal_moments.mojo) |
| Cardinality | Exact distinct counts with bounded group/value tables and explicit null policy | Unsupported duplicate keys, other sketch types and excess capacity | [Distinct](../../dataframe_metal/distinct_plan.mojo) · [tests](../../tests/execution_modes/test_metal_distinct.mojo) |
| Ordering | Native integer, floating, temporal and Boolean sort keys. Filtered Top-K has narrower limits than general sorting | Raw text keys, unsupported comparators or ticket limits | [Sort](../../dataframe_metal/general_sort_plan.mojo) · [tests](../../tests/execution_modes/test_metal_general_sort.mojo) |
| Joins | Matching supported equality keys on two frame scans for inner, left, right, full and [membership joins](metal-memory.md#semi-and-anti-joins) | Nested as-of grouping keys, oversized cross joins and unsupported expression keys. Output size can dominate memory | [Equijoin](../../dataframe_metal/equijoin_plan.mojo) · [tests](../../tests/execution_modes/test_metal_equijoin.mojo) |
| Sequential features | Integer fixed-row sums and means, plus [Float16, Float32 and Float64](metal-memory.md#floating-point-rolling-sums-and-means) including multi-level windows. [Native rolling extrema](#rolling-minimum-and-maximum). [Native rolling order statistics](#rolling-medians-quantiles-and-ranks) on fixed rows or sorted clocks. | General partitioning, arbitrary calendar windows and weights | [Rolling](../../dataframe_metal/row_rolling_plan.mojo) · [fixed tests](../../tests/execution_modes/test_metal_row_rolling.mojo) · [time tests](../../tests/execution_modes/test_metal_rolling_by.mojo) |
| Reusing data | Eligible UTF-8, binary, numeric and null tests can share a selection for [numeric summaries](metal-memory.md#text-filtered-summaries) directly. Compatible filters and projections can also feed retained reductions. Explicit snapshots also support repeated queries | Arbitrary chains, incompatible layouts and general reuse across separate collections | [Retention](../../dataframe_metal/retained_placement.mojo) · [tests](../../tests/execution_modes/test_metal_retained_groups.mojo) |
| Text, temporal and nested data | Plain and dictionary-backed string grouping, bounded raw UTF-8 filters and lengths, binary byte sizes, gathering eligible payloads, separate fixed-width embedding search | General string transforms, arbitrary nested transformations and geospatial expressions | [Dictionary](../../dataframe_metal/dictionary_group.mojo) · [embedding tests](../../tests/execution_modes/test_metal_embeddings.mojo) |
| Exchange and large inputs | Host Arrow interchange, CPU file scans, mapped native buffers, bounded device allocations, [disk-backed sort merges](metal-memory.md#device-limited-ordering), [join ranges](metal-memory.md#duplicate-key-joins) and [standalone numeric groups](metal-memory.md#standalone-grouping) | Sharing existing device allocations, spilling arbitrary grouped expressions and general out-of-core GPU plans | [Arrow](arrow.md) · [memory scopes](metal-memory.md) |

For equality joins on ordinary String columns, the host assigns IDs by
exact UTF-8 bytes across both inputs. Metal matches the IDs. Empty strings
match each other, nulls never match and labels with different Unicode
normalization forms remain distinct. Mixed plain and dictionary chunks
use the same path. A bounded join can reuse IDs from the build or from a
probe slice across several windows. Automatic placement has no price for this encoding
step. See [join memory limits](metal-memory.md#string-join-keys).

For a semi or anti join, the keys can have different names and each
pair must have the same supported dtype. An Int32 or Int64 key alone
uses a bounded hash table. Other supported combinations use sorted
membership. This includes tuples of native integers, floating-point
numbers, Boolean columns and strings. For example,
to keep just the observations for a known instrument and trading day,
join on both columns.

```mojo
var known = observations.lazy().join(
    instruments.lazy(), on=["instrument", "day"], how="semi"
)
```

A null in either key prevents a match. Use `how="anti"` to keep rows
without a match. Repeated reference keys never multiply the output.
The [membership tests](../../tests/execution_modes/test_metal_semijoin.mojo)
exercise both preserved sides, independent chunk boundaries, signed
zeros, NaNs, nullable keys and different dictionary encodings.
Sorted membership has no automatic estimate. Raw text and repeating
key buffers remain on the CPU.

### Grouping on UTF-8 labels

Group by one or two String columns, including a mix of plain and
dictionary-encoded labels. For example, use
`sales.lazy().group_by("city", maintain_order=True).agg([col("units").sum()])`.
The host assigns Int32 IDs to plain labels across all chunks at execution
time. Equal UTF-8 bytes share an ID. Empty strings, nulls and different
Unicode normalization forms stay distinct. Metal selects the groups and
computes eligible counts, integer sums and means, and numeric extrema.
The host restores the original labels.

Each key supports up to 65,535 non-null labels. Excess cardinality
requires CPU replay. A plain key also needs a host code vector proportional
to its row count and a lookup table proportional to distinct label bytes.
Complete dictionaries retain their existing code path. File scans and
decoding occur on the CPU.

## Additional shapes under review

| Public operation | What runs where | Boundary |
|---|---|---|
| Numeric filters and projections | Float32 classification predicates [#1979](https://github.com/randyzwitch/dataframe_mojo/pull/1979) and a standalone single-source Float32 feature [#1984](https://github.com/randyzwitch/dataframe_mojo/pull/1984) execute on Metal | Fused operations have different acceptance rules. The classification measurements in [#1983](https://github.com/randyzwitch/dataframe_mojo/pull/1983) favor CPU at the measured size. |
| Dates and timestamps | Metal compares typed ticks [#1972](https://github.com/randyzwitch/dataframe_mojo/pull/1972), sorts temporal keys [#1981](https://github.com/randyzwitch/dataframe_mojo/pull/1981) and extracts one calendar or clock field [#1986](https://github.com/randyzwitch/dataframe_mojo/pull/1986) | Match units and zones for predicates. Extraction accepts one native span and [bounded timezone tables](#named-time-zones). |
| Text filters | Raw UTF-8 literal prefix, suffix and containment use device byte comparisons [#1975](https://github.com/randyzwitch/dataframe_mojo/pull/1975). Dictionary predicates [#1976](https://github.com/randyzwitch/dataframe_mojo/pull/1976) evaluate labels on CPU and match codes on Metal. | Raw patterns have a 256-byte limit. The dictionary path caps labels at 4,096 and label bytes at 1 MiB. Categorical predicates only support prefix and suffix. |
| Global median and quantile | Metal identifies one or two positions and CPU interpolates [#1973](https://github.com/randyzwitch/dataframe_mojo/pull/1973) | The initial version accepts one Int32, Int64, Float32 or Float64 column. See the multi-column extension below. |
| Full join | The device produces left-outer matches. The host appends unused right rows and gathers payloads [#1980](https://github.com/randyzwitch/dataframe_mojo/pull/1980). | The default coalesced form [#1988](https://github.com/randyzwitch/dataframe_mojo/pull/1988) takes the unmatched suffix from the right key. Match fan-out and host tickets can dominate memory. Calibration can count both matched pairs and unmatched rows exactly for one to four fixed-width keys with at most 4,096 rows per input. Larger full joins have no automatic price. |
| Sequence features | Integer cumulative count and sum [#1982](https://github.com/randyzwitch/dataframe_mojo/pull/1982), numeric lag and lead [#1985](https://github.com/randyzwitch/dataframe_mojo/pull/1985), and stable ticket sorting for ordinal ranks [#1987](https://github.com/randyzwitch/dataframe_mojo/pull/1987) | Direct shifts require Int32, Int64 or Float32. Numeric and null literal fills [#2061](https://github.com/randyzwitch/dataframe_mojo/pull/2061) apply to vacated positions. Nonliteral fills decline. Null-skipping shifts require a nonzero offset and no fill. Ordinal rank scatters on the host. Grouped windows remain separate. |
| Repeated queries | Explicit snapshots can retain mapped numeric owners [#1969](https://github.com/randyzwitch/dataframe_mojo/pull/1969) and evaluate repeated paired Int32 statistics [#1947](https://github.com/randyzwitch/dataframe_mojo/pull/1947). The lazy path [#1989](https://github.com/randyzwitch/dataframe_mojo/pull/1989) also accepts one common Int32 pair and optional compatible filters. | Snapshot operations have a restricted expression set and can raise on unsupported input. |
| Feature exchange | Dense Float32/64 matrices [#1967](https://github.com/randyzwitch/dataframe_mojo/pull/1967) and read-only CPU DLPack export [#1968](https://github.com/randyzwitch/dataframe_mojo/pull/1968) can share eligible host buffers. Embedding search accepts row-major Float32 matrices [#1970](https://github.com/randyzwitch/dataframe_mojo/pull/1970). | Nulls, layout and conversion policy determine materialization. The CPU exporter shares eligible host storage. The [Metal exporter](feature-matrix.md#metal-dlpack-export) copies a dense matrix into an independent Metal buffer. |
| Limited memory | Eligible row filters [#1971](https://github.com/randyzwitch/dataframe_mojo/pull/1971) retry with smaller device windows and gather the original payload on the host. | An input-sized host ticket list can still be required. A device allocation limit does not bound process memory. |
| Expression ordering | Direct single-key Expr.sort and Expr.arg_sort reuse stable ticket sorting [#1991](https://github.com/randyzwitch/dataframe_mojo/pull/1991). Aliases and original row positions are retained. | One ungrouped key. |
| Text lengths | Direct str().len_chars(), str().len_bytes() and bin().size("b") projections read offsets on Metal [#1992](https://github.com/randyzwitch/dataframe_mojo/pull/1992). String lengths are Int64. Binary byte size is UInt32. | Plain contiguous offsets storage only. Views, dictionary codes and binary size units other than b decline. |
| Bounded text windows | UTF-8 filter and length paths split oversized input spans after preflighting all chunks [#1995](https://github.com/randyzwitch/dataframe_mojo/pull/1995). Byte-only lengths avoid text payload transfer. | Device buffers and length staging are bounded. Final host results and gathered tickets may still scale with rows. |
| Integer bit counts | Six per-row population, zero, leading and trailing bit counts use native signed or unsigned 8-, 16-, 32- and 64-bit storage [#1993](https://github.com/randyzwitch/dataframe_mojo/pull/1993). Results are UInt32. | Direct projections only. Int128, floating inputs and mismatched placement remain outside this route. |
| Horizontal features | Direct horizontal sum/min/max use two same-width Int32 or Int64 columns [#1994](https://github.com/randyzwitch/dataframe_mojo/pull/1994). | Sum honors its null policy and reports checked overflow for CPU adjudication. No automatic profile is supplied. |
| Multiple quantiles | Direct bundles of median and quantile expressions support all 13 native numeric sort widths [#1996](https://github.com/randyzwitch/dataframe_mojo/pull/1996). CPU finishes interpolation. | Outputs sharing one input reuse sorted tickets and download distinct requested positions [#2001](https://github.com/randyzwitch/dataframe_mojo/pull/2001). Decimal, Boolean and grouped summaries decline. |
| Filtered Top-K | Stable selection of up to 1,024 rows by one integer through 64 bits, floating-point or temporal key. [Snapshots](metal-resident.md#repeated-summaries-and-ranking) share the same order. NaN payloads and signed zeros survive the gather. In a lazy sort followed by a slice, inspect the [TOP_K profile row](../../tests/execution_modes/test_metal_topk.mojo) for ranking. The final slice applies the offset on the host. | This adds no automatic timing estimate. |
| Numeric filters and missing values | [Packed selection feeding mixed counts](metal-memory.md#counting-after-a-numeric-filter) over text, wide numeric or nested parent fields. | Uses the native row-filter limits. A temporal literal must match the input type exactly. |
| Text and missing values | [Text, binary and numeric matches plus null checks](metal-memory.md#combining-text-matches-and-missing-values) feeding direct counts over mixed input types. | Up to 16 predicate results in addition to the validity inputs. Individual filter limits still apply. |
| Public missing-value counts | [Direct counts and null tests](metal-memory.md#counting-missing-values) on up to 16 validity inputs, including nested parent rows and mixed column types. | [Tests](../../tests/execution_modes/test_metal_validity_summary.mojo) cover slices, chunks, budgets and automatic placement. Computed values need another plan. |
| Resident null filters | [Missing and present values](metal-resident.md#filtering-on-missing-values) on direct fields of every snapshot type. | Tests use validity metadata. Numeric rankings still need a supported key. |
| Resident row counts | [Direct length, count and null count](metal-resident.md#counting-rows-and-missing-values) for every snapshot layout, with optional filtering. | Uses the validity bitmap or text directory with [bounded count windows](metal-resident.md#counting-under-a-memory-limit). Computed expressions keep their own reduction limits. |
| Resident text filters | [Snapshot filtering](metal-resident.md#filtering-resident-text) uses packed String and Binary buffers for selection, pages, numeric Top-K and [shared summaries](metal-resident.md#sharing-a-selection-across-summaries). | Up to 16 terms with AND, OR and NOT. With a finite budget the live masks and largest summary buffer must fit for one window. |
| Resident selection indices | `ResidentFrame.selected_indices()` returns selected original row positions in source order [#1998](https://github.com/randyzwitch/dataframe_mojo/pull/1998). Unfiltered snapshots return identity indices without a launch. | Opt-in resident methods are outside the CPU inventory. |
| Rolling extrema | Fixed-size `rolling_min` and `rolling_max` [#2000](https://github.com/randyzwitch/dataframe_mojo/pull/2000) scan valid values in trailing or centered windows. | A single signed or unsigned integer field through 64 bits [#2006](https://github.com/randyzwitch/dataframe_mojo/pull/2006) with an unweighted width from 1 to 2,147,483,647 rows. |
| Join followed by grouping | [Bounded match replay](metal-memory.md#grouping-join-results) feeds a common GPU group table and preserves first-seen key order. | Non-streaming inner joins, one or two Int32 or Int64 grouping keys, and up to four Int32, Int64 or Float32 fields for sum, mean, minimum, maximum, count, null count and length. Oversized selections are partitioned by key. One table and its input page must fit. |
| As-of joins | Metal searches ordered right keys for backward and forward matches [#2002](https://github.com/randyzwitch/dataframe_mojo/pull/2002) and nearest matches [#2010](https://github.com/randyzwitch/dataframe_mojo/pull/2010) with optional tolerance [#2004](https://github.com/randyzwitch/dataframe_mojo/pull/2004). The host gathers payloads. | One signed or unsigned integer through 64 bits, Float16, Float32, Float64, Date, Datetime or Duration search key. See [grouped and unordered inputs](metal-memory.md#as-of-joins) for nulls, stable indexing and storage. |
| Tied ranks | Metal sorts tickets. Host tie detection and scatter implement average, dense, minimum and maximum ranks [#2003](https://github.com/randyzwitch/dataframe_mojo/pull/2003). | One eligible key. Ties use CPU equality, including NaNs and signed zeros. |
| Boolean text features | A direct literal prefix, suffix or containment projection returns nullable Booleans [#2005](https://github.com/randyzwitch/dataframe_mojo/pull/2005). Decoded string filters retain the dictionary in placement probes [#2009](https://github.com/randyzwitch/dataframe_mojo/pull/2009). | Dictionary code matching applies to filters. General regex remains on CPU. |
| Mixed resident summaries | A snapshot can combine different ordered Int32 pairs with ordinary summaries [#2007](https://github.com/randyzwitch/dataframe_mojo/pull/2007). | Each pair group evaluates its own predicates. The lazy route still requires a common pair. |
| Float32 math | [#2008](https://github.com/randyzwitch/dataframe_mojo/pull/2008) adds square root, exponential and natural log to eligible Float32 projections. | Approximate finite math. Some subnormal inputs and finite exponential arguments outside ±80 trigger CPU evaluation. Explicit bases have separate checks below. |
| Distinct masks | Stable GPU sort tickets and CPU equality produce duplicate, unique and first or last distinct masks [#2011](https://github.com/randyzwitch/dataframe_mojo/pull/2011). | One direct expression. Nulls form one group. Whole-frame duplicate removal remains separate. |
| Differences and running extrema | Direct integer differences [#2012](https://github.com/randyzwitch/dataframe_mojo/pull/2012) and forward or reverse cumulative min/max [#2013](https://github.com/randyzwitch/dataframe_mojo/pull/2013) preserve nulls. | One Int32 or Int64 field. Difference overflow requests CPU evaluation. The hierarchical extrema scan allocates input-sized device storage and a host result. |
| Frame masks | Frame-level duplicate and unique masks use Metal sorting for eligible tuples and CPU equality for groups [#2016](https://github.com/randyzwitch/dataframe_mojo/pull/2016). | The planner recognizes the exact row-count comparison. Other window predicates and arbitrary thresholds decline. |
| Boolean rows | Direct two-column Boolean any/all [#2017](https://github.com/randyzwitch/dataframe_mojo/pull/2017) support three-valued logic and explicit ignore-null identities. | Two Boolean columns. Numeric truthiness remains on CPU. |
| NaN filtering | Float32 drop_nans [#2018](https://github.com/randyzwitch/dataframe_mojo/pull/2018) keeps nulls and drops rows with a NaN in a selected column. | Each selected column uses both a classification and a validity test in the bounded predicate program. |
| Vector features | Two Float32 arrays [#2019](https://github.com/randyzwitch/dataframe_mojo/pull/2019) or two uniform lists [#2020](https://github.com/randyzwitch/dataframe_mojo/pull/2020) support inner product, distance and cosine. | Equal widths of 1–4,096. Parent nulls propagate. Ragged inputs, nullable children and chunked parents decline. Exceptional values can require CPU evaluation. |
| UTF-8 predicates | Compare a direct column with a right-hand literal or test membership in a string list in a filter or Boolean projection [#2023](https://github.com/randyzwitch/dataframe_mojo/pull/2023). | At most 256 bytes including membership length prefixes. Null-safe inequality includes missing rows. Separate routes for literal branches and fills are described below. |
| Ordered payloads | Stable GPU ordering with host gather for sort, top or bottom K, ordered first or last, and single-key min_by or max_by [#2024](https://github.com/randyzwitch/dataframe_mojo/pull/2024). | One projected payload and direct sortable keys. Skipping null payloads can require all tickets. Packed min_by and max_by keys decline. |
| Directional fills | Forward or backward runs use a Metal prefix scan of valid positions and host gather [#2028](https://github.com/randyzwitch/dataframe_mojo/pull/2028). | Direct non-nested fields with ordinary validity buffers. Each column needs a packed bitmap, a UInt32 ticket per row, tile totals and host staging. Other frame strategies have no dedicated route. Public frame fills also require [#2042](https://github.com/randyzwitch/dataframe_mojo/pull/2042). |
| Deduplication | Stable sorted tickets and host equality implement first, last, any or none for frame unique, and direct unique, unique_counts and mode [#2029](https://github.com/randyzwitch/dataframe_mojo/pull/2029). | Direct sortable keys without separate order_by. Counts follow first appearance. All modes are sorted with null last. Host winner storage grows with input size. Public frame unique also requires [#2042](https://github.com/randyzwitch/dataframe_mojo/pull/2042). |
| Calendar and clock fields | ISO week and year, ordinal day, days in month, leap-year flag, century, millennium, subseconds, date and time [#2032](https://github.com/randyzwitch/dataframe_mojo/pull/2032). | Direct single-field projection on a native column. Date and Time results retain their logical dtype. Zoned timestamps support field extraction. Month boundaries preserve the input dtype. |
| Binary predicates | The device compares bytes for starts_with, ends_with and contains [#2033](https://github.com/randyzwitch/dataframe_mojo/pull/2033). | Byte lists and UTF-8 literals up to 256 decoded bytes. Matches never require valid UTF-8 in the input. |
| Lists and arrays | Metal reads bounded offset windows for len, get, first or last [#2034](https://github.com/randyzwitch/dataframe_mojo/pull/2034). | Child gather and parent validity remain on CPU. Null parents and out-of-range list indices return null. Strict array bounds errors go to the binder. |
| Category lengths | The CPU measures each dictionary label once. Metal looks up byte or scalar length from the codes [#2035](https://github.com/randyzwitch/dataframe_mojo/pull/2035). | Fixed dictionaries up to 4,096 labels and 1 MiB per chunk. Transfers include the code column and length table. |
| Float32 transforms | Direct sin, cos, tanh and log1p [#2037](https://github.com/randyzwitch/dataframe_mojo/pull/2037). | Finite sin and cos arguments must be within eight radians of zero. Subnormal inputs and larger angles need CPU adjudication. These operations have a sampled accuracy check. |
| Rolling order statistics | [Local Int32 selection](https://github.com/randyzwitch/dataframe_mojo/pull/2038) and [indexed native windows](../../tests/execution_modes/test_metal_rolling_extrema.mojo). | The device selects values or tie ranges. Host code interpolates or resolves seeded random ties. Weighted windows and unseeded random ranks stay on CPU. |
| Peaks | Strict comparisons with both neighbors on native Int32 data [#2039](https://github.com/randyzwitch/dataframe_mojo/pull/2039). | One direct field with three-valued null semantics and zero beyond either end. |
| Duration | Whole days through nanoseconds from millisecond, microsecond or nanosecond ticks [#2040](https://github.com/randyzwitch/dataframe_mojo/pull/2040). | One native Duration column. Negative fractions truncate toward zero. Int64 conversions follow CPU overflow behavior. |
| Case conversion | Unicode uppercase and lowercase on plain UTF-8 columns. | Host validation reads valid bytes. Views and dictionaries decline. Lowercase follows Mojo 1.3 String.lower(), including σ at the end of a word. ASCII uses a fixed-width path. Lowercase also uses that path for Latin-1 and unified ideographs. Otherwise the device reserves two slots per byte for lowercase and three for uppercase, then the host compacts output. Regenerate the scalar branches with `pixi run python scripts/generate_metal_case.py` after changing Mojo. |
| Integer masks | Direct complement, masks with a same-type or default Int64 literal and shifts by a nonnegative literal [#2044](https://github.com/randyzwitch/dataframe_mojo/pull/2044). | Native signed and unsigned widths from 8 to 64 bits. The common type governs masks. UInt64 with Int64 requires Int128 and declines. A literal shifted by a column is unsupported. |
| Horizontal mean | Two Int32 columns with either null policy [#2046](https://github.com/randyzwitch/dataframe_mojo/pull/2046). | The host reconstructs exact Float64 output from the GPU half sum and a remainder bit. |
| Month boundaries | Month start and end preserve time of day [#2047](https://github.com/randyzwitch/dataframe_mojo/pull/2047). | Date or Datetime. Zoned inputs require a bounded transition table with room for a 34-day margin. |
| Bitwise reductions | AND, OR and XOR over one native integer column [#2048](https://github.com/randyzwitch/dataframe_mojo/pull/2048). | At most 4,096 occupied or empty partials per chunk. Host combination skips empty lanes. |
| Null presence | Direct has_nulls reuses validity counts [#2049](https://github.com/randyzwitch/dataframe_mojo/pull/2049). | A plain column and the exact comparison of null count against zero. Empty input returns false. |
| Float32 angles and logarithms | Degrees, radians and base-10 logarithm [#2050](https://github.com/randyzwitch/dataframe_mojo/pull/2050). | Explicit base 10 and log10 share one expression. See the additional logarithm bases below. |
| Indexed binary bytes | Direct signed byte positions [#2051](https://github.com/randyzwitch/dataframe_mojo/pull/2051). | Device windows upload raw byte spans. Host finishing distinguishes null input, strict bounds errors and null-on-error requests. |
| UTC ticks | Direct epoch and timestamp [#2052](https://github.com/randyzwitch/dataframe_mojo/pull/2052). | Date or Datetime. No local-time conversion. The CPU keeps metadata-only time unit and timezone changes. |
| Boolean lists and arrays | Direct any and all [#2053](https://github.com/randyzwitch/dataframe_mojo/pull/2053). | Each bounded window packs the selected child span. Empty or all-null children yield false for any and true for all. Null parents stay null. |
| Rolling dispersion | One trailing or centered Int32 variance or standard deviation [#2054](https://github.com/randyzwitch/dataframe_mojo/pull/2054) with exact integer partials and a Float64 host finish. | One native chunk, widths up to 128 and no weights. The budget limits output tiles. The full input must fit. |
| Float32 trigonometry | Standalone inverse sine, cosine and tangent, and guarded tangent [#2056](https://github.com/randyzwitch/dataframe_mojo/pull/2056). | Subnormals replay on CPU. Tangent requires magnitude at most 8 and absolute cosine at least 0.25. |
| Partitioned windows | For a single first, last, len, count or cumulative count expression [#2057](https://github.com/randyzwitch/dataframe_mojo/pull/2057), Metal sorts partition keys and optional ordering keys. | The host finds group boundaries and restores input order. Direct columns and group_to_rows only. A full permutation is still needed on the host. |
| Nested extrema | Min, max and the first position of either extremum [#2058](https://github.com/randyzwitch/dataframe_mojo/pull/2058). | Native Int32 children in lists and arrays. One list can contain at most 65,536 items. Host code handles parent validity. |
| Literal search | UTF-8 find reports the byte offset of the first match. Count advances past each match [#2059](https://github.com/randyzwitch/dataframe_mojo/pull/2059). | Direct literal patterns up to 256 bytes. Empty literals match every code point boundary. See the regex rows below for nonliteral search. |
| Nested totals | Direct Int32 list or array sum and mean [#2060](https://github.com/randyzwitch/dataframe_mojo/pull/2060). | Same bounded child scans as nested extrema. The host divides the Int64 total by the count for means. Null parents stay null. Empty or all-null inputs have zero sum and null mean. |
| Independent features | Mixed select and with_columns over supported numeric, text, date and nested fields [#2062](https://github.com/randyzwitch/dataframe_mojo/pull/2062). | Each computed output must have a length-preserving route, including eligible Float64 arithmetic, classification, comparisons and [window features](#window-features-in-one-projection). Separate dispatches can read the same input more than once. Siblings see the original frame. |
| Grouped head and tail | Select the first or last rows per group [#2063](https://github.com/randyzwitch/dataframe_mojo/pull/2063). | Direct frame lowering only. Metal sorts stable row positions. The host finds equal runs, restores group encounter order and gathers rows. |
| Snapshot collection | Return stored columns in source order after deferred filters [#2064](https://github.com/randyzwitch/dataframe_mojo/pull/2064). | Explicit [ResidentFrame](metal-resident.md) only. Numeric keys can select String and Binary payloads for filtered pages and ranked results. Each packed variable-width field is limited to 2,147,483,647 bytes. Tight budgets can use a host gather. |
| Literal substring sets | String contains_any in direct projections and filters [#2065](https://github.com/randyzwitch/dataframe_mojo/pull/2065). | Up to 256 encoded bytes including prefixes. Optional case folding applies to ASCII only. |
| Hyperbolic functions | Float32 sinh, cosh and the inverse hyperbolic functions [#2066](https://github.com/randyzwitch/dataframe_mojo/pull/2066). | Domain and infinity behavior is explicit. Subnormals may require CPU replay. |
| Time buckets | Fixed truncate and round periods on Date or naive Datetime [#2067](https://github.com/randyzwitch/dataframe_mojo/pull/2067). | Monday-based whole weeks and forward ties. Calendar periods round by adding 14 days per month before truncation, as on CPU. [Zoned timestamps](#named-time-zones) support truncation and rounding up to 366 days or 12 months. |
| Nested search | Int32 list and array contains and count_matches [#2068](https://github.com/randyzwitch/dataframe_mojo/pull/2068). | A literal integer or typed null target. Null parents stay null. Dynamic targets decline. |
| String and binary slicing | Code point or byte bounds for slice, head and tail [#2069](https://github.com/randyzwitch/dataframe_mojo/pull/2069). | For categorical slice, the device maps codes to precomputed label bounds. Host assembly handles variable-length results. |
| Reversal | Reverse the payload and validity of native columns or frames [#2070](https://github.com/randyzwitch/dataframe_mojo/pull/2070). | Up to 65,536 rows per window. Signed and unsigned integers through 64 bits, Float16 or Float32. |
| Filtered preview | Head, limit, tail, slice and gather_every after supported filters [#2071](https://github.com/randyzwitch/dataframe_mojo/pull/2071). | Read from the requested end, select positions from each compacted window on the host and gather just those rows. Plain frame slices stay on the host. |
| Nested dispersion | Int32 list and array standard deviation and variance [#2072](https://github.com/randyzwitch/dataframe_mojo/pull/2072). | Bounded device sums and squared totals. The host centers them in Int128 before Float64 division. |
| Value replacement | Replace Int32 values and nulls using at most 32 literal mappings [#2073](https://github.com/randyzwitch/dataframe_mojo/pull/2073). | Strict mode needs explicit Int32 output and a scalar literal default. Duplicate keys and nonliteral mappings decline. |
| Filtered pairs | [Pearson correlation and covariance](metal-memory.md#filtered-covariance-and-correlation) with text, numeric and null filters. | One Int32 pair per query. Finite budgets use windows even without a filter. |
| Rolling pairs | Int32 covariance and correlation [#2074](https://github.com/randyzwitch/dataframe_mojo/pull/2074). | The direct sum path covers up to 1,024 trailing rows. Larger windows use running totals. Both inputs must fit. Metal computes exact integer totals in tiles and the CPU finishes in Float64. |
| Hex and Base64 conversion | Hexadecimal encode and decode for strings and binary [#2076](https://github.com/randyzwitch/dataframe_mojo/pull/2076). | Lowercase hex or standard padded Base64. Both encodings support strict or nullable decoding. Base64 ignores ASCII whitespace and accepts nonzero padding bits as on the CPU. See [window storage](metal-memory.md#base64-decoding). |
| Distinct rows | Count distinct row key tuples [#2078](https://github.com/randyzwitch/dataframe_mojo/pull/2078). | Direct key projection, default unique and row count. The CPU counts boundaries after the device sort. |
| Grouped order statistics | Group median and quantile [#2079](https://github.com/randyzwitch/dataframe_mojo/pull/2079). | One direct Int32 key and one Int32 measure. Host interpolation reads at most two ranks per nonempty group. |
| Resident selection | Return selected indices in input order [#2080](https://github.com/randyzwitch/dataframe_mojo/pull/2080). | At most 4,194,304 rows per device window. The full host list must fit. |
| String stripping | Strip a prefix, suffix or set of characters [#2081](https://github.com/randyzwitch/dataframe_mojo/pull/2081). | Literal up to 256 UTF-8 bytes. Empty character sets use the CPU default of six ASCII whitespace characters. |
| Run lengths | Run labels and run-length encoding [#2082](https://github.com/randyzwitch/dataframe_mojo/pull/2082). | One Int32 or Int64 field. Null runs can cross input chunk and device window boundaries. |
| Array dot product | Same-width Array dot products [#2083](https://github.com/randyzwitch/dataframe_mojo/pull/2083). | Widths up to 4096. Contiguous child storage with one common Int32 or Float32 dtype. Null pairs contribute nothing. |
| UTF-8 reversal | Reverse each string [#2084](https://github.com/randyzwitch/dataframe_mojo/pull/2084). | Reverses Unicode scalars. Combining marks move independently. |
| Resident previews | Read selected columns and a page of matching rows [#2085](https://github.com/randyzwitch/dataframe_mojo/pull/2085). | Offset and limit apply after filtering. The underlying snapshot remains resident. |
| Value counts | Integer counts and shares [#2086](https://github.com/randyzwitch/dataframe_mojo/pull/2086). | One integer input, including a null group. Shares are computed in Float64 on CPU. |
| Resident payloads | Preserve integer widths, floating-point storage and temporal metadata [#2087](https://github.com/randyzwitch/dataframe_mojo/pull/2087). | Collection preserves Float64 bits. Individual computations have their own dtype constraints. |
| Insertion points | Integer binary search [#2088](https://github.com/randyzwitch/dataframe_mojo/pull/2088). | Ascending or descending Int32 and Int64. The sorted source stays resident across lookup tiles. |
| Working days | Calendar membership and signed counts [#2090](https://github.com/randyzwitch/dataframe_mojo/pull/2090). | Weekly masks on device and normalized holiday corrections on CPU. Timezone-aware inputs decline. |
| Literal replacement | Replace one or more literal matches [#2092](https://github.com/randyzwitch/dataframe_mojo/pull/2092). | Nonempty patterns and replacement strings of at most 256 UTF-8 bytes each. Regex evaluation stays on CPU. |
| Histogram | Count Int32 values in explicit or uniform bins [#2094](https://github.com/randyzwitch/dataframe_mojo/pull/2094). | Up to 256 bins. Automatic edges require a host range pass. |
| Discretization | Int32 cut and interval labels or codes [#2095](https://github.com/randyzwitch/dataframe_mojo/pull/2095). | Up to 4,096 finite breaks. Host label construction and ordered enum casting. |
| Nested reversal | Reverse each list or array [#2096](https://github.com/randyzwitch/dataframe_mojo/pull/2096). | Native contiguous Int32 children. Both offset buffers and the output must fit. |
| Inequality joins | One ordered integer range comparison [#2097](https://github.com/randyzwitch/dataframe_mojo/pull/2097). | Int32 or Int64 on both sides. The point side must be ascending. Both output index arrays together are limited to 64 MiB. |
| Resident codes | Categorical, enum, Decimal32 and Decimal64 payloads [#2098](https://github.com/randyzwitch/dataframe_mojo/pull/2098). | Dictionaries stay on the host. Rank and arithmetic cannot consume the underlying coefficients as plain integers. |
| Code comparisons | Predicates over physical category codes [#2099](https://github.com/randyzwitch/dataframe_mojo/pull/2099). | Comparison with an Int64 literal. The declared code order can differ from lexical order. |
| Duration windows | Rolling sum and mean by Date or Datetime [#2100](https://github.com/randyzwitch/dataframe_mojo/pull/2100). | Sorted, non-null clocks with fixed durations or [calendar periods](#calendar-windows-on-date). At most 32 million input visits, 4,096 rows per window and 65,536 rows total. Int32 values, Float64 mean finishing on CPU. |
| Row numbers | Prepend an Int64 index [#2101](https://github.com/randyzwitch/dataframe_mojo/pull/2101). | Fresh name, no ordering, no overflow. The original columns stay on the host. |
| Missing values | Nearest and linear interpolation [#2102](https://github.com/randyzwitch/dataframe_mojo/pull/2102). | Int32 input. Two position scans must fit. Linear interpolation finishes in Float64 on the CPU. |
| Scalar math | Float32 cube roots and cotangents [#2103](https://github.com/randyzwitch/dataframe_mojo/pull/2103). | Subnormals and angles outside the guarded range can require CPU replay. |
| Numeric casts | Independent conversions between Int32, Int64, Float32 and Float64 [#2104](https://github.com/randyzwitch/dataframe_mojo/pull/2104). | Up to 65,536 rows per tile. Float64 conversions use integer encodings and round to nearest with ties to even when reducing floating-point precision. Integer conversions truncate before checking bounds. Strict faults return to CPU error handling. |
| Duration extrema | Rolling minimum and maximum [#2105](https://github.com/randyzwitch/dataframe_mojo/pull/2105). | Numeric values on sorted clocks with fixed or calendar durations. A [segment tree](#rolling-minimum-and-maximum) covers additional dtypes and wider ranges. |
| String padding | Count characters and place the sign for zero filling [#2106](https://github.com/randyzwitch/dataframe_mojo/pull/2106). | Host assembly. Width at most 65,536 and projected growth at most 64 MiB. |
| Indexed selection | Gather by an index column [#2107](https://github.com/randyzwitch/dataframe_mojo/pull/2107). | Int32 or Int64 values, Int32, Int64 or UInt32 indices. The full source and one output window must fit. |
| Resident Boolean data | Retain packed values and validity [#2108](https://github.com/randyzwitch/dataframe_mojo/pull/2108). | Boolean inputs are always copied. Page reads rebase both bitmaps on the host. |
| Integer parsing | Convert signed strings to Int64 [#2109](https://github.com/randyzwitch/dataframe_mojo/pull/2109). | ASCII signs and digits, bases 2 through 36. Windows are limited to 1 MiB or the device budget. |
| Time-based floating sums and means | [Shared range tree](metal-memory.md#floating-point-time-windows) on Float16, Float32 or Float64 measurements. | A non-null Date or Datetime index. The host handles calendar shifts, ordering and restoration. Direct expressions can share a source, index, period and endpoint policy. |
| Time-based statistics | Rolling variance and standard deviation [#2110](https://github.com/randyzwitch/dataframe_mojo/pull/2110). | Same duration limits as rolling sums. Integer moments finish in Float64 on the CPU and can round differently from ordered floating updates. |
| Literal positions | Gather by list or select a single value [#2111](https://github.com/randyzwitch/dataframe_mojo/pull/2111). | Direct Int32 or Int64 source and at most 4,096 positions. |
| Time-based order statistics | Rolling median and quantile [#2112](https://github.com/randyzwitch/dataframe_mojo/pull/2112). | Numeric values on sorted Date or Datetime clocks, including zoned clocks. The CPU computes the requested positions and interpolates the selected values. |
| Date parsing | Parse ISO dates [#2113](https://github.com/randyzwitch/dataframe_mojo/pull/2113). | Empty format, Date target and four through six year digits. The CPU reproduces the first error in strict mode. |
| Powers | Checked integer exponentiation [#2114](https://github.com/randyzwitch/dataframe_mojo/pull/2114). | Int32 or Int64 column operands with the same width or an integer literal. Strict overflow and negative exponents require CPU error handling. |
| List subranges | Slice, head and tail [#2115](https://github.com/randyzwitch/dataframe_mojo/pull/2115) and stride [#2116](https://github.com/randyzwitch/dataframe_mojo/pull/2116). | Contiguous Int32 children. Host output offsets and device gathers. Steps must be positive and fit UInt32. |
| Frame gather | Reorder native numeric columns using a separate index input [#2117](https://github.com/randyzwitch/dataframe_mojo/pull/2117). | Int32 or Int64 indices. Each Int32, Int64 or Float32 payload column is placed separately. Invalid indices obey null_on_oob. |
| Sequence selection | Filter values or remove nulls or NaNs [#2118](https://github.com/randyzwitch/dataframe_mojo/pull/2118), or page a projection [#2125](https://github.com/randyzwitch/dataframe_mojo/pull/2125). | One direct column, optionally after frame predicates. NaN removal applies to Float32 and preserves null rows. |
| Clock parsing | Convert ISO time strings to nanoseconds [#2119](https://github.com/randyzwitch/dataframe_mojo/pull/2119). | Empty format. A timezone suffix is invalid for a time without a date. The CPU reports the first strict error. |
| Products | Reduce [#2120](https://github.com/randyzwitch/dataframe_mojo/pull/2120) or scan in either direction [#2123](https://github.com/randyzwitch/dataframe_mojo/pull/2123). | Int32 and Int64 inputs. Both check ordered overflow, including before zeros. Reduction combines partial products on the host. |
| Time-based ranks | Compute rank counts [#2121](https://github.com/randyzwitch/dataframe_mojo/pull/2121). | Right or both closure includes every tie at the current timestamp. Numeric, temporal and Boolean values support average, min, max, dense and seeded random ranks. |
| List validity | Drop null children [#2122](https://github.com/randyzwitch/dataframe_mojo/pull/2122) or shift within parents [#2124](https://github.com/randyzwitch/dataframe_mojo/pull/2124). | Native List(Int32). Host offsets preserve parent validity and hidden children never move into neighboring rows. |
| Pattern matching | Match SQL LIKE [#2126](https://github.com/randyzwitch/dataframe_mojo/pull/2126). | Percent matches any sequence and underscore matches one Unicode code point. Raw UTF-8 strings and patterns up to 128 bytes. |
| Reflected shifts | Shift scalar values by column counts [#2127](https://github.com/randyzwitch/dataframe_mojo/pull/2127). | Bare integer literals with signed or unsigned integer counts up to 64 bits. Negative counts raise. |
| Nested ordering | Count distinct children [#2129](https://github.com/randyzwitch/dataframe_mojo/pull/2129) or sort them [#2134](https://github.com/randyzwitch/dataframe_mojo/pull/2134). | Native Int32 lists and arrays with at most 64 children per row. A child null counts as one distinct value. |
| Filtered columns | Discard unused payloads after a predicate [#2130](https://github.com/randyzwitch/dataframe_mojo/pull/2130). | Name resolution and aliasing stay on the host. Metal computes the selected rows. |
| Sampling | Gather a seeded sample or shuffle [#2131](https://github.com/randyzwitch/dataframe_mojo/pull/2131). | The CPU chooses indices to preserve reproducibility. Metal gathers up to 65,536 output rows. |
| Timestamp parsing | Parse ISO text at microsecond [#2132](https://github.com/randyzwitch/dataframe_mojo/pull/2132), millisecond or nanosecond [#2135](https://github.com/randyzwitch/dataframe_mojo/pull/2135) precision. | Empty format, no target time zone. Apply explicit offsets from input text. Overflow follows the requested unit. |
| NaN extrema | Propagate NaNs when reducing Float32 [#2133](https://github.com/randyzwitch/dataframe_mojo/pull/2133). | Signed zero ties can require a CPU check. |
| String values | Fill missing strings [#2136](https://github.com/randyzwitch/dataframe_mojo/pull/2136) or recode values [#2137](https://github.com/randyzwitch/dataframe_mojo/pull/2137). | Native UTF-8 and literal values. Bounded device windows. Mapping uses Metal matching and host output assembly. |
| Sorted merge | Interleave two sorted frames [#2138](https://github.com/randyzwitch/dataframe_mojo/pull/2138). | One native integer key, ascending and nulls first. Forced placement checks run order on the host and gathers rows using Metal tickets. |
| Numeric comparison | [is_close](https://github.com/randyzwitch/dataframe_mojo/pull/2139) | Equal native Int32 or Float32 dtypes use host checks for nonfinite values and ambiguous boundaries. Float64 operands use the [binary64 program](#float64-projection-boundaries). |
| Calendar | [Format dates](https://github.com/randyzwitch/dataframe_mojo/pull/2140) and [construct dates](https://github.com/randyzwitch/dataframe_mojo/pull/2144) | Fixed-width numeric formatting in years 0000 through 9999. Construction uses three native Int32 columns with host validation. |
| Ordered payloads | [min_by and max_by](https://github.com/randyzwitch/dataframe_mojo/pull/2141) | Direct sortable keys in priority order. Preserve the first payload on ties. |
| Nested operations | [List differences](https://github.com/randyzwitch/dataframe_mojo/pull/2142), [array shifts](https://github.com/randyzwitch/dataframe_mojo/pull/2143), [medians](https://github.com/randyzwitch/dataframe_mojo/pull/2148) and [list.item](https://github.com/randyzwitch/dataframe_mojo/pull/2149) | Int32 children for differences, shifts and medians. Medians allow at most 64 children. Singleton selection checks cardinality on Metal and gathers on the host. |
| Cross join | [Cartesian gather](https://github.com/randyzwitch/dataframe_mojo/pull/2145) | Two direct Int32 inputs. At most a million output rows and 64 MiB of payload. |
| Categorical labels | [Observed categories](https://github.com/randyzwitch/dataframe_mojo/pull/2146) | Up to 65,536 categorical or enum codes. The host orders and decodes labels using first positions computed on Metal. |
| Percentage change | [Integer changes](https://github.com/randyzwitch/dataframe_mojo/pull/2147) | Metal checks lag positions and subtraction for direct Int32 and Int64 columns. The host divides in Float64. |
| Boolean membership | [Contains and match counts](https://github.com/randyzwitch/dataframe_mojo/pull/2150) | Literal Boolean or null against packed Boolean children, including sliced validity. |
| Clock and timestamp | [Construct Time](https://github.com/randyzwitch/dataframe_mojo/pull/2151) or [Datetime](https://github.com/randyzwitch/dataframe_mojo/pull/2159) | Direct Int32 fields with literal defaults. Host validation, timezone-free outputs and millisecond, microsecond or nanosecond Datetime precision. |
| String outputs | [Shift with a literal fill](https://github.com/randyzwitch/dataframe_mojo/pull/2153) and [concatenate two columns](https://github.com/randyzwitch/dataframe_mojo/pull/2156) | At most one million raw UTF-8 rows and 64 MiB of bytes in each direction. Host sizing and validity, GPU byte assembly. |
| Higher moments | [Skewness and kurtosis](https://github.com/randyzwitch/dataframe_mojo/pull/2154) | Exact tile power sums for Int8, UInt8, Int16, UInt16, Int32 and UInt32. Host Float64 merging and sample corrections. Rounding can vary with tile boundaries. |
| Expansion | [Explode one list or array](https://github.com/randyzwitch/dataframe_mojo/pull/2155) | Up to 1,048,576 parents and as many physical Int32, Int64 or Float32 children. The host reads the checked output count before gathering on the GPU. |
| Ordered rows | [Choose duplicate winners](https://github.com/randyzwitch/dataframe_mojo/pull/2157) and [compute row positions](https://github.com/randyzwitch/dataframe_mojo/pull/2160) | Stable sort on supported keys, host scatter to original positions. Ordered unique handles first or last. Ordered ranges start at zero with unit step. |
| Label encoding | [Strict Int64 codes](https://github.com/randyzwitch/dataframe_mojo/pull/2158) | GPU string matching and host code lookup. Up to 256 literal entries, with a literal default or error for missing keys. |
| Resident pages | [Sparse readback](https://github.com/randyzwitch/dataframe_mojo/pull/2161) | For numeric spans of 256 or more rows with at most 25% retained in 16 runs or fewer, copy the selected runs and a single validity span in one wait per column. |
| Exponential weights | [Mean and sum](https://github.com/randyzwitch/dataframe_mojo/pull/2192) | One serial device recurrence over up to 16,384 Float32 rows. See the additional variance route below. Time-indexed weighting is separate. |
| Reshaping and subtotals | [First pivot](https://github.com/randyzwitch/dataframe_mojo/pull/2193) and [grouping sets, rollup and cube](https://github.com/randyzwitch/dataframe_mojo/pull/2195) | For Int32 pivots the host resolves cells for device gather. Up to four levels can use grouped and total reductions with host assembly of nulls and grouping masks. |
| Nested expressions | [Element predicates](https://github.com/randyzwitch/dataframe_mojo/pull/2194) and [named fields](https://github.com/randyzwitch/dataframe_mojo/pull/2196) | Compare Int32 elements with a literal using greater-than, filter, or lower direct element sums to list reductions. Gather at most 32 named fields from lists or arrays. |
| Directions | [Float32 arctan2](https://github.com/randyzwitch/dataframe_mojo/pull/2197) | Two direct columns. The host evaluates axes, nonfinite values and extreme exponents to preserve signed zero and gradual underflow. |
| Literal escaping | [Escape regex](https://github.com/randyzwitch/dataframe_mojo/pull/2198) | Metal escapes metacharacters in raw UTF-8. Host compaction keeps the result within two bytes per input byte. |
| Calendar grids | [Combine Date and Time](https://github.com/randyzwitch/dataframe_mojo/pull/2199) and [daily upsampling](https://github.com/randyzwitch/dataframe_mojo/pull/2200) | Construct naive timestamps after host range checks. Search a daily grid for one sorted Date column and gather the Int32 payload on the host. |
| Cardinality and hashing | [Approximate distinct counts](https://github.com/randyzwitch/dataframe_mojo/pull/2201) and [row hashes](https://github.com/randyzwitch/dataframe_mojo/pull/2202) | The GPU computes row hashes or register and rank pairs over Int32 input. The host reduces the sketch. |
| String assembly | [Format pairs](https://github.com/randyzwitch/dataframe_mojo/pull/2203), [join](https://github.com/randyzwitch/dataframe_mojo/pull/2210) and [extend](https://github.com/randyzwitch/dataframe_mojo/pull/2213) | Two raw string format arguments. Join skips nulls in a single chunk with up to 8 MiB of output. Literal extension uses device indices and host assembly up to 16 MiB. |
| Updating frames | [Left update](https://github.com/randyzwitch/dataframe_mojo/pull/2204) | Match by position across two Int32 frames with identical schemas. Both null overwrite policies work. At most 64 columns, one million rows and eight million cells per frame. |
| Splits and matching | [Fixed split fields](https://github.com/randyzwitch/dataframe_mojo/pull/2205), [title casing](https://github.com/randyzwitch/dataframe_mojo/pull/2206) and [literal extraction](https://github.com/randyzwitch/dataframe_mojo/pull/2214) | Split into up to 16 fields at a single ASCII delimiter. Title casing requires ASCII. Literal matches use group zero or all non-overlapping occurrences. [Compiled capture groups](#regex-captures) can return String or Struct columns. |
| Statistical expressions | [Exponential variance and standard deviation](https://github.com/randyzwitch/dataframe_mojo/pull/2207) and [quantile bins](https://github.com/randyzwitch/dataframe_mojo/pull/2209) | Float32 recurrence with bias and gap handling. The host computes up to 64 Int32 quantile edges, then the device assigns interval codes. |
| Lists and structs | [List sampling](https://github.com/randyzwitch/dataframe_mojo/pull/2208) and [multiple fields](https://github.com/randyzwitch/dataframe_mojo/pull/2212) | Host-generated seeded draws with Metal child gathering. Struct expressions intersect each Int32 field's validity with the parent's on the device. |
| Calendar alignment | [Grouped grids](https://github.com/randyzwitch/dataframe_mojo/pull/2215) and [business-day offsets](https://github.com/randyzwitch/dataframe_mojo/pull/2217) | Stable Int32 groups share a 65,536-row output limit. Business-day addition uses a Monday to Friday calendar, without holidays, and rolls weekends forward or backward. |
| Partitioned windows | [Plan isolation](https://github.com/randyzwitch/dataframe_mojo/pull/2216) and [time groups](https://github.com/randyzwitch/dataframe_mojo/pull/2218) | The host partitions up to 65,536 rows by eight distinct non-null Int32 keys. Each partition runs through the supported rolling or tumbling reductions. Derived plans replace inputs without changing the source frames. |
| Structured projections | [#2227](https://github.com/randyzwitch/dataframe_mojo/pull/2227), [#2228](https://github.com/randyzwitch/dataframe_mojo/pull/2228), [#2229](https://github.com/randyzwitch/dataframe_mojo/pull/2229) | Unnest one struct with Int32 fields. Pack two Float32 expressions with optional renaming, or replace one Int32 field by adding a literal. The host assembles the result. |
| JSON and decimal values | [#2224](https://github.com/randyzwitch/dataframe_mojo/pull/2224), [#2225](https://github.com/randyzwitch/dataframe_mojo/pull/2225), [#2233](https://github.com/randyzwitch/dataframe_mojo/pull/2233), [#2236](https://github.com/randyzwitch/dataframe_mojo/pull/2236) | Encode one or two Int32 fields, parse integer tokens and simple decimal strings, or select one member from a flat unescaped JSON object. Parsing has host syntax checks. |
| Calendar and decay | [#2222](https://github.com/randyzwitch/dataframe_mojo/pull/2222), [#2223](https://github.com/randyzwitch/dataframe_mojo/pull/2223), [#2235](https://github.com/randyzwitch/dataframe_mojo/pull/2235), [#2239](https://github.com/randyzwitch/dataframe_mojo/pull/2239), [#2244](https://github.com/randyzwitch/dataframe_mojo/pull/2244) | Float32 decay by Date or Datetime, replacement of one Date component, naive timestamps localized to a fixed offset, calendar-month truncation and Date-based monthly rolling sums. |
| Updates and layout | [#2226](https://github.com/randyzwitch/dataframe_mojo/pull/2226), [#2231](https://github.com/randyzwitch/dataframe_mojo/pull/2231), [#2232](https://github.com/randyzwitch/dataframe_mojo/pull/2232) | One unique Int32 right key and one common Int32 payload for a left update. Widen an Int32 column before concatenation with Int64. Gather Int32 lists into fixed widths when valid lengths agree. |
| Quantiles and logs | [#2230](https://github.com/randyzwitch/dataframe_mojo/pull/2230), [#2238](https://github.com/randyzwitch/dataframe_mojo/pull/2238), [#2242](https://github.com/randyzwitch/dataframe_mojo/pull/2242), [#2245](https://github.com/randyzwitch/dataframe_mojo/pull/2245) | Metal sorts 800-value buffers for Int32 t-digests up to 65,536 rows. Float32 binary logarithms, Int32 rolling order, trailing covariance and correlation, and raw entropy have separate paths. |
| String operations | [#2234](https://github.com/randyzwitch/dataframe_mojo/pull/2234), [#2237](https://github.com/randyzwitch/dataframe_mojo/pull/2237), [#2240](https://github.com/randyzwitch/dataframe_mojo/pull/2240), [#2241](https://github.com/randyzwitch/dataframe_mojo/pull/2241) | One literal capture, Latin-1 and unified ideograph NFD, bounded Base64 encoding, and stable first-row selection on one UTF-8 key. Host dictionary assignment resolves collisions by comparing complete strings. |
| Missing values | [#2246](https://github.com/randyzwitch/dataframe_mojo/pull/2246), [#2247](https://github.com/randyzwitch/dataframe_mojo/pull/2247) | Compute a selected Int32 column mean from an exact sum and count. Shift Int32, Int64 or Float32 by a nonzero number of valid observations in either direction. |
| Text and regular expressions | [#2249](https://github.com/randyzwitch/dataframe_mojo/pull/2249), [#2250](https://github.com/randyzwitch/dataframe_mojo/pull/2250), [#2263](https://github.com/randyzwitch/dataframe_mojo/pull/2263) | NFD accepts ASCII, Latin-1, U+0130 and U+4E00 through U+9FFF. The dotted I expands to an ASCII letter followed by a combining dot. NFC accepts an ASCII letter and mark composing to Latin-1 or U+0130. A decomposable Latin-1 character or one of these pairs may be followed by U+0300 through U+0314 marks. Metal handles a second composition and preserves equal-class ordering. Other combining sequences can require CPU normalization. Find, count and containment accept a literal regex with at most one wildcard dot, one greedy plus on a literal scalar or a final repeated literal group such as (ab)+ or (?:ab)+ (256 pattern bytes maximum). Dot excludes LF. Find returns a UTF-8 byte offset and counts use non-overlapping matches. More complex patterns may use the [compiled regex program](#compiled-regex-programs). |
| Unicode character classes | [Planner](../../dataframe_metal/utf8_literal_predicate.mojo) and [tests](../../tests/execution_modes/test_metal_utf8_literal_predicate.mojo) | One class with a literal prefix or suffix and optional row anchors. Supports negation, set operations, Unicode properties and positive greedy or lazy repetitions. See [class matching](#unicode-character-classes). |
| Reusing results and bounded sorting | [#2251](https://github.com/randyzwitch/dataframe_mojo/pull/2251), [#2252](https://github.com/randyzwitch/dataframe_mojo/pull/2252) | Sort runs with separate null ordering and direction per key. See [device-limited ordering](metal-memory.md#device-limited-ordering) for mixed and fragmented keys. On an explicit resident snapshot, ResidentFrame.topk gathers projected fields for up to 1,024 winners on the device and downloads their values and validity. |
| Grouped as-of search | [Initial Int32 pairs](https://github.com/randyzwitch/dataframe_mojo/pull/2254) and [mixed groups](../../tests/execution_modes/test_metal_asof_search.mojo) | The host groups scalar keys including strings and categoricals and orders right rows when needed. Metal searches each group. A missing group component never matches. |
| Math and calendars | [#2257](https://github.com/randyzwitch/dataframe_mojo/pull/2257), [#2261](https://github.com/randyzwitch/dataframe_mojo/pull/2261) | Positive normal Float32 log bases except an explicit base of one. When conversion rounds a different base to one, classify the CPU quotient by zero as signed infinity or NaN. Truncate or round by positive calendar months, quarters or years on Date and naive Datetime. Out-of-range midnights require CPU handling. |
| Integer windows | [#2259](https://github.com/randyzwitch/dataframe_mojo/pull/2259), [#2260](https://github.com/randyzwitch/dataframe_mojo/pull/2260), [#2262](https://github.com/randyzwitch/dataframe_mojo/pull/2262), [#2265](https://github.com/randyzwitch/dataframe_mojo/pull/2265) | Metal emits incoming and outgoing pair differences for windows above 1,024 rows. The host carries exact Int128 totals across tiles. Int32 rolling quantiles and deterministic ranks use a shared sort for widths from 65 to 255. Short nullable Int32 shifts search a shared index of valid positions. Other nullable shifts use device prefix sums and a UInt32 row index. The index and block counts must fit the query budget. |
| UTF-8 boundaries | [Split on one ASCII byte](https://github.com/randyzwitch/dataframe_mojo/pull/2177), [insertion points](https://github.com/randyzwitch/dataframe_mojo/pull/2180) and [multiple replacements](https://github.com/randyzwitch/dataframe_mojo/pull/2190) | Metal marks split points and replacement matches for host assembly. Sorted search compares packed bytes with literal or column probes. Regex and case folding are excluded. |
| Temporal offsets and groups | [Fixed offsets](https://github.com/randyzwitch/dataframe_mojo/pull/2178) and [tumbling windows](https://github.com/randyzwitch/dataframe_mojo/pull/2184) | For sorted tumbling windows, the host forms calendar or fixed labels and selects one representative per bucket. The GPU reduces the values of each group. See [calendar windows](#calendar-windows). |
| List combinations | [Sets](https://github.com/randyzwitch/dataframe_mojo/pull/2179), [concatenation](https://github.com/randyzwitch/dataframe_mojo/pull/2183) and [element gather](https://github.com/randyzwitch/dataframe_mojo/pull/2191) | Int32 lists. Set pairs have at most 64 combined items. Concatenation accepts two columns including scalar inputs. Gather accepts up to 1,024 positions. |
| Nested text | [Join](https://github.com/randyzwitch/dataframe_mojo/pull/2181) and [membership and counts](https://github.com/randyzwitch/dataframe_mojo/pull/2186) | Direct lists or arrays with raw UTF-8 children. Metal computes join sizes and null flags for host assembly. Separators and probes are capped at 256 bytes. |
| Other nested projections | [Float64 membership](https://github.com/randyzwitch/dataframe_mojo/pull/2185) and [one struct field](https://github.com/randyzwitch/dataframe_mojo/pull/2187) | Compare integer bit patterns with signed-zero and NaN handling. For a nullable struct with an Int32 child, intersect masks on Metal and copy field values on the host. |
| Int32 expressions | [Append a constant](https://github.com/randyzwitch/dataframe_mojo/pull/2188) and [normalized entropy](https://github.com/randyzwitch/dataframe_mojo/pull/2189) | Extend a column with an integer or null. For nonnegative entropy inputs the GPU supplies partial sums for Float64 host normalization. For raw entropy, Metal identifies positive values and the CPU sums the logarithmic terms. |
| Duration | [Construct duration ticks](https://github.com/randyzwitch/dataframe_mojo/pull/2162) | Direct Int32 fields, literal defaults and checked millisecond, microsecond or nanosecond output. |
| String selection | [Literal branches](https://github.com/randyzwitch/dataframe_mojo/pull/2163), [frame fill](https://github.com/randyzwitch/dataframe_mojo/pull/2164) and [integer labels](https://github.com/randyzwitch/dataframe_mojo/pull/2170) | A Boolean column or an Int32 comparison chooses literals. Fill selected UTF-8 columns. For strict replacement the device returns codes and the host builds labels. |
| Rolling moments | [Skewness and kurtosis](https://github.com/randyzwitch/dataframe_mojo/pull/2165) | Centered or trailing windows up to 128 rows for signed and unsigned 8, 16 and 32-bit integers. Windows include neighbors across chunk and batch boundaries. |
| Reshaping | [Unpivot](https://github.com/randyzwitch/dataframe_mojo/pull/2166) and [frame explode](https://github.com/randyzwitch/dataframe_mojo/pull/2168) | Expand Int32 indices for compatible numeric measures, or expand one list or array and gather supported sibling fields on the host. |
| Nested results | [Distinct values](https://github.com/randyzwitch/dataframe_mojo/pull/2167) and [repeat by count](https://github.com/randyzwitch/dataframe_mojo/pull/2172) | Up to 64 Int32 children per row for stable compaction. Repeat Int32 or Int64 values by literal or Int32 counts, up to 1,048,576 children. |
| Interpolation | [Monotonic coordinates](https://github.com/randyzwitch/dataframe_mojo/pull/2169) | The device finds valid neighbors and the CPU computes the Float64 interpolation using exact differences of integer coordinates. |
| Device-limited sort | [Sort runs](https://github.com/randyzwitch/dataframe_mojo/pull/2171) | Eligible numeric, temporal and packed Boolean keys can mix types and chunk boundaries. Metal sorts each run within the device budget. A stable host merge retains up to the requested prefix per level and can still require memory proportional to the full row count. |
| Rolling time windows | [Frame aggregation](https://github.com/randyzwitch/dataframe_mojo/pull/2173) and [expression projection](https://github.com/randyzwitch/dataframe_mojo/pull/2175) | [Frame and expression windows](#rolling-time-ranges) with trailing or custom offsets. Direct Int32 and Int64 sums and means, temporal extrema and shared Boolean summaries. |
| Model preparation | [Split-first example](https://github.com/randyzwitch/dataframe_mojo/pull/1999) fits the mean and category map on training data and verifies the feature matrix after IPC. | The preprocessing and IPC stages run on the CPU. |

### Exponential weighting by time

Use `col("price").ewm_mean_by("time", "1h")` or
`col("price").ewm_sum_by("time", "1h")` with Float32 observations and a
Date or Datetime clock. For a zoned Datetime the half-life measures elapsed
time. The two occurrences of 01:30 when New York leaves daylight saving
time are one hour apart. A one-hour half-life halves the earlier weight.

Metal sorts out-of-order clocks stably, preserving ties. The host calculates
decay factors, Metal applies the recurrence, and the host restores input
order. Null values and null times leave the state unchanged and produce
nulls. Separate chunks for the clock and values are supported. This route
accepts a single unpartitioned expression, at most 16,384 rows and a time
span that fits in signed 64-bit ticks. Months are invalid as a half-life.

### Rolling time ranges

For a forward window starting at each observation, use
`frame.lazy().rolling("t", "2d", offset="0d", closed="left").agg(col("x").sum())`.
For a centered mean, select `col("x").mean().rolling("t", "2d", offset="-1d")`.
The clock must be a non-null Date or Datetime. All four closure choices
work with repeated timestamps. An empty window keeps its output row.

A frame can have an unsorted clock. The host sorts positions stably,
gathers each measure in that order, and looks up the bounds for each
original row. The output follows input order within each group. A rolling
expression requires a sorted clock. The host applies calendar offsets in
local time, including on zoned timestamps. A trailing month ends at the
input timestamp even when subtracting a month clamps the day.

Metal reduces the ranges in bounded pages. A frame can request up to 16
direct measures, including integer sum, mean, min and max, and temporal
min and max. A projection accepts one direct rolling expression.
The range path allows 65,536 rows per group. A frame can use one
non-null Int32 grouping column with up to eight distinct values.
The host keeps the bounds and any sorted positions.

### Integer time window measures

The range kernels read signed and unsigned 8-, 16-, 32- and 64-bit
integer measures at their stored width. For example, a UInt8 sensor
reading uses one byte per row, while a Boolean uses one bit. A sum
returns UInt64 for UInt64 inputs and Int64 for the other supported
integers. A mean returns Float64. Min and max preserve the input dtype.
For UInt64 extrema the GPU flips the high bit to compare in unsigned
order with the same signed reducer. The host reverses that change
after merging the winners. The range path accepts 128-bit integers
only for validity counts and length.

### Overlapping time windows

For a 30-day approval rate at each observation, use
`frame.lazy().rolling("t", "30d").agg(col("approved").mean())`.
When windows overlap heavily, Metal scans each source column once in
128-row blocks. Boolean summaries, validity counts and integer
sums and means on the same column share that scan. A device memory limit
can split the scan across pages. The host combines block totals and
subtracts the two endpoints of each window, using one Int128 prefix
array at a time (at most 65,537 entries). Only the device buffers and
transfer staging count toward the device budget.

These ranges can cover every observation in every window. For dense
integer and temporal extrema, the host splits each window into aligned
power-of-two intervals of up to 4,096 rows. Metal reduces each distinct
interval once per source and direction, even when several windows share
it. A memory limit can split an interval across pages. The host combines
the winners in row order and keeps the first position on ties.

There are fewer than twice as many distinct intervals as input rows.
Each row occurs in at most one interval at each of 13 sizes per direction.
Only the requested intervals go to the device. The host keeps the
interval bounds and winner arrays for one source and direction at a time.
Smaller overlaps keep direct reduction.

### Counts in time windows

Use `count()` for the number of present values, `null_count()` for
missing values and `len()` for the number of rows. A NaN counts as
present. Empty windows return zero for all three measures.

For count-only numeric, temporal, String and Binary measures the host packs up to
65,536 validity bits per source and hands just those bits to Metal.
A single pass per page supplies all three counts for that column.
Ungrouped counts accept chunked measures. Partitioned counts accept
unchunked numeric and temporal measures in addition to Boolean columns.
When a scan also computes integer sums or means, it supplies the valid
count from the same input.

### Positions of window extrema

Use `col("price").arg_max().rolling("t", "7d")` for the position of
the first highest price in each window. Direct `arg_min` and `arg_max`
accept the integer measures above and temporal values in rolling and
dynamic windows.
The result is a zero-based UInt32 position within the window in stable
time order. Null rows occupy positions but cannot win. An empty or
all-null window yields null.

Metal returns the winning value and its first position in each tile.
The host adds the number of preceding rows in the window and keeps the
earlier position on ties across tiles and pages. Position and valid
count share one output word, so the page budget is unchanged.

### 64-bit integer window totals

A window can have a valid Int64 sum even if a partial total overflows.
Metal adds the upper and lower 32 bits separately in tiles of at most
4,096 values. The lower half is unsigned. The upper half has the same
signedness as the input. The two output words hold both partial
totals and the valid count. The host combines the halves in Int128
before checking the final sum. A mean converts the full total to Float64
before dividing by the non-null count.

An out-of-range sum triggers CPU adjudication, including when the window
falls below `min_count`. The CPU can raise overflow while gathering a
disjoint window or return null for a masked overlapping window computed
from prefix sums. A successful replay reports `data_fault_adjudication`.

### Boolean time windows

For the share of passing observations per day, use
`frame.lazy().group_by_dynamic("t", "1d").agg(col("passed").mean())`.
On the range path, aggregations over one Boolean column share a single
count of true and valid bits per range. Each page uses the packed value
and validity buffers. The host keeps two Int64 counts per output window
for each Boolean measure column and uses the original bounds for lengths.

This works for frame rolling, a direct rolling projection and dynamic
grouping. Sum returns UInt32, mean returns Float64, and min and max
return nullable Boolean. Count, length and null count return Int64.
With `ignore_nulls=False`, a true settles `any` and a false settles
`all`. Without such a value, a missing observation gives a null result.
An empty window gives false for `any` and true for `all`.

### Fixed dynamic windows

To compute a three-day sum every day, use
`frame.lazy().group_by_dynamic("t", "1d", period="3d").agg(col("v").sum())`
on a Date or naive timestamp. For zoned inputs use fixed elapsed units
such as `24h` and `72h` when the window must have a constant duration.

The host searches a sorted, non-null clock for the start and end of
each nonempty window. All four closure choices, offsets and left, right
or datapoint labels are supported. Metal reduces direct integer
sums, means and extrema. Minima and maxima also accept Date,
Datetime, Duration and Time. For example,
`col("event").max().alias("last_event")` keeps the input timestamp
resolution and time zone. The GPU compares stored ticks and ignores
nulls. A window with no valid observations returns null.

Pages share one contiguous input slice and shrink under a memory limit.
A window can span several pages. In direct reduction each Metal thread
reduces up to 4,096
observations. The host combines partial counts and integer sums before
applying a minimum count or computing a mean. For extrema the host
ignores partials without valid inputs. The budget must cover at least
one observation, its validity and the bounds and partial result.

Each group supports up to 65,536 source rows and 65,536 nonempty
windows. The [overlap rules](#overlapping-time-windows) also apply
when the stride is shorter than the period.

### Calendar windows

Use `group_by_dynamic("time", "1d")` for local days on a zoned clock.
The host derives boundaries from the initial local midnight so a day
can span 23 or 25 hours. Months, quarters and years also work on Date
and naive Datetime. Small tumbling windows without a memory limit can use a
consecutive day number for each nonempty bucket. Metal then reduces
rows sharing that number. The result keeps
the original left labels, timestamp resolution and timezone.

For a two-month sum starting every month, use
`group_by_dynamic("time", "1mo", period="2mo")`. The host calculates
each start from the original boundary. A January 31 start reaches
February 29 in a leap year and returns to March 31. The GPU reduces
each nonempty range with the same limits as [fixed dynamic windows](#fixed-dynamic-windows).
An elapsed stride can have a calendar period and vice versa.

Clocks must be sorted within each group and contain no nulls. Calendar
planning visits at most 65,536 periods per group, including empty
periods. The stride must use one of months, days or elapsed units.
Nonadvancing starts and ranges whose ends move backwards stay on CPU.

For an elapsed interval such as `24h`, the first label aligns to the
local clock. Later labels advance by the interval in UTC ticks. After
a spring change a 24-hour window starting at local midnight can end at
01:00 the next morning. Hourly windows keep both copies of a repeated
hour. The host skips unoccupied intervals directly, so a gap of years
between observations does not require visiting every millisecond.

### Named time zones

To get a local hour or calendar date from a zoned Datetime, use
`col("time").dt().hour()` or `col("time").dt().date()`. The GPU looks up
the offset at each UTC instant and extracts the requested field in one
launch. Both occurrences of a repeated hour have the same local hour.
The epoch and timestamp operations continue to use the original instant.

The same path supports ISO week and year, weekday, ordinal day, leap
years, the time of day and subsecond fields. Nulls remain null. The
provider uses the transition limits below and requires one native input
span.

Zoned `truncate()` and `round()` use local boundaries, so an hourly
bucket keeps the two occurrences of a repeated hour separate. Fixed
intervals may span at most 366 days. Calendar intervals may span up
to 12 months. Calendar rounding advances 14 days per month before
truncation. The provider pads the transition range by the interval
(31 days per calendar month) plus four days for offset changes.
One table covers all chunks and stays allocated as the GPU processes
windows of up to 65,536 rows. A finite budget uses copied windows.

For `month_start()` and `month_end()`, the device shifts the local day,
then looks up the corresponding UTC instant. If the clock repeats, the
original daylight saving selects the matching instant. If a time is
missing, the kernel applies the same adjustment as the CPU, including
half-hour changes. A shift that still cannot be localized goes to CPU
error handling. The transition table includes saving amounts and covers
34 extra days on each side. Inputs outside those limits stay on CPU.

For a single native Datetime column, `replace_time_zone` accepts
named region/city zones and fixed offsets. For an already zoned input,
Metal looks up the source offset at the stored UTC instant and reconstructs
the local time. An empty target returns that wall time as a naive Datetime.
A named target can be the same as the source, since the requested policy
can change which occurrence of a repeated time wins.

The host reads the same TZif file and future rules as the CPU. Metal searches the
transition table for each possible offset and applies the ambiguity and gap
policies without dropping fractional seconds. When the policy is to raise,
the CPU determines the error. The host reserves the transition table and
transfer staging along with the result.

Named zones require at most 4,096 stored transitions, up to 32 candidate
offsets within one day of UTC and the padded time range within 1799–2201.
The padding is one day for naive inputs and two for zoned inputs.
Inputs near either Int64 limit, metadata-only changes and other calendar
operations on named zones can still use the CPU.

### Calendar windows on Date

Use a positive whole number of months, quarters or years on a sorted,
non-null Date column. For example, `col("price").rolling_max_by("date",
"1q", "both")` compares each price with observations since the same day
three months earlier, including both boundaries. The lower bound clamps
to the end of a shorter month. Subtracting one month from March 31, 2024
gives February 29. All observations with the same date share the bounds.

The same rule applies to rolling sums, means, extrema, variance, standard
deviation, medians, quantiles and ranks within their existing dtype and
size limits. Metal calculates the bounds for both direct and indexed
windows. Mixed periods such as `2mo1d` follow the CPU order of operations.

### Rolling windows on Datetime

A sorted, non-null Datetime clock can carry a time zone. At noon on the
day New York starts daylight saving time, these sums cover the previous
23 and 24 hours respectively.

```mojo
var sales = col("sales")
var local_day = sales.rolling_sum_by("time", "1d")
var elapsed = sales.rolling_sum_by("time", "24h")
```

With a zone, months and days shift the local wall clock before elapsed
units shift the UTC instant. Calendar shifts reuse the CPU timezone and
month-end rules to produce one start per row. Metal looks up each start
and end independently in the clock and computes the requested statistic.
The start may move backwards in a repeated hour or when two dates clamp
to the same day. A fixed elapsed duration needs no start buffer. See the
[memory calculation](metal-memory.md#calendar-clock-storage).

### Rolling minimum and maximum

For unweighted integer minima and maxima wider than 128 rows, Metal
computes a prefix and a suffix for each aligned group of window width.
The kernel scans 128-row tiles and recursively summarizes complete tiles.
Each output combines at most two edges. The final readback contains
one value and one validity byte per row. The provider reserves both
directions of every level, output storage and readback staging.
The path uses two to six launches, depending on the effective width.
It has a separate calibration key from the earlier Int32 index.

For Float16, Float32, Float64, decimals and 128-bit integers the
[segment tree](../../dataframe_metal/window_tiles.mojo) compares the
original values through their integer sort keys. A node records a valid
count and a winning row position. Equal keys keep the earlier position.
Any valid NaN in a window makes both minimum and maximum NaN, subject to
the minimum number of samples. An empty window yields null. The host
gathers the selected rows at the original precision.

Use a fixed width or a duration on a sorted, non-null Date or
Datetime clock. For example, to include every observation at the current
time and at the left boundary, use
`col("price").rolling_max_by("time", "3d", "both", 1)`.
All four closure modes are supported. Large or fragmented Int32 time
windows can use the same tree when the direct kernel cannot cover them.
See [device limits](metal-memory.md#rolling-extrema) and the
[clock tests](../../tests/execution_modes/test_metal_rolling_by.mojo).
Date also supports [calendar windows](#calendar-windows-on-date). Weighted extrema use the CPU.

### Window features in one projection

For a sorted Date column `day` and an Int32 column `sales`, build several
features in the same call.

```mojo
var sales = col("sales")
var features = frame.lazy().with_columns([
    sales.shift(1).alias("previous"),
    sales.rolling_mean(7, 1).alias("mean_7_rows"),
    sales.rolling_sum_by("day", "7d").alias("sum_7_days"),
    sales.rolling_max(7, 1).alias("high_7_rows"),
])
```

Both `select_exprs` and `with_columns` can combine supported shifts,
rolling statistics, cumulative operations, interpolation and exponential
averages with other length-preserving features. Every sibling reads the
original source even if another output replaces it. Native multi-output
plans keep their existing path. Otherwise the provider runs the individual
kernels in order under the query budget and assembles the columns on the
host. Unsupported siblings decline the combined route. See the
[feature tests](../../tests/execution_modes/test_metal_feature_columns.mojo).

### Rolling medians, quantiles and ranks

For example, compute the median of the last 30 observations in a
Float64 column, requiring at least five non-null values.

```mojo
var median = prices.lazy().select(
    col("price").rolling_median(30, 5).alias("median_price")
)
```

A direct numeric column supports all six quantile methods. Ranks also
accept Boolean and temporal columns. Fixed windows can be centered or
trailing. Duration windows require a sorted, non-null Date or Datetime clock.
Both fixed and calendar periods are supported. Time-based ranks include the current
timestamp with right or both closure. Weights, unseeded random ties and
arbitrary expression inputs stay on the CPU.

For spans up to 32 rows, Metal can select from each window directly.
The [local kernel](../../dataframe_metal/accelerator/gpu/short_window.mojo)
keeps row positions in stable order for quantiles and dense ranks.
Other ranks count smaller and equal observations. A contiguous native
column needs one launch to encode values and one for selection in each
tile. Duration windows add a launch to find their bounds. Dedicated
Int32 kernels still handle eligible small orders.

For wider windows on other numeric types, the
[device index](../../dataframe_metal/window_index.mojo) uses a stable
sort to assign positions to the original rows. Both paths compare
full-width values, including both limbs of 128-bit integers. A quantile
can select a specific signed zero. Ranks tie the two zero signs and
all NaNs. NaNs sort above positive infinity.

The host interpolates the selected rows using the CPU quantile code.
Float32 results use Float32 arithmetic. Decimal interpolation operates
on unscaled coefficients. Other numeric results use Float64.
For random ranks with a seed, the host draws within each returned tie
interval in row order using the CPU generator.

The index is a wavelet matrix. It separates nulls and partitions the
remaining keys by bit. Each output searches its own window and returns
a count and two endpoints, 12 bytes per row in total. Int32 values
can go straight into the index. The basic index alone
takes 100 launches. Sorting, dense ranks and duration bounds add work.
See [memory accounting](metal-memory.md#rolling-order-statistics).
There is no new automatic placement estimate for these operations.

For indexed dense ranks, Metal uses row positions sorted by value. Equal values
that occur at most one window width apart count as a single run. Two extra
index planes record the first and last occurrence in each run. Subtracting
runs that expired before the window from runs that started before its end
counts each smaller value once. The original plane still determines nulls
and minimum sample counts. These three planes limit wide dense ranks to
715,827,882 input rows. Their storage and sort scratch share the same budget.

#### Short-window measurements

The [serial benchmark](../../benchmarks/metal/bench_short_windows.mojo)
uses a nullable Float64 column with repeated values. It alternates
CPU and explicit Metal collects after warmup, checking every result.
The table shows median elapsed milliseconds over seven collects per
engine on an Apple M1 with four workers and Mojo 1.3. It includes
transfer, synchronization and host finishing. Setup and comparisons
are outside the timer. The clock has four observations per day. The
seven-day quantile includes both ends and uses linear interpolation.

| Operation | 8,192 rows CPU / Metal | 65,536 rows CPU / Metal | 262,144 rows CPU / Metal |
|---|---:|---:|---:|
| Median, width 8 | 0.68 / 1.27 | 5.96 / 5.01 | 18.54 / 17.41 |
| Median, width 32 | 0.65 / 1.94 | 6.11 / 10.49 | 17.61 / 30.72 |
| Seeded random rank, width 32 | 0.95 / 1.31 | 7.80 / 4.71 | 25.05 / 15.79 |
| Time quantile, at most 32 values | 0.69 / 2.72 | 7.51 / 17.07 | 27.94 / 59.70 |

Metal used two launches for each fixed query and three for the time
query. CPU was faster for all four small queries and for the wider
median and time quantile at every size. The timing depends on the
input distribution and hardware. These observations do not change
automatic placement.

### Unicode character classes

Use `col("name").str().find("\\p{Greek}+")` to locate the first Greek
character or `col("id").str().contains("^ID-\\d{2,5}$")` to check
an identifier with two to five Unicode decimal digits. Find returns
the UTF-8 byte position. A missing match gives a null position.
Counts advance past the entire selected match. Filtering can pass
the resulting device flags straight to a supported summary.

The CPU regex parser supplies ordered scalar intervals for a class,
including bracket sets, negation, intersections, word characters and
Unicode properties. The GPU checks ASCII with a 16-byte bitmap.
For larger scalar values it decodes one character and searches the
intervals. Greedy and lazy matching choose the last and first ends
that satisfy the suffix. For example, `[é猫]+é` can give back a final
`é` to match the suffix. Combining marks remain separate scalars.

The pattern can contain up to 256 UTF-8 bytes and the class can
have up to 4,096 intervals. A single occurrence, `+`, `+?`, `{n}`,
`{n,}` and `{n,m}` are supported, including lazy forms. Explicit
bounds must be between 1 and 256. Optional row anchors match the
whole text boundary. More complex patterns use the compiled program
when they meet its limits.

### Compiled regex programs

A log analysis query can keep matching and aggregation together.
For example, count matching records or total a numeric field with
`logs.lazy().filter(col("message").str().contains("^(ERROR|WARN)\\b")).select(col("bytes").sum())`.
The [planner](../../dataframe_metal/regex_program.mojo) uses the
same regex_mojo compiler as the CPU. Literal and single-class patterns
keep their specialized paths. More complex patterns can use one
[device program](../../dataframe_metal/accelerator/gpu/regex_program.mojo)
for `contains`, `find` and `count_matches`. This includes alternation,
groups, optional parts, character classes, word boundaries, multiline
anchors and greedy or lazy repetition. Group contents are ignored when
returning whole-match results.

The kernel reads each row from right to left. Each instruction records
whether it can finish at the current position and how many matches would
follow. At a branch it uses the first successful alternative, preserving
the original priority. For example, on `ab`, `a|ab|b` yields two matches
and `ab|a|b` yields one. An empty match at the end of the preceding
match is suppressed. The earliest successful boundary gives the byte
offset returned by `find`. A supported filtered summary consumes the
device flags without downloading a row mask.

The general path accepts patterns up to 256 UTF-8 bytes, up to 64
compiled instructions including compiler bookkeeping, and up to 8,192
Unicode intervals. The planner checks repetition expansion before
compiling. A cycle consisting only of zero-width steps, such as the
loop in `(?:a?)*`, goes to the CPU. Oversized programs and invalid
patterns generally retain CPU behavior. For whole-match predicates,
the planner can also reduce fixed repetitions such as `(ab){40}` to
a single literal when the program exceeds the instruction limit.
Literal scalars, groups, concatenation and positive exact repeats qualify.
The expanded literal must fit in 256 UTF-8 bytes.

A whole exact repetition can instead use a table of 1 to 16 nonempty
literal alternatives. The table includes the header, any byte offsets
and an extra count byte for more than 256 repetitions. It must fit in
256 bytes. The longest possible match may span up to 4,096 bytes.
For example, `a{257}` stores one literal byte and `(a|cd){129}` stores
three. Neither requires a buffer as large as the match.

When one alternative is a prefix of another, the
difference between the longest and shortest possible matches must be at
most 256 bytes. For example, `(aa|a){256}` qualifies and `(aa|a){257}`
stays on CPU.

The matcher respects branch order. When the first path fails, it checks which suffixes can complete
the required repetitions. On 120 copies of `a`, `(a|aa){40}` matches
three times and `(aa|a){40}` matches twice. This applies to containment,
byte positions and non-overlapping counts, including per-row containment.
Capture extraction uses the original program with byte offsets.
Splitting and replacement have separate eligibility rules. There is no new
automatic cost estimate. See [storage](metal-memory.md#regex-program-storage).

### Regex captures

For a nullable column of labels such as `"item-42"`, use
`col("label").str().extract_groups("^(?P<key>[a-z]+)(?:-([0-9]+))?$")`.
The fields are `key` and `2`. A row containing `"item"` has a valid key
and a null second field. A valid row with no match has null fields in
a valid struct. A null input produces a null struct.

`extract(pattern, 0)` returns the first whole match. Positive indices
select a capture in opening-parenthesis order. The default is one.
A group that matched an empty string returns a valid empty string.
When a group repeats, the last participating capture wins. Named
and numbered groups share the same priority and UTF-8 boundaries.

The [capture kernel](../../dataframe_metal/accelerator/gpu/regex_program.mojo)
uses the compiled program limits above. Each lane follows one requested
field for one row, returning its start and end byte positions. The host
validates those positions, assembles the selected strings and restores
the parent validity. The literal path still handles identical matches
directly. Missing group indices, patterns with no fields requested
through `extract_groups` and programs outside the limits use CPU. See the
[device budget](metal-memory.md#regex-program-storage).

### Match lists and splits

`str.extract_all` returns every non-overlapping whole match in input order.
For example, `"aaa"` with `"a*"` gives `["aaa"]`. An empty match at
the end of the preceding match is suppressed. With an empty pattern,
`extract_all` includes the boundaries before and after each code point,
while `split("", literal=False)` returns the code points themselves.

`str.split` can also use compiled separators, including Unicode literals
and regular expressions. Splitting `"a,"` on `","` with `inclusive=True`
returns `["a,", ""]` in literal mode and `["a,"]` in regex mode. A null
input gives a null list. Invalid patterns, empty literal separators and
patterns outside the program limits retain CPU error and fallback behavior.

The [kernel](../../dataframe_metal/accelerator/gpu/regex_program.mojo)
finds the preferred end at each scalar boundary, then drops overlaps
in a forward scan. The [host](../../dataframe_metal/utf8_literal_predicate.mojo)
checks endpoints and builds the child strings and list offsets from each
[bounded window](metal-memory.md#regex-program-storage). The existing
literal extraction and single-byte delimiter paths remain available.

### Regex replacement

`str.replace` and `str.replace_all` use the same bounded match selection.
For example, `s.replace_all("(?P<key>[a-z]+)=([0-9]+)", "$2:$key")` turns
`"a=3 b=10"` into `"3:a 10:b"`. Metal selects each match and the last
participating value of each requested capture. The
[host adapter](../../dataframe_metal/regex_replacement.mojo) uses
`regex_mojo` to parse and expand the template, including `$$` for a
literal dollar, `$0` for the whole match and empty text for a missing
group. It then copies the unmatched bytes and preserves nulls.

Patterns without ASCII punctuation follow CPU literal semantics, including
literal dollars. The nonempty literal kernel remains available. An empty
pattern inserts literal text at scalar boundaries. For regex replacement,
`n=0` replaces the first match and `n>1` retains the CPU binding error.
Patterns and replacements are limited to 256 bytes each. Compiled
program limits and the [window budget](metal-memory.md#regex-program-storage)
also apply.

## Grouped missing values

For supported grouped reductions, `col("x").null_count()` uses the
same GPU validity count as `col("x").count()`. The host subtracts it
from the number of rows in the group after filtering. For an all-null
group the result equals the group length. A valid floating-point NaN
still counts as present. Asking for both counts does not allocate a
second field for the same expression.

The [group planner](../../dataframe_metal/group_plan.mojo) applies the
same expression and dtype checks as for a grouped count. Eligible
dictionary-coded string keys can supply their own null counts. The
[paged retry](metal-memory.md#standalone-grouping) supports direct
numeric measurements under a finite device budget.

## Run the public routing checks

The [profile example](../../examples/metal_api_profile.mojo) runs small public
queries and eight empty-input checks. It compares the CPU result with both
automatic and forced placement and prints the final operator's device, status, submitted launches, completed
launches and fallback reason. Read the device and status together. A filter
can launch on Metal while its parent reduction finishes on CPU.

Two non-streaming checks compare the same plan under CPU, automatic
and forced execution. `bounded_direct_groups` gives Metal 8 KiB for
113 groups with repeated keys. `bounded_grouped_join` gives Metal
16 KiB for 1,017 matched rows. It also verifies the final algorithm so
a materialized join followed by a separate GPU aggregation cannot pass
as a fused grouped join. These limits apply to the forced device runs.

From the repository root on an Apple silicon Mac, build once and run the
example with your normal calibration settings.

```sh
mkdir -p build
pixi run --locked python scripts/native_build.py build -I . examples/metal_api_profile.mojo -o build/metal_api_profile
pixi run --locked build/metal_api_profile
```

The default run permits CPU fallback and fails on a result mismatch, errors,
or inconsistent execution evidence. To check the candidate routes together
after integrating the companion changes, run the same binary without a
calibration file.

```sh
DATAFRAME_HANDOFF_CALIBRATION="" pixi run --locked build/metal_api_profile --strict > build/metal-api.log &&
    pixi run --locked python scripts/metal_profile_report.py build/metal-api.log
```

The [packaged check](apple-metal.md) also runs the strict example and
reporter with the same compiled provider used for calibration tests.
It writes `build/placement-package/metal-api.log`.

The strict executable checks each expected device. After it succeeds, the
report checks that the log contains every named example exactly once, that
each result matched the CPU, that each device matches the expectation in
the example source, and that launch counts agree. The JSON summary
lists CPU reasons and counts empty inputs separately. Launch counts refer to
the reported terminal operators. They exclude unused intermediate attempts.
Use the example source and executable from the same checkout.

Strict mode requires a used Metal result with a positive, matching number of
submitted and completed launches for each candidate. Three controls use
the CPU. They cover the floor of a Float64 logarithm, a
regex exceeding the instruction limit and a metadata-only time unit change.
Float32 math projections compare
finite answers within `3e-6 * max(1, abs(expected))` and require matching
infinities. Empty-input checks require CPU parity with zero launches.
Automatic execution must submit no GPU work without calibration. A checkout with only some of the companion
changes can fail strict mode even when it returns correct answers.
These fixtures check routing and correctness. Use the benchmark suite to
estimate runtime on representative data.

## How to verify a change

1. Compare the same query against `collect(engine="cpu")`. Check dtype,
   order, nulls, error behavior and an independent answer for edge cases.
2. Use [the example](metal-quickstart.md) to check forced execution.
   Require a used Metal result, completed status and positive completed
   launches **on the pipeline being tested**. Check the result even when
   the planner accepted it. A discarded GPU attempt can also have launches.
3. Check public automatic execution with no profile and, separately,
   a matching [calibration](apple-metal.md). Unsupported and unmeasured
   shapes can stay on CPU. Explicit snapshots have their own
   [rejection contract](metal-resident.md).
4. Measure serially on the same device and worker count. Include setup,
   collection, host finishing, waits, transfers and peak reservations.
   Keep held-out queries separate from fitting and preserve a faster CPU
   path. A standalone kernel or a successful fallback does not establish
   accelerated execution for the public operation.

For changes to the provider, update the corresponding rule, shape boundary
and execution contract together. Host-only configuration and API aliases
should not be counted as GPU kernels to implement.


### Float64 sums and means

A direct selection over up to four native Float64 columns can combine
sums, means, counts, extrema and positions. Each field is read once for
all its aliases. The kernels read nullable chunks in windows of at most 262,144
rows. Under an explicit device limit the implementation copies smaller
windows, including their sliced bitmaps, and reserves both the partials
and their readback. The host combines those partials, checks each sum's
minimum count and divides once for each requested mean. Empty means
are null. The default sum of no values is zero.

A [filtered or computed summary](../../dataframe_metal/double_chain.mojo)
can reference up to two native Float64 columns across the predicate and
up to four distinct measures. For example, the following query returns
the numerator and denominator of a weighted average for complete rows
when the price column has no nulls.

```mojo
var price = col("price")
var units = col("units")
var query = frame.lazy().filter(units > 0.0).select_exprs([
    (price * units).sum().alias("revenue"),
    units.sum().alias("units_sold"),
])
```

A missing price excludes that row from revenue. Its positive units still
contribute to units sold. Each measure combines the validity of its own
inputs with the filter's inputs. Identical measures share a reduction even
when requested as a sum, mean and count. Each arithmetic expression or
predicate can use up to 31 nodes and eight stack slots. The binary64
arithmetic, comparisons, classification and proximity checks use the same
evaluator as the projection path. Approximate logarithms are excluded.

Each tile uploads each input once, keeps the predicate mask and reuses
one computed column buffer on the device. Each partial covers up to
128 rows. The device returns eight bytes per measure for counts, eight
more for a requested sum or mean, and 24 more for any combination of
extrema and their positions. The tile budget covers values, validity,
the program, scratch and readback.
The route has no automatic timing estimate. The timing table below
measures direct reductions only.

For example, this query reports the first position of the largest
invoice, the number of selected rows, and how many have a missing price.

```mojo
var invoice = price * units
var report = frame.lazy().filter(units > 0.0).select_exprs([
    invoice.max().alias("max_invoice"),
    invoice.arg_max().alias("position"),
    invoice.len().alias("rows"),
    invoice.null_count().alias("missing"),
])
```

Positions use the filtered order, including rows with a null measure.
A null predicate drops the row. A null measure counts toward `len` and
`null_count`, and contributes nothing to `count` or either extreme.
The position outputs are UInt32. The planner declines these outputs
when the input has more than UInt32.max rows.

`min`, `max`, `arg_min` and `arg_max` keep the first equal value,
including the sign of zero. They skip NaNs when a number is present.
An all-NaN measure has a NaN extreme and the position of its first valid
NaN. In contrast, `nan_min` and `nan_max` propagate any valid NaN.
No valid measures means null extrema and null positions. Extrema and
counts alone need no floating-point accumulation check.

The CPU can add values in different orders depending on vectorization
and worker assignment. Alongside each partial, the GPU reports the
lowest and highest set bit in the finite input magnitudes, plus the
valid and nonzero counts. If the magnitudes occupy bits L through H in
units of the least subnormal, every subtotal is a multiple of 2^L in
those units. For N nonzero values its leading bit is at most
H + ceil(log2(N)). That bound must fit within 53 significant bits
starting at L and stay at or below bit 2097. With at most two finite
nonzero values there is at most one addition that needs rounding.

A non-finite value or an inconclusive bound on a requested total
causes CPU replay. This includes many decimal fractions. The profile
shows the discarded Metal launches and the used CPU result with
`data_fault_adjudication`. A count by itself does not need this check.

### Float64 reduction timing on Apple M1

The CPU finished first against requested Metal at every tested size.
Automatic placement stayed on CPU without calibration. These results
give no evidence for a GPU crossover up to 8,388,608 rows. The provider
leaves the route unpriced. The versioned operator key is
`binary64_reduce:v1`. The cost includes planning, submission, transfers,
synchronization, host combination and result construction.

The [benchmark](../../benchmarks/metal/bench_double_reductions.mojo)
ran on a Mac mini with an Apple M1, Mojo 1.3.0 (421b1046), four CPU
workers and the isolated Metal package from `4574e16` (provider build
`296d2a51b72a`). Each time is the median of nine warm `collect` calls
in milliseconds. Execution order rotated across three modes. Each row
size used one contiguous column. The first case sums dense values. The
second computes sum, mean and count together, with every eleventh value
null. Both cases use exact eighths with independent integer totals. The
first requested sum in the process took 58.859 ms including startup.

| Query | Rows | CPU ms | Auto ms | Requested Metal ms | Completed launches |
|---|---:|---:|---:|---:|---:|
| Dense sum | 1,024 | 0.047 | 0.045 | 0.670 | 1 |
| Dense sum | 65,536 | 0.083 | 0.088 | 0.734 | 1 |
| Dense sum | 262,144 | 0.122 | 0.120 | 0.840 | 1 |
| Dense sum | 1,048,576 | 0.377 | 0.350 | 3.335 | 4 |
| Dense sum | 4,194,304 | 1.301 | 1.284 | 13.283 | 16 |
| Dense sum | 8,388,608 | 2.480 | 2.456 | 26.335 | 32 |
| Nullable bundle | 1,024 | 0.073 | 0.072 | 0.890 | 1 |
| Nullable bundle | 65,536 | 0.118 | 0.118 | 0.739 | 1 |
| Nullable bundle | 262,144 | 0.272 | 0.243 | 0.883 | 1 |
| Nullable bundle | 1,048,576 | 0.828 | 0.796 | 3.488 | 4 |
| Nullable bundle | 4,194,304 | 3.026 | 3.009 | 13.866 | 16 |
| Nullable bundle | 8,388,608 | 5.894 | 5.887 | 27.482 | 32 |

All 324 timed results matched CPU and the independent totals. Additional
checks compared CPU and requested execution with hand-computed results
for subnormals, signed zero, cancellation in both orders, infinities
and NaN. The two cancellation cases and four non-finite cases required
CPU adjudication. Input construction, profile checks and validation ran
outside the timed calls. Each request completed before the next began.

Run from the checkout with the locked Mojo environment active. The driver
prints `PROFILE` with the case number (0 for dense, 1 for nullable), row
count, completed launches and first requested time in nanoseconds. Its
`SAMPLE` rows give the case, row count, repetition, engine (0 for CPU,
1 for auto, 2 for requested Metal) and elapsed nanoseconds.

```sh
python scripts/build_package.py --output build/double-package --provider metal
mkdir -p build/double-bench
cp benchmarks/metal/bench_double_reductions.mojo build/double-bench/
(
  cd build/double-bench
  mojo build -O2 -j 1 --target-accelerator=metal:1 -I "$PWD/../double-package" bench_double_reductions.mojo -o run
  DATAFRAME_THREADS=4 DATAFRAME_HANDOFF_CALIBRATION="" ./run
)
```

### Float64 projection boundaries

Use `frame.lazy().select((col("end") - col("start")).alias("change"))`
with two native Float64 fields. The provider aligns chunk boundaries and
submits at most 65,536 rows at a time. Copies are smaller under an explicit
device limit. The final host dataframe has its own storage. A shared
operand such as `col("x") + col("x")` uses one input buffer.

Addition and subtraction use the same software binary64 adder as ordered
grouped means. Multiplication builds the full 106-bit significand product
in two integer words. Division emits quotient bits and retains a flag for
the remaining fraction. Both round once to nearest with ties to even,
including at the boundary between normal and subnormal values.
Square root processes the normalized binary64 significand two bits at
a time. The exact remainder determines the final rounding. Negative
numbers produce NaN and both signs of zero are preserved. For example,
`(col("x") * col("x") + col("y") * col("y")).sqrt()` stays in one
program, with ordinary Float64 overflow rules for each product.

For example, to measure distance from one on a logarithmic scale, use
`col("ratio").log10().abs()`. On a native Float64 column the planner
folds absolute value and negation before or after a single logarithm.
Each side needs only two sign operations, clearing and flipping the
sign bit. This preserves the magnitude and the logarithm's error bound.
The kernel applies the output sign even when `log1p()` returns its
input for a tiny increment.

The dedicated logarithm kernel reduces each positive
input to a power of two and a significand near one, then evaluates an
odd-power series in software binary64. For `log(2.0)` the integer exponent
is added after scaling the reduced term. For `log10()` and `log(10.0)`
the exponent multiplies a split representation of log10(2). Other bases
divide the natural log by a scalar ln(base) computed once on the host.
The device computes every row. For `log1p()`, the kernel recovers the
rounding error in 1 + x and applies the correction to the logarithm.
This preserves tiny increments, subnormals and negative zero.

The exponent sweep compares finite nonzero outputs to the CPU within
two units in the last place and checks zeros, infinities and NaNs
separately. Exact power tests cover all binary exponents from -1074
through 1023 and the representable positive integer powers of ten
through 10²². The planner excludes arithmetic, rounding, nested logs,
predicates and reductions that consume these approximate results.

Sign and integral rounding use integer masks. Zero-place
rounding mirrors the CPU addition of one half before taking the floor of
the magnitude. Comparison checks include the sign of zero and the exact
bits of finite values, with NaNs compared by classification. No Float32
conversion is involved. These routes have separate placement keys.
For standardization with known training statistics, use
`frame.lazy().select(((col("x") - 1.25) / 0.5).alias("z"))`.
The validated program combines arithmetic and unary operations in one
launch per tile. Each intermediate is rounded at its own operation.
A projection can end in a comparison, for example
`frame.lazy().select(((col("x") - col("y")).abs() <= 0.125).alias("near"))`.
The device returns a byte per row for comparisons, or eight bytes for a
numeric result. Nulls propagate from both columns. Signed zeros compare
equal and all NaNs tie above positive infinity. All nodes except an
optional final comparison must bind to Float64. The limits are two
distinct columns, 31 expression nodes and eight live values. The is_close operation adds two tolerance literals to the device program. A direct unary or column pair needs no program upload. General
Arithmetic on Float64 logarithms, computed aggregates and larger expressions can stay on CPU.

For approximate equality, use `col("x").is_close(col("y"), rel_tol=1e-9)`.
With Float64 inputs the kernel computes the absolute distance and the
relative bound in binary64. It compares the distance with the larger of
the two tolerances. Equal infinities match. NaNs match each other only
with `nans_equal=True`. Nulls propagate. The final comparison can also
take a supported arithmetic expression on either side.

### Float64 filters

A standalone filter such as
`frame.lazy().filter((col("x") - col("y")).abs() <= 0.125)`
uses the same comparison program. Metal evaluates the predicate and
returns one flag per row. The CPU intersects validities and gathers the
original payload in source order, discarding null predicates. Each
mask is consumed before the next tile. No full-length ticket vector
is needed. The result still occupies host memory. This route accepts
flat payloads and does not retain the filtered frame on the GPU.

### Classifying Float64 results

Use `frame.lazy().filter((col("x") / col("y")).is_finite())` to remove
rows with invalid ratios. The same program supports `is_nan()`,
`is_not_nan()` and `is_infinite()` for a native Float64 column or a
supported expression. Both signs of infinity pass `is_not_nan()`.
Subnormal values and signed zeros are finite. A null input yields a
null flag in a projection and the filter drops that row.

### Narrow signed keys

Native Int8 and Int16 columns can participate in materialized inner,
left, right and full equality joins. Each key must match the dtype on
the other side. These signed widths also work in supported grouped
reductions. Sliced columns keep their native widths and the GPU sign
extends keys for hashing. A null key does not match another null in
an equality join. Grouping places equivalent null tuples together.
