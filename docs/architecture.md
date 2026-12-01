# Architecture and development direction

## Current layers

- `column.mojo`: typed windows (offset, length) onto reference-counted value
  buffers and LSB-first validity bitmaps, as in Arrow arrays.
- `string_column.mojo`: string columns in the Arrow `large_utf8` layout (one
  UTF-8 byte buffer, Int64 offsets, validity), read as borrowed `StringSlice`s
  and built with `StringBuilder`.
- `bool_column.mojo`: Boolean columns with bit-packed values (one bit per
  row), sharing the bitmap helpers with validity.
- `io/`: CSV, Parquet, GeoJSON, and Shapefile readers and writers, and
  (`io/arrow.mojo`) Arrow C Data Interface export (zero-copy where layouts
  agree) and import.
- `series.mojo`: named, runtime-tagged columns and batch slicing/concatenation.
- `expr.mojo`: flat expression nodes and composition, independent of data.
- `binding.mojo`: schema resolution, dtypes, shape, and aggregate dependencies.
- `execution.mojo`: bounded eager evaluation and grouped accumulator scheduling.
- `expr_kernels.mojo`: specialized binary kernels, including explicit Float64 SIMD.
- `aggregation/scalar_states.mojo`: mergeable exact-integer and reassociable floating-point states.
- `frame.mojo`: validated eager dataframe operations and expression entry points.
- `aggregation/`: eager grouping implementations and shared streaming reduction state.

The only runtime dependency is the Mojo standard library. This is an eager CPU
implementation, not a production query engine. Buffers are immutable once
shared, so copying a column, `select`, `rename`, `drop`, `head`, `slice`,
`column()`, typed extraction, GroupBy snapshots, and expression batch slices are
O(1) per column and share storage. The only in-place growth (batch reassembly)
copies first unless the column owns its buffers outright. Column lookup at binding
is O(schema width), but execution uses resolved source indices.

Sorting is O(n log n) with O(n) index workspace. Hash grouping is expected O(n).
Join index construction is expected O(left + right + output); materialization
also scales with column count. Variable-length string costs depend on their length.

See [expression semantics](expressions.md) for the broadcasting, ordering, and
reduction contracts that deliberately leave room for parallelism and SIMD.
No universal dataframe trait or foreign-backend abstraction is imposed.

## Current state

The milestones this page used to list are in place: lazy plans with
predicate, projection, and slice pushdown ([lazy queries](lazy.md)); parallel
hash grouping, joins, and sorts on worker threads, with `maintain_order` as an
explicit request; chunked columns and Arrow C Data import and export
([Arrow interchange](arrow.md)); CSV and Parquet input ([CSV](csv.md),
[Parquet](parquet.md)); and multi-column sorts with multiple numeric or string
grouping and join keys. Performance work is measured query by query against
Polars and DuckDB on external suites; see [benchmarks](design/benchmarks.md).

Parquet reading goes through Arrow C++ behind a C shim (`native/dfparquet`)
until a Mojo-native reader exists; `dataframe/io/parquet.mojo` is the seam.

Optional GPU execution on Apple silicon is covered in
[Apple Metal](apple-metal.md). Distributed execution, arbitrary Python-object
columns, pandas index compatibility, and cross-engine adapters are outside the
scope.

## Lazy query layers

`dataframe.lazy` remains the import surface for `LazyFrame`, its grouped
builders, scan functions, and existing plan-inspection symbols. It re-exports
the implementations below. `dataframe.__init__` continues to expose the same
public query API.

The plan is a flat, topologically ordered node list: children precede their
parents, and a scan's offset selects matching slots in the context's source
frames and schemas. Graph rewrites restore that ordering through `plan_reorder`.

- `lazy_api.mojo` owns query construction, public collection/profiling/explain
  entry points, and accelerator provider dispatch. A `LazyFrame` owns one
  internal `QueryContext`; private plan storage is accessed through `_plan`.
- `planning/model.mojo` defines `PlanNode`, operation tags, and named payload
  views/setters. It imports neither optimizer passes nor execution code.
- `planning/node_builders.mojo` constructs operation-specific payloads. Scans,
  joins, sorting, row operations, reshapes, grouping sets, and time windows
  encode their overloaded fields here; CSV option normalization stays in
  `planning/scans.mojo`. Builders check storage shape with debug assertions,
  while public option validation and deferred execution errors stay at their
  existing call sites. The flat fields, operation tags, fieldwise initializer,
  and compatibility `_plan_node` factory remain available. List and string
  views borrow their stored values instead of adding copies.
- `planning/context.mojo` holds nodes, source frames, schemas, and per-run
  caches/counters. Execution and provider ports are supplied by the public
  API when a context is constructed and retained when it is copied.
- `planning/graph.mojo`, `properties.mojo`, and `scans.mojo` implement graph
  traversal, identity, schema queries, expression properties, and scan-node
  encoding. `strategies.mojo` holds shared sampling and memory-budget rules;
  `explain.mojo` describes nodes and their streaming capabilities.
- `optimizer/expressions.mojo` and `optimizer/passes.mojo` own expression
  folding and logical rewrites, including predicate, projection, and slice
  pushdown, common subexpressions, and shared-subplan filter handling.
- `planning/physical.mojo` chooses CPU strategies and join order, including
  decisions informed by sampled or measured inputs.
- `query_execution/` interprets the plan, lowers and runs streaming pipelines,
  materializes shared inputs, records observed execution, and offers regions
  for accelerator placement. This namespace is distinct from
  `execution.mojo`, which evaluates bounded expressions over columns.

Dependencies within these layers point from the public API to execution and
physical planning, then to logical optimization and shared plan analysis, and
finally to the node model. Lower layers never import `lazy`, `lazy_api`, or
`query_execution`. Some planning operations require a schema or measured input:
they request it through the context's execution port instead of importing the
executor. Independent-input jobs use that same port. Shared-subplan execution
requests collection through a separate port, preserving the public collection
settings and execution-report behavior. Provider adapters stay in `lazy_api`;
the executor receives only provider-neutral context ports.

`scripts/check_lazy_boundaries.py` checks these import directions and rejects
cycles among the lazy implementation modules. It also keeps raw payload
construction in the builders and packed-field reads/writes in the model,
except for graph hashing/equality/canonicalization, which deliberately inspect
raw storage. The existing eager
`DataFrame`/`LazyFrame` type relationship remains at the public integration
boundary; this check does not impose a new dependency model on eager operators.

The public class retains private method delegates used by planner tests and
provider integrations. Algorithm bodies live in their owning modules; delegates
do not implement a second planner or executor. Plan copying still shares the
existing reference-counted column storage and observed counters, while worker
jobs retain their own prefetch dictionaries.

Benchmark runner freshness, trace discovery, and query-diagram source
fingerprints traverse the implementation recursively so moving code into
subpackages preserves those checks.

## Aggregation implementation

`aggregation/group_by.mojo` owns `GroupBy` and `GroupingSets`, grouping strategy
selection, and the range, perfect-hash and bucket worker jobs. The kernels below live alongside the eager and streaming implementation.

`aggregation/state.mojo` owns `_ReductionPlan`, `_StreamReduction`, merge and
finish jobs, and aggregate-table input/output adapters. Both eager grouping and
streaming execution import this state directly. `aggregation/keys.mojo` handles
struct expansion/repacking and categorical key normalization;
`aggregation/expressions.mojo` provides binding and row-local/reduction checks
also used by ordinary frame operations and query planning.

The extracted code still uses the existing `DataFrame` value type and `concat`
from `frame.mojo`; `GroupingSets` also retains its `LazyGroupingSets` plan type.
These dependencies preserve the existing representations and operations.
`frame.mojo` re-exports the moved symbols. Internal consumers use the
implementation modules directly. `scripts/check_aggregation_boundaries.py`
checks that aggregation does not import frame implementation helpers, streaming
or execution facades, or accelerator dispatch, and has no internal module cycles.

## Eager join implementation

`DataFrame.join` retains its public overloads, key-argument checks, and cross-join
name/overflow validation. `_join_impl` delegates to `joins/eager.mojo`, which
chooses the build side from exact input sizes and row widths, runs
the hash join and assembles the output. Key dtype and struct preparation remain
in that implementation with their original error ordering.

`joins/hash_table.mojo` stores build rows with their key fields. A pointer
table uses salted `ht_entry_t` entries, linear probing and chains of equal
keys. `ScanStructure` probes a
chunk of 2,048 rows and emits every join type (inner, left, right, full, semi,
anti, mark, right semi and right anti). Eager joins and pipeline probes both
run on it; `kernels/join_keys.mojo` keeps the key facts planning reads.

The join modules use the existing `DataFrame` value type. Shared categorical dictionary
normalization for concatenation and chunk-filter jobs stay on the frame.
`scripts/check_join_boundaries.py` enforces the internal dependency direction
and prevents imports of frame implementation helpers or higher execution layers.

## Aggregation kernels

The computational aggregation modules share `aggregation/` with the eager and
streaming orchestration. Their names distinguish the state and table layouts:

| Module | Responsibility |
| --- | --- |
| `scalar_states.mojo` | Mergeable integer, floating, logical and moment states |
| `reducer.mojo` | Typed `Reducer` update/merge/finalize and reduction kernels |
| `dense.mojo` | Perfect-hash layouts and dense group slots |
| `hash_table.mojo` | Radix-partitioned aggregate tables: sinks, distinct tables and finish |
| `function.mojo` | `AggregateFunction` states inline in group rows: update, combine, finalize |
| `ungrouped.mojo` | Ungrouped aggregate sink: per-worker states updated from data chunks, aggregate filters, combine |
| `selected_rows.mojo` | Reduction kernels reading inputs through selected row indices |

Everything imports these modules directly; the old root-level compatibility
modules were removed. Existing dependencies on expression
execution and pipeline buffer facts remain; this move preserves algorithms,
thresholds, state layouts, allocation, ownership and worker behavior.

## Streaming reduction strategy selection

`planning/cost/eligibility.mojo` owns semantic permission for morsel execution:
row-local operations, explodes and unnests, cross products, join kinds and
whether their build rows need a prepared table, and ordered joins. It also owns the expression/operation predicates used by these
checks. It does not import sampling or cost policy. Expression input references
live below both eligibility and observations in `planning/expression_inputs.mojo`.

`planning/cost/sampling.mojo` owns the existing cardinality observations, build-key
bounds and deferred string-density probe.
`planning/cost/aggregation.mojo` combines those observations and the prepared
inline-state capability into one `AggregationDecision`: a morsel pipeline, an
aggregate-table pipeline, or eager execution. The result carries its semantic eligibility reason, preference
reason, sampled counts/bounds, and any key-coding or build-row-number plan.

Execution still prepares empty-frame types, applies key transformations and
opens/narrows inputs. A pending string-key choice is refined at its original
post-narrowing sampling point. Existing predicate order, sampling schedules,
thresholds, budgets, specialized-path traces and execution/report schemas are
preserved. With `DATAFRAME_TRACE_PATHS` enabled, separate `dataframe-strategy:`
records explain the final route; existing `dataframe-path:` coverage events are
unchanged. Plain `explain()` continues to avoid executing or sampling inputs.

The old planning/stream helper imports remain available through re-exports.
The lazy boundary gate enforces eligibility/observation/policy direction and
prevents execution from reintroducing separate `piped`, `insert`, `table` and
`eager` choice variables. Join graph rewriting remains in physical orchestration.

## Shared buffer facts

`storage/facts.mojo` owns the facts found about a buffer's values. The cell
lives inside the buffer's own block (`_BufferData.facts`), so every column and
window onto the buffer shares one answer and a new column allocates nothing
for it. Integer progression is a fact about the values only; a reader checks
its own column's validity. The cache uses atomic loads/stores; concurrent
checks may compute the same immutable-buffer fact, without holding a lock
across worker jobs. No consumer reads metadata through an address cast or
assumes a field offset.

Zone maps publish a private list once through an atomic empty/publishing/ready
state. Readers acquire ready before borrowing the immutable list; a reader that
sees initialization in progress uses the ordinary bounds scan. Losing
initializers discard their private candidate. The existing pipeline-wide
initialization lock still avoids duplicate map construction during normal setup.

A borrowed foreign array's defined rows (`Column._defined_first`/`_defined_end`)
are fixed when the column is made and copied with it. Statistics published on
the buffer cover those rows rather than undefined backing-allocation
prefix/suffix values. `_Buffer.writable` clears the facts and statistics before
values change in place; a private copy starts with fresh ones. Typed field
pointer mutability conversions are confined to atomic cache publication in the
facts module; no payload mutability is exposed.

`scripts/check_storage_boundaries.py` checks the facts module's low-level
imports and requires metadata consumers to use its named methods. Concurrent
publication, real overlapping cache consumers, foreign windows, copy/slice
lifetimes, and mutation invalidation have focused contracts.

## Typed storage ownership

`storage/` owns foreign/owned buffer lifetimes (`buffer`), allocation advice
(`allocation`), packed validity and fixed-width windows (`column`), boolean,
UTF-8 and view layouts (`boolean`, `string`, `string_view`), recursive values
(`nested`, `nested_merge`), field metadata, and synchronized buffer facts.
Storage builders and bitmap helpers stay beside the layouts they construct.
Bulk fixed-width row gathering lives in `kernels/scalar_gather.mojo`; storage
does not import that kernel. `Series` calls it directly.

Everything imports the storage modules directly; the old root-level
compatibility modules were removed. This extraction changes no
algorithms, layouts, ownership rules or thresholds.

The storage boundary gate rejects engine imports through old storage facades,
implementation declarations in those facades, internal storage cycles and
imports of query, expression, kernel or provider execution. Two existing
recursive value seams are explicit: nested columns retain child `Series`, and
categorical child append calls dictionary unification. Logical dtype metadata
also remains shared. Those representation dependencies predate this extraction;
they do not permit storage to select or execute a query. `io/` remains a
separate domain; general regex processing comes from the standalone
`regex_mojo` package.

## Computational kernels

`kernels/` owns work over typed in-memory columns: binary/float arithmetic,
casts and temporal/list operations; gather and mask selection; key hashing,
partitioning, joins, distinct sketches and code remapping; row encoding,
sorting, top-k and rank; fused comparisons, segment statistics and validity
decoding.
Legacy root modules re-export their declarations. Engine and provider imports
use the canonical modules. Existing tests continue exercising legacy imports.

Expression preparation remains above this boundary. `fused_compare.mojo`
binds/evaluates constants and prepares comparisons and selection trees, then
calls the comparison kernel. `table_filter.mojo` binds/evaluates the constants
of a scan's table filters and checks them against the statistics
`kernels/segment_statistics.mojo` keeps with each buffer; `table_scan.mojo`
prunes scan vectors whose bounds prove they cannot match. Neither kernel
imports its adapter or the expression evaluator. The shared eight-lane bitmap
primitive lives in `kernels/validity.mojo`; execution re-exports it for existing
consumers. Existing bound-expression value models and operation tags can be
inputs to a kernel, but binding or query execution cannot run from a kernel.

The kernel gate rejects query/expression execution, provider dispatch, and
legacy kernel facade imports from engine code. It distinguishes the
`BoundExpr` representation from binding behavior. Existing dependencies on
storage, Series/dtype representations, aggregation, text primitives and typed
expression descriptions remain; this PR does not claim an acyclic graph among
all value representations and computational helpers. No route order,
threshold, algorithm, expression timing, layout or ownership rule changes.

## Text and byte processing

`text/` owns byte spans and literal scans (`bytes`), length/predicate and
transform kernels, higher string functions, byte codecs, strict numeric parsing,
and column adapters around the standalone `regex_mojo` engine. The package
also owns the bounded compiled-pattern cache shared by those adapters.
Typed UTF-8/Arrow string layouts,
view blocks and builders remain in `storage/`; categorical code remapping and
value replacement remain computational kernels. Parser, automata, matchers,
and engine tests live in `regex_mojo`; Unicode tables live in `unicode_mojo`.

The text gate rejects query/expression evaluation, providers and file readers
or writers. The strict number parser retains one existing shared primitive,
`io.csv_numeric._pow10_f64`, so CSV conversion and legacy cast conversion keep
their distinct numerical behavior. Expression operation tags and Series/dtype
representations remain data inputs. JSON value/path/decode helpers reside in
`json/`; general Unicode normalization and alphabetic data come from the
standalone `unicode_mojo` dependency.

Everything imports the text modules directly; the old root-level compatibility
modules were removed. This is an ownership extraction: error timing, regex caching and
locking, UTF-8 handling, binary encoding, number conversion, null propagation
and specialized route choices retain their implementations.

## JSON values and typed conversion

`json/` owns token readers/UTF-8 escapes, JSON values, paths, strict numeric
semantics, string-column operations and typed decoding. Shared duration wire
forms live in `json/wire.mojo`. Table JSON/NDJSON readers and writers stay in
`io/`; the old `io.json_wire` module re-exports the same wire functions. Root
`json_*` imports also remain aliases. Engine consumers use canonical modules.

The JSON gate prevents table I/O, binding, query execution and provider imports
from this shared value domain, and prevents engine imports through old facades.
The extraction retains exact implementations, including duplicate/object order,
JSONPath number behavior, Unicode escapes, temporal/duration conversion,
null/empty rules, and error timing. No parser or wire format changes here.

## General Unicode data and normalization

The standalone `unicode_mojo` package owns normalization algorithms, static
tables, the data generator, the full Unicode 17 conformance corpus, and Unicode
15 Alphabetic ranges. It also owns Unicode 16 property lookup and aliases,
the frozen regex character classes and simple folding orbits, code-point range
operations, alphabetic title casing, and shared UTF-8 append/width primitives.
Code-point counting, boundary traversal, slice bounds, reversal, and reusable
character-set trimming also live in that package.
It imports only the Mojo standard library. Pixi resolves
the [public repository](https://github.com/randyzwitch/unicode_mojo) at the Git
revision pinned in the workspace and package dependencies.

`text/unicode/normalization.mojo` adapts borrowed row spans to the package's
reusable normalizer. Dataframe owns null handling, chunks, Arrow layouts,
unchanged-buffer reuse and the output builder. Title casing passes borrowed
row spans and the shared output buffer to the package's reusable title caser.
Its existing Alphabetic word rule and adjacent-neighbor final-sigma rule are
preserved. JSON and shapefile text decoders use the package's UTF-8 encoder.
Length, slice, reverse, trim, padding, and empty-pattern count adapters consume
the shared text primitives. Dataframe retains string-view ownership, nulls,
padding/sign rules, and the existing ASCII-whitespace default for empty strip
arguments; the shared trim set requires an explicit character set.
Vector expression slices and display truncation use those same shared routines.
The standalone `regex_mojo` dependency consumes these properties, simple
folding, and range operations through direct imports.

The text boundary gate still checks the dataframe adapter and legacy aliases.
The dependency's standalone tests cover algorithms and Unicode data; dataframe
integration tests cover storage and execution behavior. All existing Unicode
versions and their observable string semantics are preserved.

## Regular expressions

The standalone [regex_mojo](https://github.com/randyzwitch/regex_mojo) package
owns the regex parser, NFA/DFA engines, capture engines, compiled class
directories, SIMD scans, replacement templates, literal escaping, and the
synchronized bounded pattern cache. Its engine tests, concurrent cache tests,
frozen Polars corpus, and corpus generator moved with the implementation.
Pixi pins the same Git revision in development, host, and runtime dependencies.

`text/regex_adapter.mojo` binds patterns to dataframe operations and owns
column/null handling, borrowed Arrow row spans, output builders, and worker
partitioning. Other text/list kernels consume the public package directly.
Dataframe retains tests for literal-pattern canonicalization, expressions,
selectors, chunk boundaries, null propagation, and worker equivalence.
The old engine and cache modules are removed; the text boundary check rejects
imports or implementations that reintroduce them.
