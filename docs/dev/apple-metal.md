# Apple Silicon Metal backend

Start with the [example and eligibility table](metal-quickstart.md).
For repeated numeric summaries, stable ranking or embedding searches, see
[Reuse a Metal snapshot](metal-resident.md).

Metal runs inside the CPU executor. Apple silicon shares memory between the
CPU and the GPU, so the executor keeps the query and hands Metal the
operators it supports; everything else runs on the CPU in the same query.

```mojo
from dataframe_metal.metal import MetalRuntime

var plan = frame.lazy().filter(col("x") > 0).select(col("x").sum())
var forced = plan.collect(accelerator=MetalRuntime())  # every supported node
var placed = plan.collect()  # engine="auto": by measured cost, see below
print(plan.explain(accelerator=MetalRuntime()))  # HANDOFF metal: ...
```

Metal supports fused global reductions and bounded native-key grouped
reductions. With one or two dictionary-backed string keys, it supports
counts and Int32, Int64 or Float32 sums, means, minima and maxima.
These string keys also support FIRST/LAST, ARG_MIN/ARG_MAX and exact
N_UNIQUE on native Int32, Int64, Float32, Float64 and Bool values.
Numeric value expressions can feed the same grouped reductions.
Reduction value programs read Int32, Int64 and Float32 inputs. Direct
grouped means also read Float64 columns. Separately, a
[Float64 projection](metal-api.md#float64-projection-boundaries) can
combine two fields with literals using integer encodings of binary64. Boolean, ordered and distinct
reductions read packed Bool columns. Float64 value columns support native
MIN, MAX, FIRST, LAST, ARG_MIN, ARG_MAX and N_UNIQUE globally and within
supported groups. These operators read binary64 payloads as integer words.
FIRST and LAST preserve the selected bits. MIN and MAX prefer numeric
values to NaNs, keep the first signed zero on a tie, and return a valid
NaN for an all-NaN group. ARG_MIN and ARG_MAX use the first matching
group-relative position. N_UNIQUE counts all NaNs as one class and both
signed zeros as one class. A null participates according to the expression's
null policy. Independently allocated chunks retain their native values
and validity offsets during these scans.
Accepted expressions and predicates run within the reduction scan.

| Area | Accepted regions |
| --- | --- |
| Numeric reductions | SUM, COUNT, MEAN, MIN, MAX, VAR and STD |
| Values | Native numeric columns and casts, bounded arithmetic trees, unary numeric operations, zero-decimal rounding, clipping, supported division and remainder |
| Standalone projections | One compiled Float32 arithmetic or typed expression from one Float32 source in a contiguous span. Returns the computed column with validity. Unsupported trees stay on CPU. |
| Null-aware expressions | `fill_null`, Float32 `fill_nan`, `eq_missing` and `ne_missing` |
| Boolean and count reductions | ANY/ALL, global LEN, NULL_COUNT and Bool COUNT |
| Exact distinct counts | Native N_UNIQUE globally or within bounded native tuple groups or by one or two dictionary-backed string keys |
| Ordered reductions | Native FIRST/LAST and ARG_MIN/ARG_MAX, globally or within bounded native tuple groups or by one or two dictionary-backed string keys |
| Exact order statistics | One ungrouped median or quantile of a direct Int32, Int64, Float32 or Float64 column. Metal orders row positions with nulls last. The host reads one or two values and applies the CPU interpolation rules. Sorting still requires device scratch proportional to input size. |
| Conditional values | Numeric `when/then/otherwise` chains feeding reductions |
| Filters | Literal ranges, same-dtype column comparisons, null tests, AND/OR/NOT |
| Plain UTF-8 filters | One literal prefix, suffix or contains test, optionally negated, on standard large UTF-8 storage. A projection of source columns may follow. Forced execution accepts patterns up to 256 bytes. Regex, native string views and unmeasured automatic placement stay on CPU. |
| Grouping | Up to four Bool, Int8/16/32/64, UInt8/16/32/64 or Float16/32/64 keys, at most 65,536 groups including null tuples |
| Dictionary label filters | Categorical prefixes and suffixes, plus literal prefix, suffix and contains on UTF-8 with direct codes. The host matches at most 4,096 immutable labels and 1 MiB of dictionary data. Metal tests the row codes against that set. |
| String grouping | One or two dictionary-backed string keys with row counts, non-null counts of keys and Int32/Int64/Float32 columns, Int32/Int64/Float32 sums, means, minima and maxima, and reductions over supported numeric value expressions. Up to four distinct numeric value columns per scan. Packed direct reductions share per-group counters and numeric states. |
| Lag and lead | Ungrouped shifts on Int32, Int64 and Float32, for a single selected expression or a whole frame of compatible columns. Vacated positions are null. Explicit fills and skipping nulls stay on CPU. |
| Input layout | Native nullable columns, slices and chunked inputs |
| Ordering | Supported native multi-key sorts and bounded Top-K over resident frames |
| Equijoins | Inner, left and right joins over supported native or dictionary-encoded keys in resident frames |
| CPU execution | Unsupported input types, operators and expressions |

Supported regions still require matching measurements before automatic
placement selects Metal. The existing filtered-SUM fast path compares a
numeric predicate column with numeric literals. The value and predicate
columns may differ; all nine native dtype pairs are supported, including
columns with different chunk boundaries. Results equal the CPU's: integer
sums are exact and raise the CPU's overflow error; Float32 sums use Kahan
compensation per GPU thread and can differ from the CPU in the last bits.
Native column chunks and their validity bitmaps are read in place, without
coalescing or copying their values. Each chunk retains its own value and
bit offsets. The reductions queue into separate partial-result ranges and
share one final synchronization and readback; chunk count does not multiply
the full reduction grid.

A single `when(predicate).then(col("value")).end().sum()` can use the
same filtered sum as an explicit range filter. A false or null predicate
contributes nothing to the sum or its minimum count. This avoids compiling
the general conditional program for this case. Explicit alternatives,
computed branches and mixed output bundles retain their own planning.

One projection can also combine `sum`, `count` and `mean` over up to four
distinct Int32, Int64 or Float32 columns, with the same optional range filter.
Aliases of the same input share their sum and non-null count. A single GPU
scan evaluates the predicate once and accumulates every requested field;
different input chunk boundaries are intersected into native views. Count
returns Int64 and mean returns Float64. Int32 and Int64 sums return Int64.
Float32 sums return Float32. All sums honor `min_count`. Empty means are
null and empty counts are zero. The integer mean can still be representable
when the sum exceeds Int64 range.

Direct ungrouped Float64 sums and means share bounded GPU partials with
counts on the same column. The host checks a bound derived from the
input bits before returning a result. See [Float64 sums and means](metal-api.md#float64-sums-and-means)
for the exactness test, memory limits and CPU replay rules.

Global Float32 means accumulate exact integer exponent bins on the GPU and finish
in Float64 on the host, without GPU Float64 arithmetic. If the finite input's
significant-bit span and count cannot prove the CPU's Float64 additions
exact, the CPU adjudicates the result in its own accumulation order. This
preserves the CPU's behavior for extreme dynamic ranges and cancellation.
Compensated Float32 sums with non-finite partials also use CPU adjudication,
including finite inputs whose GPU partials overflow Float32.
The common path uses three bins for values whose significant bits fit between
2**-53 and 2**43, such as ordinary prices and sensor readings. A device flag
detects any contribution outside that window and retries with all nine bins;
large finite values and subnormals retain the same supported semantics. The
kernel also specializes for the number of distinct aggregate fields.
For projections containing a Float32 mean, a schema-only remap packs Float32
fields into a prefix while preserving output order and aliases. Exact-bin
registers and block reductions are compiled only for that prefix; integer
fields keep their native integer reductions. These projections use the
`exact_float:typed_v1` calibration revision so earlier measurements are not
reused for the specialized kernels.

Typed numeric and null-aware expression chains use scalar accumulator schedules
inside the existing reduction kernels. The planner records each operation's
arity; chains of up to three operations use fixed scalar steps, and longer
chains use a scalar loop. Integer chains feed statically assigned reduction
fields directly; Float32 chains keep the shared field evaluator alongside their
exact aggregate state. This avoids indexed interpreter stacks while retaining
native rounding, null validity and eager checked intermediates.
Nested numeric/null-aware trees use host-assigned scalar registers, with frame
sizes of two, three, four or eight. Their operand locations are resolved before
submission. Conditional expressions retain the general interpreter and lazy
branch evaluation. These kernels use the `typed_reductions:v3:scalar_registers`
calibration revision.

A single SUM may reduce a binary `+`, `-` or `*` expression, for example
`(col("price") * col("quantity")).sum()`. Both columns must have the same
native dtype (Int32, Int64 or Float32). An operand may instead be a matching
typed literal or an exactly representable untyped numeric literal, on either
side. Arithmetic, the optional common filter and the reduction run in one GPU
scan without an intermediate result column. Operand nulls discard that row;
integer intermediate overflow is detected even if a final sum would cancel.
Overflow and non-finite Float32 partials use CPU adjudication. These shapes
have separate `arithmetic_sum:` calibration keys. Deeper arithmetic uses the
bounded tree path below. Explicit casts can reconcile native operand types;
integer true division and Float64 arithmetic inside this reduction stay
on CPU. The general value program also supports native numeric operations
described below.
Arithmetic expressions can also appear inside SUM, COUNT and MEAN in the
same projection as column aggregates, for example:

```mojo
frame.lazy().filter(col("p") > 0).select_exprs([
    (col("price") * col("quantity")).sum().alias("sales"),
    col("discount").sum().alias("discount"),
    col("quantity").count().alias("quantity_count"),
])
```

Up to four distinct aggregate values share one scan and range predicate.
Repeated SUM/COUNT/MEAN of an identical expression share its computed value
and reduction state; expressions using different operators or literals retain
separate states. Four binary expressions may read eight distinct value
columns plus an independent predicate column. Operands retain the same dtype,
literal and null rules as the single arithmetic SUM. COUNT checks integer
intermediate overflow even when no sum is requested. Float32 means use the
same exact-bin finish and CPU-order proof described above. These projections
use `composed_reductions:v2:typed_fields:` calibration keys for the general
composition kernel; the compact all-Float32 kernel retains its v1 keys.
A schema-only remap groups Float32, Int32 and Int64 fields while preserving
output aliases and order. Native dtype branches and reduction states are
compiled for those groups, including Int64 accumulation for narrow integers
and split upper/lower words for Int64. COUNT-only fields omit unused sum
collectives while retaining checked integer expression evaluation.
Subnormal arithmetic operands
and possible gradual underflow use CPU adjudication because Metal arithmetic
can flush these values to zero before reduction. The existing single arithmetic
SUM and pure column aggregate paths keep their specialized kernels.

A projection with one arithmetic value and otherwise Float32 column
aggregates uses a compact typed kernel. It carries no integer reduction
state; a mean-bearing prefix uses exact bins, while independent trailing
sums use Float32 compensation. Output aliases retain their requested order.
Compact projections without a mean specialize by predicate dtype: Int32
comparisons stay native, and unused predicate branches and state are compiled
out. Exact-mean projections retain their existing traversal and predicate
path.
Supported composition regions stay fused before CPU common-expression
materialization. The pipeline adapter can also re-inline eligible shared
arithmetic values across row-local definitions; it declines unused checked
work and expressions evaluated before filters. These are schema-only
transformations in the Metal backend; the CPU optimizer is unchanged.

New fused projections have separate `fused_reductions:` calibration keys;
without a measurement they stay on CPU in automatic mode. This reduction
path excludes Float64 input columns.

A projection can also combine native `min` and `max` over up to four
distinct Int32, Int64 or Float32 columns, with the same optional range
predicate. Aliases and MIN/MAX on the same column share a scan and reduction
state. Empty or all-null inputs return typed nulls. Float32 extrema compare
ordered integer keys, preserving subnormals and infinities without floating
arithmetic on the GPU. NaNs are skipped when a numeric value exists;
all-NaN fields and extrema tied between opposite zero signs use CPU
adjudication to preserve the CPU's payload and tie behavior.
These native-column regions use `native_extrema:v1:` calibration keys and remain
on CPU in automatic mode until measured for the current build and layout.

Float32 range predicates use ordered integer keys when a bound is near
zero, preserving subnormal comparisons, signed-zero equality and NaN
exclusion even when Metal's floating comparisons flush denormals. Normal
bounds retain native floating comparisons.

The explicit-copy reference path packs unaligned validity windows in bytes
and SIMD batches. It does not copy an entire unaligned bitmap one bit at a
time. These operations live in `dataframe_metal`; CPU storage helpers are
unchanged.

For example, a range on an Int32 quantity column can filter a Float32 revenue
sum. Predicate nulls discard rows; value nulls are skipped by the sum. The
columns' chunk boundaries are intersected into native views, without making
a filtered column or coalescing either input. Predicates on multiple columns
use the Boolean program described below. Cross-column sums use distinct
`cross_filter_sum:<predicate dtype>:<value dtype>` calibration keys; the
single-column estimates are not reused for these larger memory reads.

Adjacent native slices that share both value and validity owners can share a
zero-copy mapping while retaining their original logical ranges. Composition
batches those ranges into one submission when every input has one shared
native span, preserving each segment's grid stride and partial-output order.
Separate allocations, gaps, reordered windows and different bitmaps keep their
separate ranges. Physical input layout still distinguishes calibration keys;
the changed Metal build identity invalidates earlier submission profiles.
Batched and ordinary compositions use separate compile-time kernel variants.
The ordinary variant removes the batch-table lookup and row-base pointer
arithmetic; both variants preserve the original per-segment reduction grids.

**CPU selections.** With streaming and forced Metal execution, global
SUM/COUNT/MEAN/MIN/MAX over Int32, Int64 and Float32 columns can consume the
CPU schedule's retained output. This lets a CPU filter, including a string
predicate, or a join feed the reducer through row indices. The GPU reads the
source values and validity in place. Duplicate join rows remain distinct,
and joined columns can use different row mappings.

The batches own their source columns and row lists until the device queue
finishes. Values computed in worker caches are copied into owned batch
storage before those caches are reused. The final handoff does not gather
selected source payloads into full intermediate columns. Join construction
and decoding still contribute to producer time.

A storage layout the selected-input reducer cannot bind uses the already
completed batches through the ordinary column path. The CPU producer runs
once for this layout fallback. Profiles identify a native selected-input
submission as `handoff selections`; data-fault adjudication retains the CPU
policy described below.

Automatic placement can compare the full cost of a streaming filter or join
followed by a supported scalar reduction. A calibration capture measures
both producing the selections and reducing them, and checks the native
result against the supplied reference. Its key includes the physical input
layouts, filter selectivity and join build cardinality. Join costs use the
probe input's row count, including when optimization reorders the sources.

The ordinary placement rules apply with a missing measurement, a custom
batch size or non-streaming execution. When the streaming CPU plan wins,
a repeated collect can skip a full layout comparison if the fitted costs
rule out both alternatives for the probe's row count, chunk layout and number
of aggregate outputs.
If a selected layout declines at execution, the CPU finishes the reduction
from the batches already produced.

For a streaming join followed by integer sums and counts, an explicit Metal
runtime lets the CPU workers consume each match directly. The device merges
their wide sum and validity-count states in one launch. A profile reports
`handoff integral partials` and the bytes used for the worker states.

**Revision-specific GPU validation.** From a clean checkout of the exact PR
or release commit on a trusted Apple silicon Mac, run the receipt workflow.

```sh
scripts/test_metal_local.sh --receipt build/metal-receipt
```

Use a fresh output directory under the ignored `build` directory or outside
the checkout. Attach `receipt.json` and `validation.log` to the PR or release.
The receipt records the commit, compiler, macOS SDK, MAX SDK, device and
worker identity, completed contract names and actual skip count. The selected
contracts cover automatic placement with missing and matching calibration,
identity mismatch checks, memory-budget rejection and numeric replay. A
separate device binary verifies exact Float32 division fixtures. A failed
device probe or missing required result leaves a log without a receipt.
Run `scripts/test_metal_local.sh` to execute the full hardware suite.

**Placement.** `engine="accel"` (or passing a `MetalRuntime`) hands Metal
every node it supports. `engine="auto"` places supported pipelines by measured
cost. Set `DATAFRAME_HANDOFF_CALIBRATION` to a profile path or install a
profile for discovery. An empty override disables discovery. Queries without
a matching measurement keep their fused CPU pipeline.

Development builds deliberately ignore calibration files. A passing source
suite can therefore include placement tests that return early. Run these
contracts against freshly built packages on the Mac with

```sh
DATAFRAME_THREADS=4 pixi run --locked python scripts/check_packaged_metal.py
```

This check builds the CPU and Metal modules under `build/placement-package`.
Before each calibration case the driver compares the running provider
identity with `provider.json`. Each case starts in a fresh process so
that a previous case cannot warm the next query. The tests use controlled
cost profiles to check routing, invalidation, replay and memory limits.
They do not install a profile or measure performance. The driver also
checks Float64 arithmetic and comparisons on misaligned chunks, with
constrained device memory and after falling back to CPU.

The same binary then runs the [public example](../../examples/metal_api_profile.mojo)
in a separate process with calibration discovery disabled. Its strict
checks require CPU parity, the expected device for each case and no
automatic launches. The [reporter](../../scripts/metal_profile_report.py)
checks every named case in `build/placement-package/metal-api.log`.
The local hardware suite includes this step.

For a broader check after combining branches, include all contracts in
the `execution.*` groups. This covers backend behavior, lifecycle, execution
modes and reporting across test directories. Run on an Apple silicon Mac
with the native Parquet reader available.

```sh
pixi run --locked prepare-native
DATAFRAME_THREADS=4 pixi run --locked python scripts/check_packaged_metal.py --execution
```

Each contract runs serially in its own process against the same provider
build. CSV and IPC tests write to a temporary directory under the package
build. The strict public profiles run once after the contracts pass.
The selected contract count includes CPU behavior and fallback checks.
Use the public profile report for device and launch counts.

On Apple silicon, run the device probe, package build, repeated capture and
holdout placement audit together:

```sh
DATAFRAME_THREADS=8 pixi run --locked metal-calibrate
```

Each run writes the identified packages, raw measurements, versioned profile
and `audit.json` under a fresh directory in `build/metal-calibration`. The
audit reports the device and worker identity, calibration status, first and
subsequent profiled timings, placement reasons and completed GPU launches.
A verified CPU result is valid if the fitted costs favor CPU execution.
Use `--sizes N N N --audit-size N` to change the measured and held-out row
counts for reductions. Use `--relational-sizes N N N` to adjust Top-K and
equijoin training sizes. Default sizes span small and multi-million-row
reductions where memory allows. The driver budgets one eighth of physical
memory for estimated fixture and workspace costs, at 192 bytes per reduction
row and 512 bytes per relational row. This estimate cannot guarantee available
RAM. The resulting combined profile covers all three workload families.
Use the task's printed `-O3 -I` options to build a separate
application against those packages. Run it on the measured Mac with the same
`DATAFRAME_THREADS` and the printed `DATAFRAME_HANDOFF_CALIBRATION` setting
to opt into the profile.

Build the packages first so the measurements carry actual CPU and Metal
source/compiler identities. Build both the capture program and application
with `-O3` and the same compiler settings. A source checkout has no valid
calibration identity. Capture on the target Mac with the application's CPU
worker budget, and keep the packaged artifacts for the application:

```sh
python3 scripts/build_package.py --output dist
mojo build -O3 -I dist benchmarks/metal/bench_metal_calibration.mojo -o build/metal-calibration
DATAFRAME_THREADS=8 python3 benchmarks/tools/apple/metal_calibration.py capture build/metal-calibration build/calibration
export DATAFRAME_HANDOFF_CALIBRATION=/absolute/path/printed/by/the/capture/driver.json
```

To install a profile on the target Mac, run
`benchmarks/tools/apple/metal_calibration.py fit capture.jsonl --install`.
It publishes the measured profile under `$XDG_CACHE_HOME` (default
`~/.cache`) for the packaged CPU build and worker count. To measure startup
for every shape, the capture driver starts a fresh process for each shape and
scale and requires paired first and warm samples before publishing a profile.
Its `capture.jsonl` retains each checked sample. Use `--sizes ROWS ROWS ROWS`,
`--repetitions N` and `--rounds N` to select the measured population and repeats.
The older bulk `build/metal-calibration 5` command shares one process across
44 shapes per scale, so only its first shape measures process startup. Profiles
from that warm-only workflow retain their existing placement behavior; recapture
with the driver to price startup on every region. The fitter records
the excess of the first submission over warm execution. Auto charges that
cost on first use. Capture times both streaming and materializing CPU execution.
When every capture for a layout includes both modes, auto can use the cheaper
one for a complete, optimized pipeline over a resident frame at the captured
batch size (65,536 rows). With `streaming=False` it prices the materializing
CPU executor. Each collect credits the estimated advantage of warm Metal over
the eligible CPU executor toward startup for that shape. A successful
submission marks the shape warm on the reusable Metal context. If materializing
execution fails its answer check or raises, the capture records
`cpu_materialized_error` and retains the verified streaming CPU and Metal timings.


When a workload wins on Metal over a limited range of row counts, capture at
least two fresh rounds across scales below, inside and above that range. Fit
the bounded profile to a separate file:

```sh
python3 benchmarks/tools/apple/metal_calibration.py fit build/calibration/capture.jsonl --warm-windows --output-dir build/window-profile
```

This profile includes only exact layouts with at least three consecutive
measured sizes where every round cleared the measured timing margin against
the fastest measured CPU executor. The fitted range stays inside those
observations, and the profile still charges measured startup. Use
`DATAFRAME_HANDOFF_CALIBRATION` to test the file and
`profile(engine="auto")` to verify completed Metal launches on separate sizes
and inputs before installing it.

Top-K and equijoin capture use separate binaries with the same driver
and format. Use the same identified packages for both capture and the
application.

```sh
mojo build -O3 -j 1 --target-accelerator metal:1 -I dist benchmarks/metal/bench_metal_topk_calibration.mojo -o build/metal-topk
mojo build -O3 -j 1 --target-accelerator metal:1 -I dist benchmarks/metal/bench_metal_equijoin_calibration.mojo -o build/metal-equijoin
DATAFRAME_THREADS=8 python3 benchmarks/tools/apple/metal_calibration.py capture build/metal-topk build/topk-capture --workload topk --rounds 2
DATAFRAME_THREADS=8 python3 benchmarks/tools/apple/metal_calibration.py capture build/metal-equijoin build/equijoin-capture --workload equijoin --rounds 2
```

Top-K measures the bounded sort before its final slice. Equijoin keeps the
4,096-row build table fixed while varying the probe size. It exercises unique
and duplicate build keys. Exact join calibration keys include the build size,
so a measured profile applies only to matching geometries. Both corpora cover
single and independently chunked layouts with and without null inputs.


The same Top-K binary has an optional `filtered-topk` workload. It
measures a retained Int32 filter followed by a stable descending ranking
of Float64 scores with nulls last. The first 32 matching rows in rank
order include an Int64 source identifier. An independent counting sort
checks that ties keep source order. Modes 1, 2 and 3 select 1, 9 and 15
of 16 buckets respectively, before missing predicate values are excluded.
Mode 0 retains the mixed-key benchmark. The default local calibration
grid is unchanged.

```sh
DATAFRAME_THREADS=4 python3 benchmarks/tools/apple/metal_calibration.py capture build/metal-topk build/filtered-rank --workload filtered-topk --rounds 2
DATAFRAME_THREADS=4 DATAFRAME_HANDOFF_CALIBRATION="$(find build/filtered-rank/profiles -name 'metal-calibration-*.json' -print)" build/metal-topk audit 98317 1 4 2 5
```

Check the used `TOP_K` row for placement. A final host slice can follow it.
The planner samples filter density, so even equal thresholds can map to
different layout keys. Filtered Top-K capture records density keys with
fewer than three distinct input sizes in `unpriced_density_scales` and
retains all their samples in the evidence file. If no key qualifies,
capture fails. An unmeasured layout or an unfavorable cost estimate can
keep the ranking on CPU. These runs do not install a profile.

To verify a fitted profile, run a different row count with the binary's
`audit ROWS NULLS CHUNKS MODE REPS` command. Audit uses a different fixture
seed, checks every public result, and reports each operator's completed
launches. For example, set `DATAFRAME_HANDOFF_CALIBRATION` to the candidate
profile and run `build/metal-topk audit 39997 1 1 0 120` with the same worker
budget. The first and later records show when automatic placement changes.

For application-specific workloads, the same fitter accepts JSONL from
`dataframe_metal.calibration_capture.capture` with a nonnegative
`capture_round` ID added to each fresh-process record. Supply an independently
checked reference result for each captured unit. For a bounded sort with a
trailing slice, capture the sort prefix from the optimized placement plan and
verify the original sliced query separately.

On a warm context, automatic placement compares the observed time of each
completed Metal execution with the fitted time at that row count. Four
successive observations for the same calibrated shape, each less than a
second after the previous one, can raise its estimated Metal cost. The
multiplier is 90% of the smallest observed-to-fitted ratio and takes effect
only above 1. This lets the next collect choose CPU when a sustained series
of Metal executions runs slower than predicted. The adjustment expires one
second after the fourth observation and resets when the Metal context changes.
Only automatic executions completed on the GPU within the calibrated row
range contribute observations.

The built-in capture uses 50M, 75M and 100M rows, eleven representative operator
shapes, contiguous/eight-chunk inputs and independent nullable masks. Optional
row counts follow the repetition count. It checks answers against a periodic
scalar oracle, includes shared Float32 arithmetic SUM/COUNT/MEAN and mixed
Float32-mean bundles, mixed MIN/MAX/SUM/COUNT/MEAN projections, arithmetic
extrema and multi-column AND/OR filters. It rotates the order of streaming CPU,
materializing CPU and Metal trials and records unsupported or
CPU-adjudicated cases explicitly. Every Metal timing requires direct GPU
execution. These are development calibration workloads, not external-suite
performance results.

For grouped `first`, `last`, `arg_min` and `arg_max`, the ordered calibration
driver generates balanced and skewed Int32 keys with one or eight independently
allocated chunks per column. Use the same identified packages for this run.

```sh
mojo build -j 1 -O3 -I dist benchmarks/metal/bench_ordered_calibration.mojo -o build/ordered-calibration
DATAFRAME_THREADS=8 pixi run -e oracle python3 benchmarks/tools/apple/bench_ordered_calibration.py build/ordered-calibration build/ordered-study
```

Each training case starts in a fresh process and checks a scalar reference.
The controller fits the normal placement profile, then compares public CPU,
materialized CPU, forced Metal and automatic collection at separate row counts.
Held-out inputs use different key labels and payload values, with nullable
endpoints and an all-null group. DuckDB independently checks every group,
its order and its group-local extrema positions. The first and final
collections in each process are reported separately.
`holdout.jsonl` contains the original samples and actual completed GPU launch
counts from separate profile runs. `summary.jsonl` records the observed device
choice and faster measured engine for each held-out case. To compare fully
resident Metal, add `--warmup-rows N` with a measured row count at which
auto selects Metal for each layout. Each fresh process first submits that
larger ordered query through public auto placement and checks that its GPU
launches completed, then measures both the first and final target collections. `--reuse-capture FILE` reuses
the original training records when comparing fitters.

To inspect joins that differ from the fitting data, run the calibrated
Apple report on an idle machine using the same worker count, packages and
profile as the calibration. The following assumes the calibration output
is under `build/mac-profile` and used four workers. The report replaces
its output directory, so give it a fresh location.

```sh
run="$PWD/build/mac-profile"
mkdir -p build/reports
APPLE_THREADS=4 APPLE_PACKAGES="$run/packages" \
  APPLE_CALIBRATION="$(find "$run/profiles" -name 'metal-calibration-*.json' -print)" \
  APPLE_OUT="$(mktemp -d "$PWD/build/reports/apple.XXXXXXXX")" \
  pixi run -e oracle report-apple-quick
```

The **Skewed join holdouts** section compares CPU, forced Metal and auto
on the same fragmented input. One quarter of the probe rows target a
single key before masking nulls. Each valid row matches either one or 16
build rows. The worker checks every output pair outside the timing interval.
Use the placement replay to distinguish actual device work from CPU
fallback. The report keeps errors and timeouts visible. These cases appear
in `performance.json` under `join_holdouts` and stay outside model fitting
and external suite ratios.

For application workloads, call `dataframe_metal.calibration_capture.capture`
with a supported `LazyFrame`, independently computed expected `DataFrame`
and at least three repetitions; save its returned JSON as one line. Capture
at least three distinct sizes per query/layout key, and pass the JSONL file
to the same fitter. The runtime profile contains the fitted models and identity.
Its relative `evidence_file` points to the immutable full profile with
`capture_records` and `skipped`. Keep that file for reproducibility. Placement
can load the runtime profile alone. Older combined profiles still work. Query constants, output work, chunk counts and bitmap presence are
part of the key; calibrating one layout does not measure another.

The fitter estimates time per executor from median samples at each size.
For Metal placement it fits a nonnegative line that covers every observed
paired CPU-to-Metal time ratio, giving each training scale equal weight in
relative error. It adds a switching margin for timing noise. Placement stays within the measured row range.
The fitter publishes each profile under an immutable, content-addressed
filename. Selectivity and value distributions can change runtime even for
the same schema. Recalibrate with representative data after changes.

When a filter or projection feeds a reduction over a single resident frame,
repeated collects can reuse the physical layout key for that pipeline. The
plan must retain the same node graph and library-owned input buffers. A
projection can reorder or omit source columns when the remaining columns
still refer to their original values, offsets and validity buffers.
Borrowed or externally mutable inputs require a fresh layout check. Each
collect still compares current CPU and Metal costs and accounts for GPU startup.

For a complete resident pipeline with an unfamiliar chunk layout, calibration
can also identify which CPU executor to use. This requires at least two
distinct measured layouts for the same pipeline, operator, literals, input
types, validity bitmap kinds and outputs. Every paired timing at every
measured scale must favor materializing CPU. The preference applies only in
the row range covered by all those layouts, with optimization enabled and
the default batch size. An exact layout entry takes precedence. Metal still
requires a matching layout and measured device cost.

Profiles must match both source/compiler build IDs, the device/host power
and thermal state, and the effective CPU worker budget. A CPU rewrite, new
Metal kernel, compiler/SDK update or thread change requires new measurements.
Legacy unversioned profiles, missing keys, out-of-range inputs and identity
mismatches stay on CPU. Replacing a file at an already cached path also stays
on CPU if its models differ from the cached ones. Use a new profile filename.
`dataframe_metal.calibration.calibration_status()` explains identity rejection
without constructing a GPU context.

Automatic collection uses the existing pipeline planner, which preserves
physical input chunks. Profiles store conservative CPU pipeline models under
`operators`, and layout-specific Metal models under `regions`. When several
measured queries share a CPU pipeline key, its CPU model is a lower envelope
across them, so pooling does not inflate CPU cost to favor Metal.
Unmeasured region layouts remain on CPU even when their pipeline key matches.

`explain(engine="auto")` shows actual placement in its `PIPELINE` lines.
The older `PLACE` lines describe a separate schema-only handoff mechanism;
versioned profiles do not supply costs to it. `profile(engine="auto")` now
executes the same placement policy as `collect(engine="auto")`.

Execution reports identify each pipeline by its terminal node and record
`result_device`, `device_status`, `fallback_reason`, submitted and completed
GPU launches, transfer bytes and synchronization waits. A Metal result requires
completed kernel evidence. Empty reductions report `no_device_work`, with zero
launches, and CPU fallbacks include their reason. A CPU producer feeding Metal
remains visible as a separate CPU pipeline. A pipeline that adjudicates a device
fault on CPU retains its launch counts and records `result_device="cpu"`.
Whole-query retries retain the discarded attempt with `result_used=False` and
identify the CPU result as another `execution_attempt` under the same `query_id`.
Shared subplan producers retain their own pipeline records, with node IDs after
the consumer plan's range, so reused CPU work is included without ID collisions.
`plan_id` is zero for the consumer and distinct for each shared producer.

Set `DATAFRAME_EXECUTION_TRACE` to a writable JSONL path to append one record
per executed pipeline, including CPU pipelines, for automatic or explicit
execution. Records use `dataframe-pipeline-observation-v1`; `query_status`
identifies successful or failed collection. `context_wall_ms`, `input_wall_ms`,
`device_work_wall_ms` and `finish_wall_ms` are host elapsed phases.
`device_work_wall_ms` includes submission, copies and synchronization; it is
not GPU-only kernel time. `synchronize_wall_ms` overlaps the device-work phase.
Unavailable phases have value -1 and `phase_timing_kind="unavailable"`.

The legacy `DATAFRAME_METAL_PLACEMENT_TRACE` remains a partial trace of provider
handoffs. Coverage receipts retain detailed pipeline evidence; an absent
CPU-adjudication marker or a placement label alone does not prove GPU execution.
Capture timings continue to use direct GPU completion checks.

Pipeline data faults retain CPU semantics: overflow, non-finite compensated
partials and gradual-underflow cases are adjudicated on CPU. Hardware and
allocation failures propagate as errors.

### Selection handoff measurements on November 17, 2026

Measured on an Apple M1 with eight CPU workers at source revision
`f533fcc04da81e8fb634f205b3f2059203e05f70`. Each row below compares the same
CPU producer and compiled binary across three execution paths. Values are
median milliseconds over five repetitions, with complete result checks.

| Input rows | CPU | Materialized Metal | Retained selections |
| --- | ---: | ---: | ---: |
| 1M | 6.597 | 13.509 | 13.741 |
| 5M | 26.661 | 50.483 | 48.629 |
| 10M | 51.156 | 97.874 | 91.192 |

Retained selections reduced elapsed time versus materialized Metal by
about 3.7% at 5M and 6.8% at 10M, but took 1.7% longer at 1M. CPU was
faster in all three cases. The calibration belongs to the measured packaged
build; source or compiler changes require a matching new capture.

A separate direct-GPU calibration covers 44 layouts at each size. The
counts below indicate where the measured Metal median was below the CPU
median; they are not universal placement thresholds. Automatic placement
uses the identity-matched profile for the application and its hardware.

| Input rows | Layouts faster on Metal |
| --- | ---: |
| 1M | 3/44 |
| 5M | 16/44 |
| 10M | 23/44 |
| 25M | 25/44 |
| 50M | 23/44 |

The representative suite comparison used H2O inputs with 10 million rows
and PDS-H SF1 with 6,001,215 lineitem rows. MetalRuntime-requested execution
had a narrowly lower median in one of 21 cases (PDS-H base q6, about 0.6%);
CPU had the lower median in the other 20. These are
end-to-end runtime comparisons: unsupported work can remain on CPU, and
the collection audit does not certify a GPU launch for every query. All
measured answers were checked against DuckDB. This report tier is below
the repository's 100M/SF10 large tier; these results do not establish a
historical large-query performance reversal.

Native validation recorded 241 passing contracts and 2 failures, with
all 16 native probes passing. Empty copied packed-logical input and
grouped ordered FIRST/LAST parity also fail on the pre-selection baseline.
Those failures remain recorded separately from the passing selection tests.

### Pricing Metal startup against both CPU executors on M1

An eight-worker M1 Mac mini ran a resident Float32 filter followed by SUM,
COUNT, MEAN, MIN and MAX. Calibration used 10M, 20M and 40M rows. The
table shows wall time on three other sizes. Both auto policies ran in the
same executable with profiles fitted from the same captures. The previous
policy priced only streaming CPU. The new policy could also choose the
materializing CPU executor. Each cell is the median across five fresh
processes, with engine order rotated across runs.

| Rows | First collect, previous / new (ms) | 128 collects, previous / new (ms) | 128 collects, materializing CPU (ms) | 128 collects, forced Metal (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 15M | 27.0 / 16.8 | 2,550 / 1,706 | 1,666 | 2,452 |
| 25M | 42.6 / 26.2 | 2,972 / 2,743 | 2,699 | 2,897 |
| 35M | 59.2 / 37.0 | 3,882 / 3,701 | 3,692 | 3,845 |

Separate traces showed the previous policy first used Metal on collects
5, 3 and 2 respectively. The new policy stayed on materializing CPU for
all 128 collects at each size. Its cumulative time finished within 2.4%
of that CPU control at every size. Forced Metal took longer than the same
CPU control over 128 collects at each size. A separate controlled profile
that priced warm Metal below both CPU executors confirmed the first five
collects used materializing CPU and the sixth launched Metal.

DuckDB verified all five output values for all 9,600 timed collects.
These results apply to this resident query, layout and worker count.

### Historical measurements on an M1 Mac mini

These earlier, unversioned measurements are historical context and cannot
be loaded as current automatic-placement profiles.

`bench_handoff`, best of 5 warm runs from 10 thousand to 200 million rows,
against the CPU executor on 8 threads, with every Metal answer checked
against the CPU's. Each engine's times are fitted to a fixed cost plus a cost
per row; the table gives where the fits cross and what they give at 50
million rows (single runs at that size vary by a few milliseconds on this
machine). Metal's fixed cost is about 0.8 ms per hand-off; the column is read
in place.

| Operator | Metal estimated faster from | At 50 million rows (CPU / Metal) |
| --- | --- | --- |
| Int32 filtered sum | about 2.8 million rows | 23.2 ms / 9.4 ms |
| Float32 filtered sum | about 7.9 million rows | 14.0 ms / 9.7 ms |
| Int64 filtered sum | about 28 million rows | 17.1 ms / 16.5 ms |
| Float32 sum | never: the CPU runs near memory bandwidth | 4.5 ms / 9.4 ms |
| Int32 sum | never: the CPU runs near memory bandwidth | 4.6 ms / 9.8 ms |
| Int64 sum | never: 64-bit integer work is slow on the GPU | 8.1 ms / 17.9 ms |

The crossovers come from the fitted calibration; `engine="auto"` with it
keeps the plain sums on the CPU at every size. Until #1023, the CPU summed
Float32 one row at a time, and Metal looked faster from about 1.9 million
rows; that margin was the CPU's slow loop, not the GPU.

An earlier Metal core ran whole plans and was 30 to 250 times slower than
the CPU per row, at every data size measured. It stored every value as a 21-byte generic cell, ran
expressions through a per-row interpreter, emulated floating point in
software, and ran several kernels serially to reproduce the CPU's summation
order. It was removed rather than repaired. Its source remains in git history
at commit `d51540d4` (`dataframe_metal/`) for reference.

## What the package holds

- `dataframe_metal/metal.mojo`: `MetalRuntime`, `default_runtime()`,
  `metal_installed()` and the calibration entry points. `MetalRuntime`
  validates its arguments and owns a lazy device service. Constructing it
  does not create a GPU context.
- `dataframe_metal/provider.mojo`: the provider functions the core calls
  (docs/dev/design/accelerator-contract.md), including the three for hand-off.
- `dataframe_metal/handoff.mojo`: which regions Metal accepts, their
  calibration keys and estimates, and their execution;
  `dataframe_metal/accelerator/gpu/filter_sum.mojo`: the kernels. The core never imports
  `dataframe_metal`; `scripts/check_accelerator_boundary.sh` enforces that,
  and also keeps tests outside a short Metal list from importing it.
- `dataframe_metal/accelerator/gpu/`: device detection (`target`,
  `identity`), the device service and per-query scope with byte budgets
  (`query_scope`, `scratch_pool`), and typed columns uploaded, read back or
  wrapped in place (`typed_storage`).
- `dataframe_metal/accelerator/faults.mojo`: the data-fault marker. When a
  kernel reports a data fault (overflow, a failed strict cast, an
  out-of-range temporal value), Metal reruns the query on the CPU and returns
  the CPU's outcome, since the CPU decides evaluation order. Profiles of such
  a query carry `fault_adjudication="cpu"`.

Building is unchanged. Metal is the default provider (`-I .`); on Linux
`installed()` is False. `-I providers/cpu -I .` compiles no GPU code.
`DATAFRAME_ACCEL_DEVICE` and `DATAFRAME_ACCEL_MEMORY_LIMIT` still configure
the default runtime. The byte limit bounds tracked Metal reservations during
a collect, including automatically placed regions. An explicit
`MetalRuntime(memory_limit_bytes=n)` supplies the limit for that execution.
The default is unlimited. The limit counts tracked device buffers, including
reduction partials and their device metadata. Host readback buffers are
outside the device limit. Other allocation paths may have incomplete
reservation accounting.

## Design

On Apple silicon the CPU and the GPU share memory, so Metal is treated as
part of the Apple CPU engine rather than as a separate engine. The CPU
executor runs every query and hands individual operators to Metal when two
things hold: Metal supports the operator on the column types natively, and
measured costs on the device say it will be faster. Everything else stays on
the CPU, in the same query.

- **Arithmetic.** Apple GPU kernels use native integer and Float32 operations.
  Direct grouped means can read Float64 bit patterns and use integer operations
  for each correctly rounded addition in input order. A single Float64
  projection can combine addition, subtraction, multiplication, division
  and selected unary operations. It uses up to two native inputs, 31
  expression nodes and eight live values. A Float64 logarithm can include negation
  and absolute value before or after it. Arithmetic on logarithms and
  order-sensitive totals can still use the CPU.
- **Kernels.** The backend uses typed column buffers, fused kernels and
  parallel reductions. Each operator first checks MAX's GPU kernel libraries (warp and block
  reductions, 32-bit atomics and `elementwise` run on Apple GPUs) before
  writing its own.
- **Visibility.** `explain(engine="auto")` shows pipeline placement; the
  opt-in JSONL trace records automatic GPU completion. Profiles with an
  explicit `MetalRuntime` show forced handoffs.

The provider contract stays vendor-neutral: its ordinary ports take columns
in and out, and the core never imports a backend. A runtime can also install
optional query ports that accept owned source columns and row mappings from
the CPU schedule; a runtime without these ports keeps the ordinary path. A discrete GPU (NVIDIA, AMD) is a separate provider
that keeps data on the device and runs whole queries or large regions. The
same cost-based placement decides both, with the cost of moving data
included.

Coverage, measured against the CPU with `bench_handoff` and `report-apple`, is listed at the top of this page as
each operator lands.

## Validation

Hosted macOS runners cannot run Metal (their virtual GPU gives Metal buffers
no GPU address), so Metal contracts run on a local Apple silicon Mac:

```sh
scripts/test_metal_local.sh
```

`pixi run -e oracle report-apple` times CPU against forced Metal on the
benchmark suites. Cases outside the accepted regions report `unsupported`.

`benchmarks/metal/bench_metal_selections.mojo` compares the same filtered join and
reductions on the CPU, through ordinary materialized handoff ports, and
through the runtime's retained-selection ports. Every result is checked
against an independent scalar answer, the execution report must show the
selection handoff, and timing order rotates across the three paths. Compile
with the Metal provider and `-O3`; its arguments are rows and repetitions.

### Property-matched placement costs

The fitter retains each operator/expression and physical layout's CPU and
Metal measurements as a matched pair. Layout keys distinguish bitmap
presence, chunk counts, approximate chunk proportions and whether adjacent
chunks share one native span. They contain no process-specific addresses.
Profiles apply only within their measured row range and matching build,
hardware and thread identities. Unknown inputs and unmeasured shapes stay
on CPU.

Automatic placement checks the CPU-optimized pipeline. If optimization adds
an intermediate that Metal cannot accept, that pipeline stays on CPU even
when the original expression can run as a forced Metal region. Forced GPU
execution and automatic placement are validated separately.

Each side uses an affine fit to per-scale sample medians. Negative-coefficient
boundary cases are refitted instead of clamping the intercept of an overly
steep line. The Metal decision estimate includes one switching margin: at
least 5%, increased by within-scale paired timing variation and by any
overstatement of GPU speedup at a measured scale. Typical Metal costs and the applied margin remain in the
profile for inspection. Thus small advantages prefer CPU, while one timing
outlier does not veto a clear repeated win.

The generic CPU pipeline model remains a fallback for other providers. Metal
supplies the validated CPU cost for the exact measured region through the
provider-neutral `pipeline_costs` hook, at both explain/planning and execution
time. CPU execution kernels and operators are unchanged. Legacy explicit
backends inherit their existing estimate and generic CPU costs.

### Mixed aggregate projections

MIN/MAX can share one scan with SUM, COUNT and MEAN, including supported
binary arithmetic expressions. Up to four distinct
aggregate values share the range predicate, input mappings and segment grids;
repeated outputs and aliases reuse their value's state. MIN/MAX accept native
Int32, Int64 and Float32 columns and one ADD, SUB or MUL with the same operand
and literal rules as arithmetic SUM. Extrema-only arithmetic also shares one
scan, without computing an unused sum. Checked integer intermediate overflow
and Float32 arithmetic requiring gradual underflow use CPU adjudication.

The mixed scan uses the existing typed integer accumulation and Float32
sum/mean policies. Extrema preserve raw Float32 bits, ignore NaNs when numeric
values exist, and adjudicate all-NaN or ambiguous signed-zero results on CPU.
COUNT includes non-null NaNs. Empty extrema/means remain typed nulls and SUM
retains its minimum-count and overflow behavior. Adjacent shared-owner chunks
batch into one launch; independent allocations retain their segment geometry.

When all outputs share one native Float32 value, a dedicated mixed kernel
reads that value directly, without binary-operand selection or integer
accumulator state. SUM/MEAN and extrema reuse its raw bits. It retains the
same predicate types, exact-bin retries, CPU-order proof and IEEE adjudication
as the general mixed scan, including copied and chunked inputs.

Mixed programs use `mixed_reductions:v1:` calibration keys. Existing pure
aggregate paths retain their keys and entry signatures. A changed package
identity requires fresh calibration before automatic placement uses the mixed
program; unmeasured shapes stay on CPU.

### Numeric predicates

Aggregate projections can combine predicates with `&`, `|` and `~`:

- Column-to-literal ranges use `>`, `>=`, `<`, `<=`, `==` and `!=` with
  exactly representable literals.
- Column-to-column comparisons support those six operators when both inputs
  have the same native Int32, Int64 or Float32 dtype.
- `is_null()` and `is_not_null()` read native numeric validity bitmaps.

Up to eight distinct leaves and nine total value/predicate input columns
share the aggregate scan. Separate filter calls compose as AND. NOT preserves
SQL unknown values; it is not implemented by complementing a leaf's is-true
bit after a null comparison. Float32 comparisons follow the engine's total
order (NaN equals NaN and is above every number; signed zeros are equal) and
preserve infinities and subnormals through ordered raw-bit comparisons. A
range leaf with an infinite or NaN literal stays on the CPU, so +inf
inclusive always means "no upper bound", which keeps NaN.

Existing positive range programs retain `predicate_reductions:v1:` keys.
Null tests, negation, inequality and column comparisons use v2 keys describing
the complete predicate program. Existing single-range fast paths keep their
specialized kernels. No intermediate filtered table is materialized.

### Bounded arithmetic trees

SUM, COUNT, MEAN, MIN and MAX can reduce deeper same-dtype expressions, such
as `(col("price") * col("quantity") * (1 - col("discount"))).sum()`.
Programs contain at most 15 value nodes, with at most 8 stack entries,8 distinct
value inputs and 4 distinct aggregate values. Matching typed literals and
exactly representable untyped literals are accepted. Literal-only arithmetic
subtrees are declined when their intermediate binding could change dtype.

The GPU evaluates checked arithmetic and null validity at each node, then
reuses the root across requested aggregates. Valid integer intermediates
still report overflow when a later operand makes the root null. Filtered-out
rows skip value evaluation. Float32 arithmetic retains rounding at each node
and the existing gradual-underflow adjudication policy. Multi-stage row-local
shared definitions can be inlined when all definitions feed outputs and
filters precede them; grouping keys cannot be replaced by this transformation.
These programs use `expression_reductions:v1:` keys. Existing native and
one-binary kernels retain their specialized routes.

### Boolean and count reductions

Native Bool columns and supported numeric predicates can feed `any` and `all`.
Boolean values stay in the CPU column's packed bitmap; value-bit and validity-bit
offsets are independent. Shared slices map in place, and the explicit-copy path
concatenates packed bitmaps without expanding values to bytes.
Both the default ignore-null behavior and `ignore_nulls=False` Kleene behavior
use shared true-count, valid-count and row-count state in the GPU scan. Empty
ANY is false and empty ALL is true. With Kleene semantics, an unknown remains
null unless a true ANY or false ALL decides the result.

Unfiltered global projections of plain-column logical reductions use packed-word
counts. The GPU counts 32 value/validity bits at a time, shares true/valid counts
across repeated outputs and Boolean negations, and reads no payload for numeric
counts. All-valid counts use the known row count without scanning the input.
Filtered and derived global Boolean reductions use selection, true and false
ballots followed by population counts. Repeated aggregates over the same value
share one state, including Kleene null behavior. Predicate input roles distinguish
validity-only counts from payload-dependent NaN and Boolean tests. Up to eight
distinct logical states and nine native input bindings use this path. Supported
numeric residual aggregates execute separately on Metal and merge at result size
in the original projection order; checked expressions retain their checked route.
Grouped and unsupported predicate shapes retain the general fused scan.

Global `len`, `null_count` on native values, and Bool `count` use the same
state. They can share a projection with supported numeric aggregates and
bounded native tuple grouping. Existing grouped LEN retains its original route.
The existing limits of four distinct aggregate values and nine native input
bindings apply after lowering; shared Boolean state consumes one value and
row counts consume one more. The host only finishes result rows, with no input
payload conversion or Boolean mask materialization. New logical programs use
`logical_reductions:v2:ballot:` keys and require their own measured placement costs.

### Null-aware values and total comparisons

Simple native column unary operations and leaf-only `fill_null`/`fill_nan`
patterns use direct value slots rather than the general expression evaluator.
Related Float32 outputs over the same left column share its payload load and
validity test. Fill operands retain independent validity: a null left value can
be replaced by a valid right value, while `fill_nan` preserves input nulls and
still reads the payload when only a count is requested. Checked replacement
expressions and operands requiring casts retain the general checked evaluator.
These shapes use `native_value_reductions:v1:shared_loads:` calibration keys.

Native Int32, Int64 and Float32 aggregate expressions support `fill_null`.
Float32 expressions also support `fill_nan`, including a null replacement.
The replacement retains normal binding rules. `fill_nan` leaves input nulls
unchanged; a valid NaN becomes the replacement, whose validity determines the
result. COUNT-only projections still inspect NaN payloads when this can change
validity. Both operands evaluate eagerly, including checked integer arithmetic;
CASE continues to evaluate only its selected branch.

`eq_missing` and `ne_missing` support same-dtype native columns and exactly
representable literals, including typed nulls and Float32 NaNs. These predicates
always produce a valid Boolean: two nulls compare equal, one null compares
unequal, all NaN payloads compare equal, and signed zeros compare equal.
Their complements therefore include null rows when appropriate. They compose
with existing filter Boolean programs and CASE conditions.

### Conditional aggregate values

SUM, COUNT, MEAN, MIN and MAX can share a conditional value, for example
`when(col("quantity") > 0).then(col("price") * 2).otherwise(0)`.
Conditions use the same native numeric comparison, null-test and AND/OR/NOT
rules as filters; predicate and value columns may have different native dtypes.
All branches of one value retain the same Int32, Int64 or Float32 dtype.
Exactly representable literals, nested/chained CASE, constant Boolean
conditions and omitted ELSE (null) are supported. Supported arithmetic can
appear inside a branch or around a conditional value. Global filters run first.

Only the selected branch evaluates arithmetic. A null condition takes ELSE,
and overflow in an untaken branch does not fault. A selected checked fault
uses the existing CPU adjudication policy, including integer intermediates
in COUNT-only projections. Float32 reductions retain their existing exact-mean,
rounding, extrema and IEEE policies. Identical conditional values share their
computed value and reduction state across aliases and aggregate outputs.

Programs have at most 64 instructions, 8 conditions and 8 value-stack entries.
Up to 4 distinct values share 8 value inputs plus a ninth predicate binding.
The same values can feed bounded grouped aggregation. No conditional result
column is materialized. Shared row definitions are inlined only when doing so
preserves eager checked work: an earlier WITH_COLUMNS arithmetic expression
cannot be moved into a CASE branch that would suppress its errors.
Conditional programs use `conditional_reductions:v1:` calibration keys;
unmeasured shapes retain CPU placement.

### Numeric membership predicates

Numeric `is_in` and its negation can filter existing global/grouped reductions
and provide CASE conditions. The input is a native Int32, Int64 or Float32
column; candidates must bind to that dtype without losing precision. Up to
4,096 distinct candidate keys are supported. Duplicate candidates share one
key. Small sets use a linear lookup; larger sets use binary search over
sorted keys, without expanding the GPU predicate into one comparison per key.

Membership follows the engine's public API: null inputs remain null under
both membership and negation, so neither selects a null row in a filter.
Null candidates are ignored. Float32 signed zeros compare equal. A NaN
candidate (which matches NaN inputs) leaves the membership on the CPU; without
one, NaN inputs never match and pass negated membership when non-null. Infinities and subnormals retain their native comparison
semantics through ordered integer keys. An empty set matches no non-null
value; its negation selects every non-null value.

Canonical candidate contents are included in predicate and conditional-value
identities. Membership uses `predicate_reductions:v3:` predicate keys and the
existing build-matched placement policy; new shapes require measurements
before automatic execution selects Metal.

### Bounded grouped reductions

Up to four Bool, Int8/16/32/64, UInt8/16/32/64 or Float16/32/64 keys can group numeric aggregate
values, including CASE, membership conditions and bounded arithmetic trees.
Each key has independent validity. Nulls compare equal in the same tuple position.
Floating keys group all NaN encodings together and treat both signs of zero as equal.
The result preserves the sign of the first qualifying zero. A NaN key is emitted as a positive quiet NaN with zero payload in the original floating-point width.
The limit is 65,536 actual groups. Group existence and row counts include
rows whose aggregate values are null. LEN outputs use the existing row
counter, without consuming an aggregate value or an input binding. Four
values/eight value inputs and a ninth independent predicate can therefore
share a scan with four keys and row-count aliases. Empty inputs produce typed
empty columns; all-null groups preserve reduction and minimum-count rules.

With one or two dictionary-backed string keys, minima and maxima on a direct
Float32 column return Float32. They compare IEEE bit patterns, preserving
subnormal and infinite values, and skip nulls. Numeric values take precedence
over NaNs. An all-null group returns null; if every non-null value is NaN,
the result is NaN. When zero wins, its sign comes from the earliest valid zero
in input order across chunks.

For one or two dictionary-backed string keys, signed Int64 minima and maxima
can share a projection with counts, integer sums and means, and Int32 extrema.
The first pass reduces the signed high word across
all spans. A second pass reduces the unsigned low word among rows with that
winning high word. This reconstructs a value present in the group even when
the maximum high and low words occur in different rows. Counts, sums and
Int32 extrema in the same projection finish in the first pass.

For ordered and distinct reductions, independently allocated dictionary keys
and native values keep their own code, value and validity buffers. A GPU pass
assigns each row a predicate-qualified group slot in four bytes of device
scratch. Each local code table is packed once for that pass. Sliced windows
refer to it with their own validity offsets, and duplicate labels in fixed
dictionaries share a group. Finishing gathers the original string labels at
the winning groups’ first rows.

Metal can also group numeric sums and counts by one or two Parquet string
columns that retain direct codes into a fixed dictionary with unique labels. When independent
Parquet files assign different codes to the same label, Metal groups their
chunks in a common domain of fewer than 65,536 labels per key. The scan
reads the original code and validity buffers and translates valid codes
with a per-dictionary lookup. Chunks with a shared dictionary retain
the existing direct path. The two keys can have different dictionaries
and chunk boundaries. When the product of the two dictionary sizes, including
a null slot for each key, is at most 65,536, Metal indexes the aggregate
state by key pair.
It reads the original numeric buffers across independent chunk boundaries
and keeps first-row order and an exact wide sum. Larger pair domains use
tuple hashing with the usual limit on actual groups. The grouped scan
reads the UInt32 codes as Int32 keys
and compares tuples, including the validity bit for each key. The host
decodes each output key with its own dictionary. The usual 65,536-group
limit, `min_count`, and first-occurrence order with `maintain_order=True`
apply. Plain strings, gathered codes, and dictionaries with duplicate
labels use the CPU path.

Automatic placement for packed dictionary aggregates distinguishes local key
repetition from the overall group histogram. It samples up to 64 pairs at
each of two distances, one row and 32 rows, and matches calibration for
similar repetition at both distances. The full logical tuple includes nulls
and each chunk's dictionary translation. Grouping and its results use every
input row.

Dictionary groups with Float32 sums or means, or with numeric value expressions,
use the integer-key grouped scan on views of dictionary codes. Local codes are
compared by canonical label ID in the GPU hash table. Different page
dictionaries upload their span boundaries and local-to-common code lookups.
Across both keys, the source code-map arrays have a 32 MiB limit, and the
packed host and device metadata together have a further 32 MiB limit. These
limits cover code translation. The general numeric scan can still coalesce
independent input buffers for random row access. The host re-encodes only emitted groups, at most 65,536 per key.
The result preserves string labels, validity and first-occurrence order.
The numeric scan proves when its Float32 sums are independent of binary64
accumulation order. An unproven sum or a checked expression fault replays the
original string-key query on the CPU.

For dictionary grouping, integer means share the exact sum and non-null count
with other reductions on the same input. They return Float64 and are null for
all-null groups. The mean remains defined when the total exceeds the input
integer width. A sum in the same projection still checks its range when it
meets its minimum count.

GPU hashing uses immutable source-row tickets and 32-bit atomics. Ordinary
single-key, low-cardinality workloads retain per-workgroup partial states.
A bounded key sample chooses workgroup or global state for the general tuple
scan; higher cardinalities share one state per group rather than multiplying
scratch by the workgroup count. A sample cannot prove the cardinality limit:
if an initial table fills, the query retries on GPU with the full supported
table. Capacity and checked numeric faults have separate flags, so a retry
cannot hide an arithmetic error. Excessive cardinality beyond the supported
limit and checked data faults retain CPU adjudication.

Exact wide integer sums, Float32 exponent bins and winning row tickets for
Int64 extrema retain the existing numeric policies without 64-bit atomics.
Float32 exponent bins require a proof that the total agrees with input-order
addition. Direct grouped means can replay an inconclusive bin result in input
order on Metal. Other grouped non-finite sums and ambiguous extrema use CPU
adjudication. Device measurements reject adjudication as a
Metal timing. Scratch buffers share one bounded allocation; native key,
value and bitmap buffers remain separate mapped views. Independent chunk
allocations use an explicit upload when random ticket lookup requires one
logical span. Shared key/value/predicate mappings reuse their reservation.

The host merges GPU-discovered partials and orders groups by their first
qualifying row. Large results use radix ordering and one flat native column
per output, without per-group column allocations or retained input key
buffers. Grouped costs use `grouped_reductions:v3:local_updates:` identities, including
key types/layouts, programs, output work and bounded cardinality/skew/null
samples. Sampling describes cost only; GPU hashing computes every group.
Unmeasured shapes retain CPU placement.


Repeated-key grouped scans can batch row-count/first-occurrence updates and
reuse hash slots after comparing each actual key tuple. Int64 extrema cache
the evaluated value of an immutable winning-row ticket separately for every
field and extremum, avoiding repeated evaluation while that ticket remains
current. Numeric sums and value counts retain the existing exact GPU state.
Changing keys flushes row counts; changed tickets refresh their value cache.
Checked expressions still evaluate every selected row. Moment reductions retain
their existing scan. A bounded stride-reuse sample chooses this path; sampling
describes cost only and never discovers the complete groups.

An unfiltered group-by with one Int32 or Int64 key can compute direct means
on Metal over up to four distinct Int32, Int64, Float32 or Float64 columns in one aggregation containing
at least one floating input. An ordered GPU scan reads the native value and
validity windows. It assigns each key to one hash bucket and visits that
bucket’s rows in their original order across chunk boundaries. Integer fields
retain a signed 96-bit total. Floating fields widen Float32 exactly and round
each binary64 addition to nearest, ties to even, using integer operations.
The host divides each group total by its own non-null count in Float64. A field
with no valid values in a group produces a null mean. NaNs and infinities participate in floating addition.

The floating addition order matches a single-worker CPU group sum. Parallel
CPU hash aggregation can combine worker partials in a different order and give
different low bits. [Floating-point reductions](expressions.md)

When all floating inputs are Float32, the existing exponent-bin scan can finish directly
where it proves equivalence. The ordered scan has a separate calibration
identity for Float64 inputs and requires measured costs for automatic placement.

### Native casts inside aggregate values

Explicit casts between Int32, Int64 and Float32 can share the existing
aggregate scan, including bounded arithmetic trees and native tuple grouping.
For example, `(col("quantity").cast(DataType.FLOAT32) * col("price")).sum()`
reads the original integer and Float32 buffers without a cast result column.
Arithmetic operands must have matching types after casting, as the CPU API
requires. Expressions that cast from or to Float64 run on the CPU.

Integer-to-Float32 conversion rounds to nearest, ties to even using integer
bit operations. Float32-to-integer conversion truncates toward zero and
checks the target range, infinities and NaNs. Strict invalid conversions use
CPU adjudication to preserve its error; non-strict conversions produce null.
Input nulls remain null. Checked integer operations retain their own native
width before a later widening cast, including overflow before a later null.

Count-only values omit Float32 loads and arithmetic when no Float32-to-integer
cast needs those values for validity or checked errors. Integer arithmetic and
range checks still execute. Required Float32 arithmetic retains intermediate
rounding and gradual-underflow adjudication. Row-local cast definitions can
be inlined under the existing definition-order and checked-work rules.

Typed programs have separate `typed_reductions:v3:scalar_registers:` identities.
Existing homogeneous arithmetic and proven simple CASE kernels keep their
specialized routes. Nested typed trees use fixed scalar-register schedules;
lazy CASE retains the general evaluator. Automatic placement requires matching
measurements for the current build, types and physical layout.

### Native numeric value programs

Fused aggregate values can use unary negation, absolute value, sign, floor,
ceiling, truncation and zero-decimal half-away rounding, plus lower/upper
clipping. These compose with the existing native casts, arithmetic and CASE
branches, and retain the same global/grouped reduction and predicate support.
Float32 rounding with a nonzero decimal count remains on CPU because its
decimal scaling uses Float64 arithmetic. Integer rounding retains the CPU's
identity behavior.

Int32 and Int64 floor division and remainder preserve the divisor's sign in
the remainder. A zero divisor makes that row null. The minimum signed value
divided by -1 retains the CPU's overflow outcome; modulo -1 is zero. Unary
negation and absolute value also preserve minimum-integer overflow checks,
including inside COUNT-only values. Untaken CASE branches remain lazy.

Float32 true/floor division uses integer significands and round-to-nearest-even
to reproduce native Float32 division, including subnormal operands/results,
without device Float64. Float32 remainder follows the CPU's rounded quotient,
fused recomposition and sign adjustment, rather than substituting a different
mathematical remainder. Non-finite operands, zero Float32 divisors and
underflow-sensitive remainder windows use explicit CPU adjudication. Bit-based
unary and clipping operations retain signed zeros, subnormals and NaN rules.

Programs retain the existing bounded typed-value format. Operation tags,
parameters and native per-node types distinguish calibration keys; unmeasured
shapes stay on CPU, and adjudicated executions cannot train GPU timings.
Grouped physical keys also distinguish the requested `maintain_order` policy:
CPU grouping may reorder its output when first-occurrence order is not
requested, and its cost must not be reused for an ordered workload.

### Variance and standard deviation

`var(ddof)` and `std(ddof)` can share native, expression, predicate and grouped
scans with the existing aggregates. Outputs are Float64; inputs remain native
Int32, Int64 or Float32. The GPU accumulates exact first and second moments,
and the host subtracts them exactly before Float64 finishing. Ordinary values
use narrow bins, with wider retries for extreme Float32 inputs.

Public results preserve CPU statistical behavior within the floating-point
tolerance `abs(metal-cpu) <= 1e-10*(1+abs(cpu))`. Int64 values first round to
Float64; Int32 and Float32 values convert exactly. Sensitive centering at
large offsets uses explicit CPU adjudication. This keeps the same query's
statistical result within the shared tolerance when switching between CPU
and Metal, even when finite-precision accumulation differs from exact arithmetic. The internal mathematical finisher remains independently tested.
Large populations whose square sums exceed the Float64 exact-accumulation
span also use CPU adjudication, including some full-precision Float32 data
with zero mean. Quantized values can retain direct GPU completion.
Empty inputs and insufficient counts return typed nulls. Negative
`ddof` stays on CPU; non-finite values and checked expression faults retain
CPU adjudication. Float64 input columns remain on CPU.

The [numerical contract and error-bound derivation](design/metal-moments.md)
separate direct GPU accuracy from CPU adjudication. Moment queries use their
own build- and layout-matched calibration keys; unmeasured shapes remain on CPU.

### Native ordered reductions

`first`, `last`, `arg_min` and `arg_max` accept native Int32, Int64,
Float32, Float64 and Bool columns, globally or within groups, with fused
filters. A projection with a Float64 ordered input can also select MIN and
MAX values. FIRST/LAST preserve the source dtype and payload.
`ignore_nulls=True` skips null values. ARG_MIN/MAX ignore null values,
return nullable UInt32 positions and select the first tie. Numbers precede
NaNs for extrema. On all-NaN input, ARG_MIN/MAX select the first NaN.
Signed zeros tie.

Positions refer to the selected rows within each group, after filtering.
An explicit `drop_nulls().arg_min()` or `drop_nulls().arg_max()` also removes
null positions. Empty global FIRST/LAST and ARG_MIN/MAX results are null.
FIRST/LAST return the chosen value without numeric conversion, preserving
Float32 and Float64 NaN payloads, signed zeros and subnormals, and full-width
Int64 values.

One scan shares up to four distinct `(column, drop_nulls)` states across the
ordered outputs. Inputs can have nullable, sliced or chunked native storage.
Bool values remain bit-packed. Grouping accepts up to four Bool, Int8/16/32/64,
UInt8/16/32/64 or Float16/32/64 keys, or one or two dictionary-backed
string keys, with at most 65,536 groups.

FIRST/LAST and ARG_MIN/MAX on native columns with optional DROP_NULLS can
share a filtered scan with SUM, COUNT and MEAN on up to four direct Int32,
Int64 or Float32 columns. COUNT also accepts Bool within that four-column
limit. The mixed scan binds at most nine distinct input columns across the
ordered values, numeric values and predicates. Automatic placement requires
matching measurements for the projection's `ordered_reductions:v1:` or
`mixed_ordered_numeric:v1:` key.

### Exact distinct counts

`n_unique()` accepts native Int32, Int64, Float32, Float64 and Bool columns,
globally or with the same native tuple or dictionary-backed string keys as
ordered reductions. It supports fused filters. Results are
non-null Int64 counts. The default counts null as one distinct value.
`ignore_nulls=True` and `drop_nulls().n_unique()` exclude it. Float32 and
Float64 each count all NaNs as one class and both signed zeros as one class.
Int64 keys retain all their bits. An empty global input returns zero.

Up to four distinct-count input columns share one scan. Different null modes on the same
column share the exact hash state. The GPU stores original-row tickets and
compares native values on collisions. Segmented scans can use per-row group
labels to combine distinct values across chunk boundaries.
The host finishes only result rows.

GPU resources are bounded to 65,536 groups and 1,048,576 distinct
`(group, value)` pairs per source column. Segmented scans size the initial
group table from sampled key frequencies. If a table fills, they try an
intermediate allocation before using the maximum supported capacity.
Other exact distinct scans can grow once. Excess cardinality or the bounded
probe limit at the final capacity triggers the existing checked CPU fallback. For distinct counts alone, four maximum-capacity states use
less than 40 MB of scratch.

A grouped projection can combine exact distinct counts with row `len()`
and Int32 or Int64 `sum(min_count=…)`. The sums and row count include every
qualifying row, including repeats. Different minimum counts on the same input
share one signed 96-bit sum and valid count. The mixed projection reserves
one additional UInt32 per group for a requested row count and four per
distinct SUM input. Unsupported types, derived values and other mixed
aggregate families use CPU execution.

Placement keys include the null modes and sampled cardinality. A mostly
unique sample cannot establish that the bounded table will fit, so automatic
placement retains CPU for `distinct_cardinality=uncertain` shapes. Other
shapes require matching measured costs for `distinct_reductions:v1:` keys.

Native signed integer division/modulo uses shifts and masks for power-of-two
magnitudes, UInt32 division for Int32 inputs, and one quotient with an exact
remainder for general Int64 inputs. Float32 division estimates its normalized
significand quotient using normal-range device arithmetic, then corrects it
with exact integer products/remainders before ties-to-even rounding. Subnormal
operands/results, signed zero and CPU adjudication of non-finite/zero-divisor
cases retain their existing behavior. Changed arithmetic calibration identities
include `:native_divmod_v2`.
