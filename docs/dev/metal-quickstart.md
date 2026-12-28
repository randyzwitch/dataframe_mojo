# Running a query on Apple silicon

Use the same lazy query for CPU, automatic and forced execution. On a Mac
with an accessible Metal device, run the [example](../../examples/apple_metal.mojo)
from this checkout with Pixi 0.84.2 and the locked Mojo 1.3.0 environment.

```sh
mkdir -p build
pixi run --locked mojo build -j 1 -O3 --target-accelerator=metal:1 -I . examples/apple_metal.mojo -o build/apple_metal
DATAFRAME_HANDOFF_CALIBRATION="" build/apple_metal 196613
```

The example checks a filtered sum, a median and nullable Float64 totals.
It checks the base-10 logarithms of four powers of ten on Metal,
including absolute value and negation in the same expression.
Taking the floor of a logarithm demonstrates CPU fallback. The final query requests
counts, means and extrema for three columns in one lazy projection.
It derives missing counts from the input height and valid counts.
To profile your own numeric fields, give the file type, path and column names.
The file is loaded into memory first. The summary runs with automatic placement
and prints the observed device, launch count and reason for each step.

```sh
build/apple_metal --csv examples/sales.csv amount
# For Parquet, follow the linked setup instructions first.
build/apple_metal --parquet tests/fixtures/parquet/plain.parquet x score
```

See [Parquet setup](parquet.md) for the native library.
A valid NaN counts as present. For percentiles and more types use
`frame.describe()`.

## What ran

* `plan.explain(accelerator=MetalRuntime())` describes candidate work.
* `plan.explain(engine="auto")` shows the planner's choice on the
  `PIPELINE` lines. Automatic execution can favor either CPU executor.
* `plan.profile(engine="auto")` executes the query. Look for
  `result_used=True`, `result_device="metal"`, `device_status="completed"`
  and positive `gpu_completed_launches` together. A discarded attempt
  or a CPU replay can have completed launches too. Check each pipeline's
  `fallback_reason`, `device_waits`, `upload_bytes` and `download_bytes`.
  Check `peak_reserved_bytes` for the largest scope capacity.
* When `phase_timing_kind` is `host_wall`, the example also shows host
  setup, input preparation, device work and host finishing. The device
  interval includes submission, transfers and synchronization. Adding a
  separate wait duration would double count part of it. The wall time
  around each profile includes planning and report creation too.

With an empty calibration override, auto stays on CPU. To measure local
costs and run the example against exactly those packages, choose a fresh
output directory and use the same worker count in both commands.

```sh
export DATAFRAME_THREADS=4
run="$PWD/build/mac-profile"
pixi run --locked metal-calibrate --output "$run"
pixi run --locked mojo build -j 1 -O3 --target-accelerator=metal:1 -I "$run/packages" examples/apple_metal.mojo -o "$run/example"
export DATAFRAME_HANDOFF_CALIBRATION="$(find "$run/profiles" -name 'metal-calibration-*.json' -print)"
DATAFRAME_HANDOFF_CALIBRATION="" "$run/example" 196613
"$run/example" --require-calibration 196613
```

The first run suppresses calibration for that process. The second checks
the build, device and worker identity and fails if the profile is absent
or stale. Compare the auto result and fallback reason in both runs.
A matching profile is necessary but the model also checks layout, row range,
and CPU costs including the cost of starting the GPU.
The example checks Metal results for the requested Int32 median and
Float64 logarithms with optional sign changes. The logarithm followed by floor runs
on CPU with zero launches.
The calibration audit in `audit.json` checks held-out
queries. The [full guide](apple-metal.md)
explains calibration identity, numerical replay and device limits.

## Eligibility at a glance

The examples below describe regions over in-memory frames. A file scan can
remain on the CPU, and one supported operation does not guarantee that a
larger expression is supported. For repeated queries, the explicit
[snapshot APIs](metal-resident.md) keep inputs on the device across calls.
A resident page or Top-K result can include String and Binary labels,
temporal fields, dictionary codes and other supported payloads. Summary
and ranking keys still use Int32, Int64 or Float32. Embedding search uses
dense, non-null fixed-width Float32 arrays. Keep the original frame for
CPU replay because snapshots reject unsupported requests.

| Query or operation | Candidate for Metal | Common reason to stay on CPU |
|---|---|---|
| `filter(col("p") > 0).select(col("i").sum())` | Native Int32, Int64 and Float32 columns, including nullable and chunked inputs. Int32 and Int64 sums return Int64 | String predicates, unsupported casts or general Float64 arithmetic |
| [Missing values](metal-memory.md#counting-missing-values) | Count rows, valid values and nulls across mixed types. Combine direct null checks with AND, OR and NOT. | More than 16 bitmap inputs, arbitrary expressions or insufficient memory |
| Count, mean and extrema in one projection | Up to four compatible value fields, including arithmetic on supported native inputs | Extra fields, median or percentile expressions |
| Float64 projections | One expression over up to two columns and literals using addition, subtraction, multiplication, division, square root, negation, absolute value, sign, floor, ceiling, truncation or zero-place rounding. Device arithmetic uses UInt64 encodings. | Mixed dtypes, decimal places other than zero and general Float64 arithmetic |
| Float64 logarithms | `log()`, `log(base)`, `log10()` and `log1p()` on a native column, including negation and absolute value on either side. See [accuracy checks](metal-api.md#float64-projection-boundaries). | Logarithms inside predicates, arithmetic or reductions |
| Float64 comparisons | A computed expression can end in a comparison, `is_close` or a [NaN or infinity check](metal-api.md#classifying-float64-results). [Standalone filters](metal-api.md#float64-filters) use a Metal predicate and gather flat payloads on the CPU. | Mixed-precision operands and arbitrary Boolean combinations |
| Float64 selection | Min, max, first, last, arg-min, arg-max and exact distinct count preserve binary64 comparisons | Unsupported ordering keys or aggregate combinations |
| Float64 summaries | Combine sums, means, counts, extrema and their positions on up to four native Float64 fields. Filtered and computed summaries can use two Float64 inputs, as in `(col("price") * col("units")).sum()`. See the [order-independence check](metal-api.md#float64-sums-and-means). | Mixed input types and logarithms inside reductions. Non-finite values and many decimal fractions can require CPU replay. |
| Ordered grouped means | `frame.lazy().group_by("k").agg(col("d").mean())` with a single Int32 or Int64 key and up to four distinct direct Int32, Int64, Float32 or Float64 inputs, including at least one float. This path adds values in source order within each group | A Float64 mean over an expression, a filter in the same region or an additional group key |
| Grouped summaries | Up to four supported native keys, or one or two dictionary-backed string keys, with up to 65,536 groups | Raw string grouping, nested keys, unsupported aggregate combinations or excess groups |
| `n_unique()` | Up to four native inputs, bounded to 1,048,576 distinct group/value pairs per input | Excess capacity or probe limit |
| Ordering and Top-K | Native multi-key sorts can use [device-limited runs](metal-memory.md#device-limited-ordering) with a stable host merge. An eligible numeric filter can feed a single Int32 or Int64 sort key with a limit of 1–1,024, retaining the mask until ranking | Unsupported key type or shape. Other sorts can still use the general sort path |
| Equijoin | Supported resident inner, left, right and full equality joins on native or dictionary keys. Full join calibration requires at most 4,096 rows per side and up to four fixed-width keys. | Unsupported join conditions, geometry or fanout |
| Fixed windows | Integer sums, means and extrema. Int32 median, quantile and deterministic rank can use an index for wide windows. | Weights, unsupported layouts or too little scratch space |
| Time windows | Direct Int32 median, quantile and deterministic rank on sorted Date or naive Datetime. Wide spans and inputs above 65,536 rows use an index. Sum, mean and extrema have smaller limits. | Null or unsorted time keys, arbitrary calendar periods and random ranks |
| Time zones | Change or remove a Datetime zone while preserving the local time, including named zones with bounded transition tables. | Time-unit retagging, unsupported zone data or timestamps near Int64 limits |
| Strings | Byte or character lengths, literal search, selected case conversions and bounded regular expressions on native UTF-8. For example, `col("s").str().count_matches("[0-9]+")` counts runs of ASCII digits. An eligible text filter can feed [numeric summaries](metal-memory.md#text-filtered-summaries) without copying row positions back. | General regex, full Unicode normalization and unsupported views |
| Repeated pages | A numeric filter can keep positions on the device until the selected String and Binary bytes are gathered. | Text as a snapshot ranking key, or a packed field larger than 2,147,483,647 bytes |

For example, standardize a Float64 feature using training statistics
with `frame.lazy().select(((col("x") - 1.25) / 0.5).alias("z"))`.
To keep the original value and compute multiple outputs together, use
`frame.lazy().with_columns([(col("x") + col("y")).alias("x"), col("x").alias("original"), (col("x") * col("y")).alias("product")])`.
All expressions read the original columns, even when replacing a name.
Metal evaluates computed columns in separate launches.

The [Float64 reduction tests](../../tests/execution_modes/test_metal_double_reduce.mojo)
check chunk boundaries, minimum counts, empty inputs and CPU replay.
The [Float64 tests](../../tests/execution_modes/test_metal_double_projection.mojo)
check exact finite results, signed zeros, missing values and budget replay.
See the [time window](../../tests/execution_modes/test_metal_rolling_by.mojo),
[zone](../../tests/execution_modes/test_metal_date_parts.mojo) and
[snapshot](../../tests/execution_modes/test_metal_resident.mojo) contracts
for edge cases. The [API audit](metal-api.md) gives the detailed limits.

[Filter](../../tests/execution_modes/test_metal_row_filter.mojo),
[Top-K](../../tests/execution_modes/test_metal_topk.mojo),
[grouping](../../tests/execution_modes/test_metal_grouped_reductions.mojo)
and [window](../../tests/execution_modes/test_metal_row_rolling.mojo)
contracts cover planner decisions. The [grouped mean tests](../../tests/execution_modes/test_metal_fractional_means.mojo)
check the Float64 planner boundaries without needing a GPU and compare
rounding, nulls and input order on the device. The tests marked `requires: metal`,
including [Float64 selection](../../tests/execution_modes/test_metal_float64_selection.mojo),
require a real Apple GPU. Run `scripts/test_metal_local.sh` to exercise them.

See [memory observations](metal-memory.md) for the limits on unified memory.
