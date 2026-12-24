# CPU API and Metal execution audit

Start with the [inventory of public names](metal-api-inventory.md) to locate
a call, then check the whole query against the table below. For example,
`Series.sum()` is eager, `col("price").sum()` builds an expression, and
`frame.lazy().select(col("price").sum()).profile(accelerator=MetalRuntime())`
can show whether a particular sum actually used the GPU. A supported sum
does not imply a supported projection, dtype, grouping key or input layout.

## How the inventory was built

The original baseline was `c4a16fc` on Apple M1 with Mojo 1.3.0. This
revision includes candidate routes from the companion pull requests linked
below. Check their merge status before relying on them in an installed tag. The generator uses
the [API reference](../../scripts/api_docs.py) export rules, including
operators, constructors, overloads, selectors and dtype aliases. It joins
the names to an explicit list of provider routes. A route applies to a family of overloads with explicit exclusions, such
as the keyless cross join and shifts with fill values. Use the CSV to
investigate a specific signature.
A new operation on an existing lazy namespace starts as **Unmatched**
until its route is reviewed. An unknown owner or stale rule fails generation.
The inventory is a source audit. It cannot substitute for execution tests.

```sh
pixi run --locked docs-check
pixi run --locked python scripts/metal_api.py build/api.json --check --csv build/metal-api.csv
# After reviewing a change to the public API or provider, update the rules and regenerate.
pixi run --locked python scripts/metal_api.py build/api.json
```

## What can reach a kernel

The [public lazy entry points](../../dataframe/lazy_api.mojo) pass eligible
regions through the [provider](../../dataframe_metal/provider.mojo).
[Handoff](../../dataframe_metal/handoff.mojo) checks the shape of each
region. SQL, selectors and shorthand expressions can lower to these same
regions. No separate coverage is implied by an additional spelling.
The tests linked below are representative contracts for each family.

| Workload | Candidate shape | Common boundary | Planner and test |
|---|---|---|---|
| Row filtering | Native Int32, Int64, Float32 and supported Boolean predicates. Null-aware comparisons, numeric membership in eligible reductions and bounded compound predicates | General regex, arbitrary callbacks, unrepresentable literals, unsupported layouts | [Filter](../../dataframe_metal/row_filter_plan.mojo) · [tests](../../tests/execution_modes/test_metal_row_filter.mojo) |
| Derived features | Bounded arithmetic, casts, fills, clipping and conditional expressions feeding compatible reductions | General materialized value projections, arbitrary math functions, host-defined functions | [Typed expressions](../../dataframe_metal/typed_expression_plan.mojo) · [tests](../../tests/execution_modes/test_metal_expression_trees.mojo) |
| Grouping and aggregation | Compatible numeric bundles, up to four native keys or one or two dictionary-backed string keys, at most 65,536 groups | Raw text keys, grouping sets, excessive group counts, unsupported output mixtures | [Grouping](../../dataframe_metal/group_plan.mojo) · [tests](../../tests/execution_modes/test_metal_grouped_reductions.mojo) |
| Float64 and ordering | Direct binary64 comparisons, ordered positions, exact distinct and supported grouped means | General Float64 arithmetic and casts. Never use an implicit Float32 conversion | [Ordered](../../dataframe_metal/ordered_plan.mojo) · [tests](../../tests/execution_modes/test_metal_float64_selection.mojo) |
| Statistics | Native variance and standard deviation with checked CPU finishing where needed | Grouped quantiles, general covariance and correlation expressions, nonfinite or unstable inputs | [Moments](../../dataframe_metal/moment_plan.mojo) · [tests](../../tests/execution_modes/test_metal_moments.mojo) |
| Cardinality | Exact distinct counts with bounded group/value tables and explicit null policy | General duplicate elimination, approximate sketches and excess capacity | [Distinct](../../dataframe_metal/distinct_plan.mojo) · [tests](../../tests/execution_modes/test_metal_distinct.mojo) |
| Ordering | Native integer, floating and Boolean sort keys. Filtered Top-K has narrower limits than general sorting | Raw text keys, unsupported comparators or ticket limits | [Sort](../../dataframe_metal/general_sort_plan.mojo) · [tests](../../tests/execution_modes/test_metal_general_sort.mojo) |
| Joins | Matching supported equality keys on two frame scans for inner, left and right joins. Semi/anti joins have separate single-key restrictions | As-of, cross, inequality and expression keys. Output size can dominate memory | [Equijoin](../../dataframe_metal/equijoin_plan.mojo) · [tests](../../tests/execution_modes/test_metal_equijoin.mojo) |
| Sequential features | Unweighted fixed-row sums and means over native integer columns | General partitioning, time-based windows, weighting and interpolation | [Rolling](../../dataframe_metal/row_rolling_plan.mojo) · [tests](../../tests/execution_modes/test_metal_row_rolling.mojo) |
| Reusing data | Compatible filters and projections can feed retained reductions. Explicit snapshots also support repeated queries | Arbitrary chains, incompatible layouts and general reuse across separate collections | [Retention](../../dataframe_metal/retained_placement.mojo) · [tests](../../tests/execution_modes/test_metal_retained_groups.mojo) |
| Text, temporal and nested data | Dictionary-backed grouping and key paths, gathering eligible payloads, separate fixed-width embedding search | General string transforms, zoned datetime extraction, lists, structs, binary and geospatial expressions | [Dictionary](../../dataframe_metal/dictionary_group.mojo) · [embedding tests](../../tests/execution_modes/test_metal_embeddings.mojo) |
| Exchange and large inputs | Host Arrow interchange, CPU file scans, mapped native buffers and bounded device allocations | Device tensor exchange, spilling sort or join state and arbitrary out-of-core GPU plans | [Arrow](arrow.md) · [memory scopes](metal-memory.md) |

## Additional shapes under review

| Public operation | What runs where | Boundary |
|---|---|---|
| Numeric filters and projections | Float32 classification predicates [#1979](https://github.com/randyzwitch/dataframe_mojo/pull/1979) and a standalone single-source Float32 feature [#1984](https://github.com/randyzwitch/dataframe_mojo/pull/1984) execute on Metal | Fused operations have different acceptance rules. The classification measurements in [#1983](https://github.com/randyzwitch/dataframe_mojo/pull/1983) favor CPU at the measured size. |
| Dates and timestamps | Metal compares typed ticks [#1972](https://github.com/randyzwitch/dataframe_mojo/pull/1972), sorts temporal keys [#1981](https://github.com/randyzwitch/dataframe_mojo/pull/1981) and extracts one calendar or clock field [#1986](https://github.com/randyzwitch/dataframe_mojo/pull/1986) | Match units and zones for predicates. Extraction accepts one native span and excludes zoned timestamps. |
| Text filters | Raw UTF-8 literal prefix, suffix and containment use device byte comparisons [#1975](https://github.com/randyzwitch/dataframe_mojo/pull/1975). Dictionary predicates [#1976](https://github.com/randyzwitch/dataframe_mojo/pull/1976) evaluate labels on CPU and match codes on Metal. | Raw patterns have a 256-byte limit. The dictionary path caps labels at 4,096 and label bytes at 1 MiB. Categorical predicates only support prefix and suffix. |
| Global median and quantile | Metal identifies one or two positions and CPU interpolates [#1973](https://github.com/randyzwitch/dataframe_mojo/pull/1973) | One direct Int32, Int64, Float32 or Float64 column. A small readback still requires sort workspace. |
| Full join | The device produces left-outer matches. The host appends unused right rows and gathers payloads [#1980](https://github.com/randyzwitch/dataframe_mojo/pull/1980). | The default coalesced form [#1988](https://github.com/randyzwitch/dataframe_mojo/pull/1988) takes the unmatched suffix from the right key. Match fan-out and host tickets can dominate memory. |
| Sequence features | Integer cumulative count and sum [#1982](https://github.com/randyzwitch/dataframe_mojo/pull/1982), numeric lag and lead [#1985](https://github.com/randyzwitch/dataframe_mojo/pull/1985), and stable ticket sorting for ordinal ranks [#1987](https://github.com/randyzwitch/dataframe_mojo/pull/1987) | Direct shifts require Int32, Int64 or Float32 and no fill. Ordinal rank scatters on the host. Grouped windows remain separate. |
| Repeated queries | Explicit snapshots can retain mapped numeric owners [#1969](https://github.com/randyzwitch/dataframe_mojo/pull/1969) and evaluate repeated paired Int32 statistics [#1947](https://github.com/randyzwitch/dataframe_mojo/pull/1947) The lazy path [#1989](https://github.com/randyzwitch/dataframe_mojo/pull/1989) also accepts one common Int32 pair and optional compatible filters. | Snapshot operations have a restricted expression set and can raise on unsupported input. |
| Feature exchange | Dense Float32/64 matrices [#1967](https://github.com/randyzwitch/dataframe_mojo/pull/1967) and read-only CPU DLPack export [#1968](https://github.com/randyzwitch/dataframe_mojo/pull/1968) can share eligible host buffers. Embedding search accepts row-major Float32 matrices [#1970](https://github.com/randyzwitch/dataframe_mojo/pull/1970). | Nulls, layout and conversion policy determine materialization. DLPack describes CPU storage. |
| Limited memory | Eligible row filters [#1971](https://github.com/randyzwitch/dataframe_mojo/pull/1971) retry with smaller device windows and gather the original payload on the host. | An input-sized host ticket list can still be required. A device allocation limit does not bound process memory. |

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
