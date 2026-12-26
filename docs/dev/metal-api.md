# CPU API and Metal execution audit

Start with the [inventory of public names](metal-api-inventory.md) to locate
a call, then check the whole query against the table below. For example,
`Series.sum()` is eager, `col("price").sum()` builds an expression, and
`frame.lazy().select(col("price").sum()).profile(accelerator=MetalRuntime())`
can show whether a particular sum actually used the GPU. A supported sum
does not imply a supported projection, dtype, grouping key or input layout.

## How the inventory was built

The baseline is `c4a16fc`, using Mojo 1.3.0 on Apple M1. The generator uses
the [API reference](../../scripts/api_docs.py) export rules, including
operators, constructors, overloads, selectors and dtype aliases. It joins
the names to an explicit list of provider routes. Each overload inherits
its name's route. Use the CSV to investigate a specific signature.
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
| Row filtering | Native Int32, Int64, Float32 and supported Boolean predicates. Null-aware comparisons, numeric membership in eligible reductions and bounded compound predicates | String functions, arbitrary Python-style callbacks, unrepresentable literals, unsupported layouts | [Filter](../../dataframe_metal/row_filter_plan.mojo) · [tests](../../tests/execution_modes/test_metal_row_filter.mojo) |
| Derived features | Bounded arithmetic, casts, fills, clipping and conditional expressions feeding compatible reductions | General materialized value projections, arbitrary math functions, host-defined functions | [Typed expressions](../../dataframe_metal/typed_expression_plan.mojo) · [tests](../../tests/execution_modes/test_metal_expression_trees.mojo) |
| Grouping and aggregation | Compatible numeric bundles, up to four native keys or one or two dictionary-backed string keys, at most 65,536 groups | Raw text keys, grouping sets, excessive group counts, unsupported output mixtures | [Grouping](../../dataframe_metal/group_plan.mojo) · [tests](../../tests/execution_modes/test_metal_grouped_reductions.mojo) |
| Float64 and ordering | Direct binary64 comparisons, ordered positions, exact distinct and supported grouped means | General Float64 arithmetic and casts. Never use an implicit Float32 conversion | [Ordered](../../dataframe_metal/ordered_plan.mojo) · [tests](../../tests/execution_modes/test_metal_float64_selection.mojo) |
| Statistics | Native variance and standard deviation with checked CPU finishing where needed | Median, quantiles, general covariance and correlation expressions, nonfinite or unstable inputs | [Moments](../../dataframe_metal/moment_plan.mojo) · [tests](../../tests/execution_modes/test_metal_moments.mojo) |
| Cardinality | Exact distinct counts with bounded group/value tables and explicit null policy | General duplicate elimination, approximate sketches and excess capacity | [Distinct](../../dataframe_metal/distinct_plan.mojo) · [tests](../../tests/execution_modes/test_metal_distinct.mojo) |
| Ordering | Native integer, floating and Boolean sort keys. Filtered Top-K has narrower limits than general sorting | Raw text and logical temporal keys, unsupported comparators or ticket limits | [Sort](../../dataframe_metal/general_sort_plan.mojo) · [tests](../../tests/execution_modes/test_metal_general_sort.mojo) |
| Joins | Matching supported equality keys on two frame scans for inner, left and right joins. Semi/anti joins have separate single-key restrictions | Full outer, as-of, cross, inequality and expression keys. Output size can dominate memory | [Equijoin](../../dataframe_metal/equijoin_plan.mojo) · [tests](../../tests/execution_modes/test_metal_equijoin.mojo) |
| Sequential features | Unweighted fixed-row sums and means over native integer columns | Cumulative expressions, ranks, time-based or partitioned windows, weighting and interpolation | [Rolling](../../dataframe_metal/row_rolling_plan.mojo) · [tests](../../tests/execution_modes/test_metal_row_rolling.mojo) |
| Reusing data | Compatible filters and projections can feed retained reductions. Explicit snapshots also support repeated queries | Arbitrary chains, incompatible layouts and general reuse across separate collections | [Retention](../../dataframe_metal/retained_placement.mojo) · [tests](../../tests/execution_modes/test_metal_retained_groups.mojo) |
| Text, temporal and nested data | Dictionary-backed grouping and key paths, gathering eligible payloads, separate fixed-width embedding search | General string transforms, datetime extraction, lists, structs, binary and geospatial expressions | [Dictionary](../../dataframe_metal/dictionary_group.mojo) · [embedding tests](../../tests/execution_modes/test_metal_embeddings.mojo) |
| Exchange and large inputs | Host Arrow interchange, CPU file scans, mapped native buffers and bounded device allocations | General tensor exchange, spilling sort or join state and arbitrary out-of-core GPU plans | [Arrow](arrow.md) · [memory scopes](metal-memory.md) |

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
