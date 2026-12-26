# Differential fuzzer

Checks the engine against Polars on random inputs and random operation
chains, outside the fixed benchmark queries and contract tests. CI runs 300
cases nightly with the date as the seed (`.github/workflows/fuzz.yml`), and the
same 200 on every pull request that changes the engine or the fuzzer. A run
with failures fails the job; the shrunk cases are uploaded as the
`fuzz-failures` artifact, and replay locally as described under Running. Run
it by hand with
`gh workflow run fuzz.yml -f seed=N -f cases=N`.

## How it works

- `fuzz.py` makes random cases: one to three tables, mostly small (0 to
  6,000 rows) and sometimes up to 240,000 rows so several threads and
  morsels run, with nulls, integers of
  every width, floats with NaN and infinities, strings with empty and
  non-ASCII values, booleans, dates, datetimes, decimals, categoricals,
  lists and structs. Each table is written as Parquet, Arrow IPC or CSV, so
  the file scans run too.
- A plan is a random chain of filter, select, with_columns (arithmetic,
  string, temporal, list and struct expressions, `when`, `over` windows),
  group_by + agg (reductions, and on ordered input a bare column or a
  window such as `cum_sum` or `shift`, which collect a list per group),
  joins (inner, left, right, full, semi, anti, cross; one to three keys,
  including string and categorical keys), sort, unique, head/tail/slice,
  explode, unnest, concat, merge_sorted, update, extend, hash_rows, corr,
  pivot and a few others.
- `fuzz_driver.mojo` is one Mojo program that reads a case and runs the
  plan four ways: `eager` (DataFrame calls), `lazy` (scans + collect),
  `lazy_noopt` (collect with optimize=False) and `lazy_mem` (read eagerly,
  then `.lazy()`). It runs under `DATAFRAME_THREADS=1` and `8`. One compile
  serves every case.
- Polars runs the same plan as the reference, collected with
  `engine="in-memory"`. Floats compare within
  rtol 1e-6 / atol 1e-8, and Float32 columns (Float32 anywhere in the
  dtype) within rtol 1e-5: Float32 holds 24 significant bits, and two
  correct answers that round their steps differently can be several ulps
  apart (a linear `rolling_quantile` of `[176.553818, -621.527832]` is
  -22.966552734375 in Polars and -22.966583251953125 here; exactly it is
  -22.9665947). Row order is compared only where the plan fixes it
  (a sort on every column, `maintain_order=True`, head after an ordered
  step); a sort with ties checks its key columns in order and the rest as a
  multiset. Columns that agree exactly are settled a whole column at a time
  in Polars; only the rest are walked cell by cell with the tolerances.
- A step is not taken when its result would have more than 600,000 rows or
  12 million cells (a crosstab of two near-unique keys has a cell for every
  pair of them).
- A failing case is shrunk (plan steps, list entries, sub-expressions,
  rows, columns and file formats are dropped while it still fails the same
  way) and saved to `build/fuzz/failures/seed<N>/` with the tables as
  Parquet, `case.json` and a readable `report.txt`. The case as found is
  saved beside it in `unshrunk/`.
- "Fails the same way" means the same set of failures: kind, mode and
  thread count, the first line of an error, and for a mismatch what
  differs (a row value, the height, a dtype, a sort key) and how the
  failing column is made (the top of its expression, or its aggregate's
  kind, with `ddof` for `std`/`var`). A smaller case that fails some other
  way, or in other modes or thread counts, is not taken.

The generator follows our typing rules, so an error from our side is a
finding. It mixes integer widths in arithmetic, comparisons and `when`
branches (including typed nulls of another width), which promote; UInt64
beside a signed type gives Int128 columns, which come back from the driver
as `decimal[38,0]` (Arrow has no 128-bit integer) and are compared as
Int128. Where we differ from Polars on purpose
the oracle is adjusted, or the error is allowed:

- `explode` gives one null row for an empty list; the oracle passes
  `empty_as_null=True`.
- `round` is half away from zero; the oracle asks Polars for that mode.
- A `pivot` cell no row has is null for every aggregate; Polars fills
  `len` and `sum` with 0, so the oracle nulls the cells a row count shows
  empty. Polars calls `count` `pl.element().count()`.
- Integer overflow raises here and wraps in Polars; such errors are allowed.
- A join's `validate` check always runs here; Polars' lazy engine skips it
  when an input turns out empty. A validation error is allowed when Polars
  returns no rows. Polars also checks after pushing filters into the join's
  inputs, as the optimized mode here does; the eager and unoptimized modes
  check the inputs as written, so their validation error is allowed when
  the optimized mode matches.
- Expressions on categoricals return String, and `len`/`n_unique` return
  Int64 where Polars returns UInt32: values are compared, and integer
  widths and categorical-versus-string are not. Integer promotion can also
  give a wider type here than in Polars (`Int8 + UInt8` is Int64 here,
  Int16 there); values are compared, not widths.
- String functions on a categorical read its labels; the oracle casts to
  String first.
- Float16 columns are generated (values rounded to Float16, with NaN,
  infinities and -0.0) and go through filters, sorts, group and join keys,
  min/max and the file formats, but the numeric generators do not compute
  with them, so they compare exactly. Computing with them needs a tolerance
  near Float16's precision (rtol about 1e-3, eleven significant bits)
  instead of the 1e-6 used here, and both engines round differently in
  places: Polars divides by a literal through its rounded reciprocal and
  rounds each step of an `ewm` to Float16, where we round each result once.
- Mean, std and var of Float32 are Float64 here (Float32 in Polars); the
  generator does not build them on Float32 columns, so later steps type
  alike. Median and quantile of Float32 are Float32, as in Polars.
- Polars' streaming engine gives a grouped `var`/`std` with `ddof=0` of an
  all-null group as 0.0 (its eager and in-memory engines and DuckDB give
  null, as we do), so the oracle runs on the in-memory engine.
- `arg_min`/`arg_max` return the first row holding the extreme; Polars may
  pick any tied row. The oracle asks for the first:
  `(c == c.min()).arg_true().first()`.
- A weighted `rolling_quantile`/`rolling_median` keeps equal values in row
  order. Polars sorts each window with an unstable sort, so when the
  cumulative weight crosses the quantile point inside a run of equal
  values, its answer depends on how the sort ordered their weights
  (`[-0.5, 0, 0]` with weights `[1, 0.5, 3]` gives 0.0, with `[1, 3, 0.5]`
  gives -0.25; #1540). The oracle computes these with Polars' formula in
  Python (`weighted_rolling_quantile`), ties in row order.
- Polars has no bit shift. `shift_right(n)` is checked against `x // 2**n`
  (an arithmetic shift is floor division), and `shift_left(n)` only on
  values masked to four bits (`(x & 15) << n`, n up to 3), against
  `x * 2**n`, so no bit leaves even an Int8.
- `bitwise_and`/`or`/`xor` of an all-null Bool group is the fold's identity
  in Polars (true for `and`) and null here, as for integers; the generator
  reduces only integer columns with them.
- `merge_sorted` keeps the left input's rows first among equal keys, and
  `update` keeps `other`'s order among one row's matches; the oracle passes
  Polars `maintain_order=True` and `maintain_order="left_right"`. The
  `update` step writes no list, array or struct column (#1780). `extend` is
  checked against a vertical concat.
- `hash_rows(seed)` must give as many distinct hashes as there are distinct
  rows. Polars counts the rows themselves, not their hashes; columns of every
  type take part except noisy floats. `corr` is
  checked against pandas, pair by pair over the rows where neither column is
  null; a NaN among them gives NaN here (pandas drops it), so the oracle
  gives NaN there too. Its output columns count as noisy floats.
- `rolling_corr` over a window where one input is constant is NaN here.
  Polars can give infinity, a rounding error over a zero deviation (#1792).
  A correlation lies between -1 and 1, so the oracle reads an infinite one
  as NaN.
- Hashes differ from Polars' by design, so `hash(seed)` is checked through
  `hash(seed).n_unique()`: equal values must hash equal and distinct ones
  apart.
- `approx_quantile(q)` is checked in each engine against that engine's
  exact quantiles at q -/+ 0.05 (`lower` and `higher`): the plan computes
  whether the sketch's answer lies between them, which must be true here
  and in Polars (whose sketch is a different one). The documented bound
  is pi * sqrt(q(1 - q)) / 100 of the count.
- `entropy` is checked normalized, on absolute values, against its
  definition written as Polars expressions (`-sum(p * log(p))` over the
  nonzero values) rather than Polars' `entropy()`: that gives NaN for
  `0 * log(0)` where a zero adds nothing here, and 0.0 for any one-row
  input (a lone NaN included). Polars' normalized entropy of all-negative
  values is also finite where a negative value gives NaN here, hence the
  absolute values.
- Seeded `shuffle` and `sample` draw from another generator than Polars',
  so the `runs` step checks properties: `shuffle(seed).sort()` against the
  column sorted, and a sample's row count. `search_sorted` runs on a column
  sorted in the plan (`sort().search_sorted(...)`), with an element column
  of the same type, as Polars requires.
- `list().sample` draws differ from Polars' for the same seed, so it is
  checked through what does not depend on the draw: a full sample
  (`fraction=1.0`, shuffled or not) sorted, and the lengths of a
  `fraction` sample. `list().item` is checked on each list's `head(1)`
  with `allow_empty=True`, since a longer list raises in both engines.
- `str().to_decimal` raises here for a number past 38 digits, where Polars
  gives null; the generator parses strings and integers cast to text,
  which stay far below that.
- A weighted `rolling_var`/`rolling_std` is exact here. Polars computes it
  in one pass as E[x²] − E[x]², which cancels when the values are large and
  close together (near 5e4 with a spread under 1 it is off in the 7th
  digit; #1591). The oracle uses Polars' definition (normalized weights, no
  `ddof`) computed in two passes (`weighted_rolling_var`).

- A `std`/`var` with `ddof=0` of a group with no non-null values is null
  here and in DuckDB (`stddev_pop` of only nulls is NULL). Polars'
  in-memory engine gives 0.0 for a group it stores as a one-row slice,
  without reading the row: a null alone in its group when the key column
  is flagged sorted (the keys of a collected aggregate are, so the same
  plan gives null in one lazy query and 0.0 after a `rolling` step) or when
  the values come from a `map_batches` call. It gives null otherwise, and
  for `ddof=1`. The oracle wraps every `std`/`var` with `ddof=0` in
  `when(x.count() > 0)`, which changes the expected value only for a group
  with no values (#1872).
- A rolling median or quantile between two equal values is that value here,
  as every other median is. Polars' rolling kernels interpolate, so a window
  of two equal infinities gives NaN (#1782); the oracle takes the value when
  the `lower` and `higher` quantiles are equal (`between_equals`).
- Polars types a `map_batches` result over zero rows as Null whatever its
  `return_dtype`; the declared type is kept here. An expected Null dtype is
  allowed when the result has no rows.
- Over zero rows, Polars' `rolling_rank` and `rolling_rank_by` return the
  values' type rather than the UInt32 (Float64 for `average`) its schema
  declares; with rows they follow the schema. For a result with no rows,
  a type matching Polars' declared schema (`collect_schema()`) is
  accepted (#1701).
- `hist(bin_count=...)` spans the finite values here and counts no others;
  Polars gives NaN or infinite edges when the column holds infinity or only
  NaN (#1791). The oracle gives Polars the finite values alone.
- Polars' `merge_sorted` mixes the two inputs' rows among null keys, even
  with `maintain_order=True`; here the left input's rows come first for
  every key. The expected rows are the stable sort of the two inputs.
- `rolling_map` is fuzzed with one function, the window's largest value,
  which both engines compute exactly.
- `ewm_var` and `ewm_std` are checked against Polars' definition with the
  squared differences computed exactly (`ewm_var`). Polars takes them from a
  rounded mean, which is off by up to 3% for large values close together
  (1e5 apart near 1.8e19; #1793).
- The steps after a `rolling` or `group_by_dynamic` run on its collected
  result (`settled`). Planned together, Polars' in-memory engine reads the
  time column as sorted over the whole result, where with group keys it is
  sorted only within each key, and gives wrong rows (#1796). The collected
  result of a `group_by_dynamic` with keys still flags its label column as
  sorted, so a later `group_by` on it splits a label found under two keys
  into two groups; `settled` rebuilds that column, which drops the flag
  (#1931).
- Float columns made by a reduction, window or interpolation (`sum`,
  `mean`, `median`, `std`, `var`, `quantile`, `cum_sum`, `rolling_*`,
  `ewm*`, `interpolate*`, list sums and the like; `noisy_floats`) are not
  used as group or partition keys. Their last bits depend on the order of
  operations, and an ulp or two between correct engines (a weighted
  rolling median of -152.00000000000003 against -152.0) splits a group.
  Float source columns and arithmetic on them are still used as keys. A
  plan that ends in a sort on such a column is compared as a multiset,
  since those bits can also reorder near-ties.

Known oracle noise (not engine bugs): a comparison of an aggregated float
with a literal can flip between thread counts when the value sits on the
literal.

Each driver run is capped at 8 GB (`FUZZ_MEMORY_MAX`, through
`systemd-run --user`), and the generator never builds a join step whose
result, counted from key frequencies, passes 600,000 rows.

## Running

Build the driver and its native file I/O wrapper, then run cases:

```bash
pixi run -e oracle fuzz-build
pixi run -e oracle fuzz --cases 500 --seed 1
```

Options: `--threads 1 8` (thread counts to run), `--seeds N ...` (rerun
case seeds from a log), `--jobs N` (cases at once; default 1), `--no-shrink`,
`--shrink-budget N`, `--max-per-bucket N` (how many failures of one kind to
shrink and save), `--out DIR` (default `build/fuzz`). A summary of failure
kinds goes to `build/fuzz/summary.json`.

Replay a saved case (after a fix, it should print PASS):

```bash
pixi run -e oracle python3 tests/fuzz/fuzz.py replay build/fuzz/failures/seed123
```

Set `FUZZ_DRIVER` to use a driver built elsewhere. Set `FUZZ_FOCUS` to a
comma-separated list of plan step kinds (for example
`interpolate,time_window`; `runs` for rle_id, peaks, repeat_by,
search_sorted, shuffle and sample) to make those steps 20 times as likely. The expression family
`bits` (integer bit operations and reductions) and `values` (`nan_max`,
`nan_min`, `entropy`, `hash`, `is_close`) and `struct` (struct columns and
the struct namespace) can be named the same way.
Join
options have their own focus names: `join_validate` (a `validate` check on
most inner and left joins) and `join_expr` (computed join keys on most
joins); use them with `join`. Set `FUZZ_UDF` (default 0.04) to how often an
expression calls a user function (`map_batches`, `map_elements`); 0.5 fuzzes
those calls.
