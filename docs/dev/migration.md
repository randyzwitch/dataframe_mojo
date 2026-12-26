# Coming from pandas or Polars

The API follows Polars' expression style (via Narwhals) closely. The main
differences: expressions are built with `col`/`lit`; a bare number adopts the
other operand's dtype when it fits (`col("a") > 1`) and otherwise takes its own
type and promotes (`col("i") * 2.5` on an integer column is Float64);
`lit(Int64(1))` fixes a type explicitly;
equality is `==` or `.eq()`, and builds an expression rather than a Bool; and there is no index.

A `DataFrame` is eager: each method runs at once and returns a new
`DataFrame`. A `LazyFrame` is lazy: its methods record a plan, and nothing
runs until `collect()`. `frame.lazy()` and the `scan_*` functions start one;
see [Lazy scans](#lazy-scans) below.

| Task | pandas | Polars | dataframe_mojo |
|---|---|---|---|
| Read CSV | `pd.read_csv(p)` | `pl.read_csv(p)` | `read_csv(p)` or `read_csv(p, CsvSchema([...]))` |
| Write CSV | `df.to_csv(p, index=False)` | `df.write_csv(p)` | `write_csv(df, p)` |
| First rows | `df.head(5)` | `df.head(5)` | `df.head(5)` |
| Show | `print(df)` | `print(df)` | `print(df)`, `df.glimpse()` |
| Select columns | `df[["a", "b"]]` | `df.select("a", "b")` | `df.select(["a", "b"])` |
| One column | `df["a"]` | `df["a"]` | `df["a"]` (a `Series`) |
| Filter | `df[df.a > 1]` | `df.filter(pl.col("a") > 1)` | `df.filter(col("a") > 1)` |
| Equality | `df.a == "x"` | `pl.col("a") == "x"` | `col("a") == "x"` |
| New column | `df.assign(b=df.a * 2)` | `df.with_columns((pl.col("a") * 2).alias("b"))` | `df.with_columns((col("a") * 2).alias("b"))` |
| Conditional | `np.where(c, x, y)` | `pl.when(c).then(x).otherwise(y)` | `when(c).then(x).otherwise(y)` |
| Group and aggregate | `df.groupby("k").agg(s=("v", "sum"))` | `df.group_by("k").agg(pl.col("v").sum())` | `df.group_by("k").agg(col("v").sum())` |
| Window | `df.groupby("k").v.cumsum()` | `pl.col("v").cum_sum().over("k")` | `col("v").cum_sum().over("k")` |
| Sort | `df.sort_values(["a", "b"])` | `df.sort(["a", "b"])` | `df.sort(["a", "b"])` |
| Join | `df.merge(o, on="k", how="left")` | `df.join(o, on="k", how="left")` | `df.join(o, "k", "left")` |
| Concatenate | `pd.concat([a, b])` | `pl.concat([a, b])` | `concat([a, b])` |
| Deduplicate | `df.drop_duplicates()` | `df.unique()` | `df.unique()` |
| Drop nulls | `df.dropna()` | `df.drop_nulls()` | `df.drop_nulls()` |
| Fill nulls | `df.fillna(0)` | `df.fill_null(0)` | `df.fill_null(0)` |
| Cast | `df.a.astype(float)` | `pl.col("a").cast(pl.Float64)` | `col("a").cast("float64")` |
| Strings | `df.s.str.upper()` | `pl.col("s").str.to_uppercase()` | `col("s").str().to_uppercase()` |
| Pivot | `df.pivot_table(...)` | `df.pivot("on", index="i", values="v")` | `df.pivot("on", index=["i"], values="v")` |
| Unpivot | `df.melt(id_vars=["i"])` | `df.unpivot(index="i")` | `df.unpivot(index=["i"])` |
| Scan a file lazily | none | `pl.scan_csv(p)...collect()` | `scan_csv(p)...collect()` |
| Show the plan | none | `lf.explain()` | `lf.explain()` |
| Value counts | `df.a.value_counts()` | `df["a"].value_counts()` | `df["a"].value_counts()` |

Behavioral differences worth knowing:

- `n_unique()` counts null once, matching Polars. For SQL
  `COUNT(DISTINCT x)`, use `col("x").n_unique(ignore_nulls=True)`, which
  excludes nulls and returns 0 for empty or all-null inputs. The Polars
  equivalent is `pl.col("x").drop_nulls().n_unique()`; the `ignore_nulls`
  parameter is an extension here. The same rule applies inside `group_by`
  aggregations and `over()` windows.
- Sums of empty or all-null input are 0; pass `min_count=1` for null.
- Int64 arithmetic raises on overflow instead of wrapping.
- NaN is a value, distinct from null; `fill_null` does not touch NaN (use
  `fill_nan`).
- Group output order is unspecified unless `maintain_order=True`.
- Rows with equal sort keys come out in an unspecified order unless
  `sort(..., maintain_order=True)` keeps their input order, as in Polars.
- Numeric dtypes are Int8–Int128, UInt8–UInt128, Float16, Float32, Float64
  and decimals. Mixed numeric types promote, which means both operands are
  converted to one common type before the operation runs. The rules give
  DuckDB's result types, which differ from Polars in a few cases
  (`Int64 + Float32` is Float32, `decimal[10,2] + Int64` is `decimal[22,2]`,
  `Int8 + UInt8` is Int64); see
  [Expressions: Binding and shape](expressions.md#binding-and-shape) for
  every rule and [Types and semantics](semantics.md#shape-and-types) for
  what each type stores.
- A signed integer beside an unsigned one needs no cast; see
  [Signed beside unsigned integers](#signed-beside-unsigned-integers) below.
  The one pair to watch is UInt128 beside a signed integer, which computes
  in Float64.
- Sums of integers up to 32 bits produce Int64 (Polars widens 8- and 16-bit
  integers and lets Int32 and UInt32 sums wrap); `cum_sum` widens only 8- and
  16-bit integers, as in Polars.

## Signed beside unsigned integers

When one operand is signed and the other unsigned, the operation runs in a
type that holds every value of both. You do not cast first.

| Operands | Arithmetic result | Polars | pandas |
|---|---|---|---|
| Int8, UInt8 | Int64 | Int16 | int16 |
| Int64, UInt64 | Int128 | Int128 | float64 |
| Int64, UInt128 | Float64 | Int128 | no 128-bit integers |

Comparisons also convert both sides to a type that holds every value of
both (Int8 against UInt8 compares in Int16), so `-1 < 255` is true. The
unsigned value is never reread as a negative number.

No integer type holds both the top of the UInt128 range and negative
numbers, so UInt128 beside a signed integer computes in Float64. Float64
stores whole numbers exactly only up to 2^53 (9,007,199,254,740,992); above
that the result is rounded. To keep every digit, cast both operands to one
integer type first. A strict cast raises if a value does not fit.

```mojo
var numbers = DataFrame(
    [
        Series("i8", Column[Int8]([-1, 100])),
        Series("u8", Column[UInt8]([255, 100])),
        Series("i64", Column[Int64]([-1, 100])),
        Series("u64", Column[UInt64]([UInt64.max, 100])),
        # 2**53 + 1, the first whole number Float64 cannot hold.
        Series("u128", Column[UInt128]([9007199254740993, 100])),
    ]
)
var promoted = numbers.select(
    (col("i8") + col("u8")).alias("i8_u8"),
    (col("i8") < col("u8")).alias("i8_lt_u8"),
    (col("i64") + col("u64")).alias("i64_u64"),
    (col("i64") + col("u128")).alias("i64_u128"),
    (col("i64").cast("int128") + col("u128").cast("int128")).alias("exact"),
)
print(promoted)
```

```text
shape: (2, 5)
┌───────┬──────────┬──────────────────────┬────────────────────┬──────────────────┐
│ i8_u8 ┆ i8_lt_u8 ┆ i64_u64              ┆ i64_u128           ┆ exact            │
│ ---   ┆ ---      ┆ ---                  ┆ ---                ┆ ---              │
│ i64   ┆ bool     ┆ i128                 ┆ f64                ┆ i128             │
╞═══════╪══════════╪══════════════════════╪════════════════════╪══════════════════╡
│ 254   ┆ true     ┆ 18446744073709551614 ┆ 9007199254740991.0 ┆ 9007199254740992 │
│ 200   ┆ false    ┆ 200                  ┆ 200.0              ┆ 200              │
└───────┴──────────┴──────────────────────┴────────────────────┴──────────────────┘
```

The `i64_u128` column is off by one in its first row: 2^53 + 1 was rounded to
2^53 on the way to Float64 before -1 was added. The `exact` column, computed
in Int128, is right.

## Lazy scans

`scan_csv`, `scan_parquet`, `scan_ipc` and `scan_ndjson` return a
`LazyFrame` without reading the file's rows. Each method adds a step to a
plan. `explain()` returns the plan as text, and `collect()` runs it and
returns a `DataFrame`. Because the whole query is known before it runs, the
reader can skip columns the query never uses.

```mojo
var plan = (
    scan_csv("examples/sales.csv")
    .filter(col("amount") > 0)
    .group_by("region")
    .agg(col("amount").sum().alias("gross_sales"))
    .sort("gross_sales", descending=True)
)
print(plan.explain())
var totals = plan.collect()
print(totals)
```

`explain()` returns the plan, with the last step at the top:

```text
SORT gross_sales [materialize]
  GROUP_BY region AGG gross_sales [stream aggregate state]
    FILTER [stream]
      SCAN CSV examples/sales.csv [stream]
```

`collect()` returns:

```text
shape: (2, 2)
┌────────┬─────────────┐
│ region ┆ gross_sales │
│ ---    ┆ ---         │
│ str    ┆ i64         │
╞════════╪═════════════╡
│ west   ┆ 200         │
│ east   ┆ 100         │
└────────┴─────────────┘
```

Row order is part of the query. `group_by` alone leaves the order of its
groups unspecified, so this query sorts before collecting. Without the sort,
pass `maintain_order=True` to `group_by` to get groups in order of first
appearance.

[`examples/migration.mojo`](../../examples/migration.mojo) holds both
snippets and checks the dtypes, values and row order shown here. Run it from
a checkout with `pixi run mojo run -I . examples/migration.mojo`.

## Release and development versions

The [README quickstart](../../README.md#try-it) installs release v0.5.0.
This guide describes the development branch. The promotion rules and lazy
scans above are the same in v0.5.0. One rule here is newer: in v0.5.0 a
`sum` over Int32 or UInt32 keeps the 32-bit type and raises when the total
does not fit, while the development branch returns Int64.
