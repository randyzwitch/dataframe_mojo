# dataframe_mojo

Filter, join, and summarize tabular data directly in Mojo. Import `dataframe` to
work with typed, nullable columns in memory or to build a query over local
files. If you know Polars, expressions like `col("amount").sum()` will feel
familiar. The query runs in your Mojo program without a Python runtime.

## Try it

Start with the [v0.5.0 release](https://github.com/randyzwitch/dataframe_mojo/releases/tag/v0.5.0).
Its lockfile installs Mojo 1.3.0 and the matching MAX SDK. The examples below
run from a release checkout using [Pixi](https://pixi.sh/).

```bash
git clone --branch v0.5.0 --depth 1 https://github.com/randyzwitch/dataframe_mojo.git
cd dataframe_mojo
pixi install --locked
```

Suppose a sales report should exclude refunds and show gross sales by region.
Save this as `sales.mojo` in the checkout and run `pixi run mojo run -I . sales.mojo`.

```mojo
from dataframe import Column, DataFrame, Series, col


def main() raises:
    var sales = DataFrame([
        Series("region", Column[String](["east", "west", "east", "west"])),
        Series("amount", Column[Int64]([100, 80, -20, 120])),
    ])
    var totals = (
        sales.filter(col("amount") > 0)
        .group_by("region", maintain_order=True)
        .agg(col("amount").sum().alias("gross_sales"))
    )
    print(totals)
```

| region | gross_sales |
| --- | ---: |
| east | 100 |
| west | 200 |

The filter removes the `-20` refund before aggregation. The region that
appears first in the input appears first in the result because
`maintain_order=True`.

## Query a file

Use `scan_csv` when you want to describe the whole query before reading the
result. This example finds the two largest sales in the
[included CSV](examples/sales.csv). Save it as `top_sales.mojo` and run
`pixi run mojo run -I . top_sales.mojo` from the same directory.

```mojo
from dataframe import col, scan_csv


def main() raises:
    var largest = (
        scan_csv("examples/sales.csv")
        .filter(col("amount") > 0)
        .select(["region", "amount"])
        .sort("amount", descending=True)
        .head(2)
    )
    print(largest.explain())
    print(largest.collect())
```

`explain()` shows the optimized plan. `collect()` runs it and returns a
`DataFrame` with `west, 120` followed by `east, 100`. For a program that needs
the entire CSV immediately, `read_csv(path)` returns a frame in one call.

## Query with SQL

`sql()` plans a SQL query over named frames and files and returns a
`LazyFrame`, so SQL text and methods share one optimizer and can be mixed.
Save this as `sales_sql.mojo` and run `pixi run mojo run -I . sales_sql.mojo`
from the checkout.

```mojo
from dataframe import col, sql


def main() raises:
    var totals = sql(
        """
        SELECT region, sum(amount) AS gross_sales,
               rank() OVER (ORDER BY sum(amount) DESC) AS place
        FROM 'examples/sales.csv'
        WHERE amount > 0
        GROUP BY region
        ORDER BY place
        """
    )
    print(totals.filter(col("place") <= 2).collect())
```

| region | gross_sales | place |
| --- | ---: | ---: |
| west | 200 | 1 |
| east | 100 | 2 |

Joins, subqueries, window functions, grouping sets and set operations run;
the TPC-H, TPC-DS and ClickBench queries give DuckDB's answers from their
published text. Values follow SQL conventions (nulls sort last, integer
division rounds toward zero), and integer overflow raises an error instead
of returning a wrong value. [SQL guide](docs/dev/sql.md)

## What you can build on main

| Task | What the library offers |
| --- | --- |
| Analyze tables | Use expressions to derive columns, combine tables with joins, and aggregate by one or more keys. Calculate ranks within partitions, roll up totals, or match a timestamp to a preceding observation. [Expressions](docs/dev/expressions.md) · [Grouped aggregations](docs/dev/group-expressions.md) · [Window functions](docs/dev/window-functions.md) · [As-of joins](docs/dev/join-asof.md) |
| Query a local dataset | Scan CSV or Parquet across a glob, select the fields you need, and filter on Hive partition values. The optimizer can skip whole files and prune Parquet row groups. [Multiple files and partitions](docs/dev/datasets.md) · [Lazy queries](docs/dev/lazy.md) · [SQL queries](docs/dev/sql.md) |
| Keep domain types intact | Represent money with decimals, timestamps with time zones, and nested records with list and struct columns. Nulls have their own validity bits, so a missing float stays distinct from NaN. [Types and semantics](docs/dev/semantics.md) · [Time windows](docs/dev/time-windows.md) |
| Exchange data with other tools | Share compatible column buffers through the Arrow C Data Interface. For files, read and write Parquet, Arrow IPC/Feather, and newline-delimited JSON. [Feature matrices](docs/dev/feature-matrix.md) · [Arrow interchange](docs/dev/arrow.md) · [Parquet](docs/dev/parquet.md) · [IPC](docs/dev/ipc.md) · [JSON](docs/dev/json.md) |
| Work with geographic data | Read features from GeoJSON or a shapefile, filter on their attributes, and write GeoParquet with coordinate reference system metadata. [Geospatial guide](docs/dev/geospatial.md) · [Shapefiles](docs/dev/shapefile.md) |

**Execution and memory.** The CPU executor can push filters, projections, and
limits into supported scans. Some pipelines stream batches. Sorts, join build
tables, group state, and collected results can still require substantial RAM.
On Apple silicon, the Metal provider can run eligible reductions, including
some filtered and grouped aggregations. Automatic GPU selection requires
matching calibration data. Run the [Apple silicon example](examples/apple_metal.mojo)
and check [which operations can use Metal](docs/dev/metal-quickstart.md).
[Lazy execution](docs/dev/lazy.md) · [Apple Metal](docs/dev/apple-metal.md) · [CPU and Metal API audit](docs/dev/metal-api.md)

**File dependencies.** The development package includes `libdfparquet`, a C wrapper
around conda-forge Arrow, for Parquet, IPC and compressed CSV. The v0.5.0 tag predates this change. In a source
checkout `pixi run test` prepares the wrapper automatically. Use
`pixi run prepare-native` to prepare it for other source-checkout commands.
[CSV options](docs/dev/csv.md) · [Parquet setup](docs/dev/parquet.md)

## Use it in your own Mojo project

Add this repository as a Git dependency in a fresh Pixi workspace with the
`pixi-build` preview enabled. Include the
`https://conda.modular.com/max-nightly`, `https://conda.modular.com/max`,
`conda-forge` and `https://prefix.dev/pixi-build-backends` channels.

```bash
pixi add --git https://github.com/randyzwitch/dataframe_mojo.git --tag v0.5.0 dataframe_mojo
pixi run mojo run sales.mojo
```

Use `--branch main` instead of `--tag v0.5.0` for the development version.

The package installs the CPU provider on Linux and the Metal provider on
Apple silicon. Pixi records the resolved revision in the consumer's lockfile.

Compiled Mojo packages require the compiler version that built them. Release
v0.5.0 uses Mojo 1.3.0 and requires Pixi 0.84.2. The
development branch may move to a newer Mojo build between releases. To try the
features on main, clone the default branch, run `pixi install --locked`, then
`pixi run example`.
The public API is experimental and may change between minor releases.
[Release API](https://github.com/randyzwitch/dataframe_mojo/blob/v0.5.0/docs/api.md) · [Development API](docs/api.md) · [Stability policy](docs/dev/stability.md)

## Go further

- **Using Python?** Try the [PyArrow and SQL notebook](examples/notebook/arrow_sql.ipynb) with the [bridge setup instructions](docs/dev/arrow.md).
- **Coming from pandas or Polars?** Start with equivalent operations, dtype rules, and ordering guarantees in the [migration guide](docs/dev/migration.md).
- **Looking for working code?** Run `pixi run example` for the [sales report](examples/sales.mojo), [expression examples](examples/expressions.mojo), [CSV reader](examples/read_csv.mojo), and [SQL query](examples/sql.mojo).
- **Exploring a new dataset?** The [exploratory analysis walkthrough](docs/dev/eda.md) checks, cleans, joins and summarizes a small orders table, first step by step and then as one lazy query.
- **Evaluating a workload?** Use the repository’s benchmark suites and result checks to measure the operations you care about. [Benchmark guide](docs/dev/design/benchmarks.md)
- **Contributing?** The testing guide covers native dependencies, the CPU suite, and interchange checks. [Testing guide](docs/dev/testing.md) · [Architecture](docs/dev/architecture.md)

[MIT license](LICENSE)
