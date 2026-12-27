# Exploring a dataset from start to finish

This walkthrough takes a small orders table from a first look to a summary
you can trust. It checks the table, cleans it, validates a join and
aggregates. Then it runs the same steps as one lazy query and exports the
result.

The program is [`examples/eda.mojo`](../../examples/eda.mojo). It reads two
files that ship with the repository:
[`eda_orders.csv`](../../examples/eda_orders.csv) (11 rows) and
[`eda_customers.csv`](../../examples/eda_customers.csv) (5 rows). It needs no
GPU, no network and no Python. Run it from the repository root:

```sh
pixi run mojo run -I . examples/eda.mojo
```

The output shown below is pasted from a run. The program asserts the row
counts at each step and every value of the final summary, so a change in
behavior makes it fail instead of printing something different.

## The data

The orders file has the problems real exports have:

- order 4 appears twice;
- order 3 has `NaN` as its amount and order 9 has no amount at all;
- order 2 has no discount;
- order 5 is a refund, with a negative amount;
- order 6 names customer 105, who is not in the customers file;
- order 7 has no customer.

## 1. Load eagerly and look

An eager `DataFrame` holds its rows in memory, and each method runs at once.
That suits exploring: you look at a result, then decide the next step.

The program states the column types it expects instead of letting the reader
guess them. A file that does not fit those types then fails while loading.

```mojo
def orders_schema() raises -> CsvSchema:
    return CsvSchema(
        [
            CsvField.int64("order_id"),
            CsvField.int64("customer_id"),
            CsvField.date("order_date"),
            CsvField.float64("amount"),
            CsvField.float64("discount"),
        ]
    )


var orders = read_csv("examples/eda_orders.csv", orders_schema())
var customers = read_csv("examples/eda_customers.csv")
print("== schema ==")
print(orders.schema())
print(customers.schema())
print("== first rows ==")
print(orders.head(5))
```

```text
== schema ==
Schema({"order_id": int64, "customer_id": int64, "order_date": date, "amount": float64, "discount": float64})
Schema({"customer_id": int64, "region": string, "segment": string})
== first rows ==
shape: (5, 5)
┌──────────┬─────────────┬────────────┬────────┬──────────┐
│ order_id ┆ customer_id ┆ order_date ┆ amount ┆ discount │
│ ---      ┆ ---         ┆ ---        ┆ ---    ┆ ---      │
│ i64      ┆ i64         ┆ date       ┆ f64    ┆ f64      │
╞══════════╪═════════════╪════════════╪════════╪══════════╡
│ 1        ┆ 101         ┆ 2026-01-05 ┆ 120.5  ┆ 0.25     │
│ 2        ┆ 102         ┆ 2026-01-05 ┆ 80.0   ┆ null     │
│ 3        ┆ 101         ┆ 2026-01-06 ┆ nan    ┆ 0.0      │
│ 4        ┆ 103         ┆ 2026-01-07 ┆ 45.25  ┆ 0.5      │
│ 4        ┆ 103         ┆ 2026-01-07 ┆ 45.25  ┆ 0.5      │
└──────────┴─────────────┴────────────┴────────┴──────────┘
```

## 2. Count what is missing

Null and NaN are different things. Null means no value was recorded. NaN
("not a number") is a float value, the result of something like `0.0 / 0.0`
or, here, the text `NaN` in the file. `null_count` counts nulls only, and
`is_nan` finds NaN only.

```mojo
print(orders.null_count())
var nan_amounts = orders.select(
    col("amount").is_nan().sum().alias("nan_amounts")
)
print(nan_amounts)
```

```text
shape: (1, 5)
┌──────────┬─────────────┬────────────┬────────┬──────────┐
│ order_id ┆ customer_id ┆ order_date ┆ amount ┆ discount │
│ ---      ┆ ---         ┆ ---        ┆ ---    ┆ ---      │
│ i64      ┆ i64         ┆ i64        ┆ i64    ┆ i64      │
╞══════════╪═════════════╪════════════╪════════╪══════════╡
│ 0        ┆ 1           ┆ 0          ┆ 1      ┆ 1        │
└──────────┴─────────────┴────────────┴────────┴──────────┘
shape: (1, 1)
┌─────────────┐
│ nan_amounts │
│ ---         │
│ u32         │
╞═════════════╡
│ 1           │
└─────────────┘
```

The file has one null `customer_id`, one null `amount` and one null
`discount`, plus one NaN `amount`.

## 3. Find repeated rows

`n_unique()` counts distinct rows, so the difference from `height()` is the
number of extra copies. `unique(maintain_order=True)` keeps the first copy of
each row, in input order. Without `maintain_order=True` the surviving rows
may come back in any order.

```mojo
var repeats = orders.height() - orders.n_unique()
print("repeated rows:", repeats)
assert_equal(repeats, 1)
var distinct = orders.unique(maintain_order=True)
assert_equal(distinct.height(), 10)
# After that, order_id identifies a row.
assert_equal(distinct.n_unique(["order_id"]), distinct.height())
```

After this step `order_id` identifies a row, and the program asserts it.

## 4. Filter and fill

The filter keeps orders with a real, positive amount.

- A comparison with null is not true, so the null amount is dropped by
  `amount > 0`.
- NaN sorts above every number in this library, so `NaN > 0` is true. The
  filter has to exclude NaN by name with `is_not_nan()`.
- The refund is dropped because its amount is negative.

A missing discount means no discount here, so `fill_null(0.0)` replaces it.
`fill_null` does not touch NaN; `fill_nan` does that.

```mojo
var clean = distinct.filter(
    col("amount").is_not_nan(), col("amount") > 0
).with_columns(col("discount").fill_null(0.0))
```

```text
shape: (7, 5)
┌──────────┬─────────────┬────────────┬────────┬──────────┐
│ order_id ┆ customer_id ┆ order_date ┆ amount ┆ discount │
│ ---      ┆ ---         ┆ ---        ┆ ---    ┆ ---      │
│ i64      ┆ i64         ┆ date       ┆ f64    ┆ f64      │
╞══════════╪═════════════╪════════════╪════════╪══════════╡
│ 1        ┆ 101         ┆ 2026-01-05 ┆ 120.5  ┆ 0.25     │
│ 2        ┆ 102         ┆ 2026-01-05 ┆ 80.0   ┆ 0.0      │
│ 4        ┆ 103         ┆ 2026-01-07 ┆ 45.25  ┆ 0.5      │
│ 6        ┆ 105         ┆ 2026-01-09 ┆ 200.0  ┆ 0.25     │
│ 7        ┆ null        ┆ 2026-01-10 ┆ 60.0   ┆ 0.0      │
│ 8        ┆ 106         ┆ 2026-01-11 ┆ 99.75  ┆ 0.0      │
│ 10       ┆ 102         ┆ 2026-01-12 ┆ 64.0   ┆ 0.5      │
└──────────┴─────────────┴────────────┴────────┴──────────┘
```

Seven orders remain. `filter` keeps rows in input order.

## 5. Check the join before trusting it

A join can change the number of rows without any error. Two checks catch
that.

First, each customer must appear once in the customers table. If a
`customer_id` appeared twice there, the join would repeat that customer's
orders and every total would be too large. `validate="m:1"` makes the join
raise an error when a key repeats on the right side.

Second, an order may name a customer the other table does not have. An
anti join returns the left rows that find no match:

```mojo
assert_equal(customers.n_unique(["customer_id"]), customers.height())
# An anti join keeps the left rows that find no match.
var unmatched = clean.join(customers, "customer_id", "anti").sort(
    "order_id"
)
print("== orders without a customer record ==")
print(unmatched)
assert_equal(unmatched.height(), 2)
# validate="m:1" raises if a customer_id repeats on the right side.
var joined = (
    clean.join(customers, "customer_id", "left", validate="m:1")
    .with_columns(col("region").fill_null("unknown"))
    .sort("order_id")
)
# A left join onto unique keys keeps every left row exactly once.
assert_equal(joined.height(), clean.height())
```

```text
shape: (2, 5)
┌──────────┬─────────────┬────────────┬────────┬──────────┐
│ order_id ┆ customer_id ┆ order_date ┆ amount ┆ discount │
│ ---      ┆ ---         ┆ ---        ┆ ---    ┆ ---      │
│ i64      ┆ i64         ┆ date       ┆ f64    ┆ f64      │
╞══════════╪═════════════╪════════════╪════════╪══════════╡
│ 6        ┆ 105         ┆ 2026-01-09 ┆ 200.0  ┆ 0.25     │
│ 7        ┆ null        ┆ 2026-01-10 ┆ 60.0   ┆ 0.0      │
└──────────┴─────────────┴────────────┴────────┴──────────┘
```

Order 6 names an unknown customer and order 7 has a null key. A null key
never matches anything. The program keeps both orders with a left join and
labels their region `unknown`, so their sales stay in the total.

A join returns rows in no promised order. The program sorts by `order_id`
after each join.

## 6. Summarize

```mojo
var summary = (
    joined.with_columns(
        (col("amount") * (1.0 - col("discount"))).alias("net")
    )
    .group_by("region")
    .agg(
        [
            col("order_id").count().alias("orders"),
            col("net").sum().alias("net_total"),
            col("net").mean().alias("net_mean"),
            col("net").max().alias("net_max"),
        ]
    )
    .sort("region")
)
```

```text
shape: (4, 5)
┌─────────┬────────┬───────────┬──────────┬─────────┐
│ region  ┆ orders ┆ net_total ┆ net_mean ┆ net_max │
│ ---     ┆ ---    ┆ ---       ┆ ---      ┆ ---     │
│ str     ┆ i64    ┆ f64       ┆ f64      ┆ f64     │
╞═════════╪════════╪═══════════╪══════════╪═════════╡
│ east    ┆ 2      ┆ 113.0     ┆ 56.5     ┆ 90.375  │
│ north   ┆ 1      ┆ 99.75     ┆ 99.75    ┆ 99.75   │
│ unknown ┆ 2      ┆ 210.0     ┆ 105.0    ┆ 150.0   │
│ west    ┆ 2      ┆ 112.0     ┆ 56.0     ┆ 80.0    │
└─────────┴────────┴───────────┴──────────┴─────────┘
```

`group_by` returns its groups in no promised order, and the order can differ
from run to run. The final `sort("region")` fixes it. The other option is
`group_by("region", maintain_order=True)`, which returns groups in order of
first appearance.

The amounts and discounts in the sample file are exact binary fractions, so
the sums above are exact and the program compares them with `==`. With
ordinary decimal fractions, a float sum computed on several threads can
differ in its last digits from run to run. Compare such results within a
tolerance.

## 7. The same steps as a lazy query

A lazy query records the steps as a plan and runs nothing until `collect()`.
Once you know which steps you want, this is the form to keep: the library
sees the whole query and can read only the columns it uses. `scan_csv` starts
a plan from a file.

```mojo
var plan = (
    scan_csv("examples/eda_orders.csv", orders_schema())
    .unique(maintain_order=True)
    .filter(col("amount").is_not_nan())
    .filter(col("amount") > 0)
    .with_columns(col("discount").fill_null(0.0))
    .join(
        scan_csv("examples/eda_customers.csv"),
        ["customer_id"],
        "left",
        validate="m:1",
    )
    .with_columns(col("region").fill_null("unknown"))
    .with_columns((col("amount") * (1.0 - col("discount"))).alias("net"))
    .group_by("region")
    .agg(
        [
            col("order_id").count().alias("orders"),
            col("net").sum().alias("net_total"),
            col("net").mean().alias("net_mean"),
            col("net").max().alias("net_max"),
        ]
    )
    .sort("region")
)
print(plan.explain())
var result = plan.collect()
```

`explain()` returns the plan the library will run, with the last step at the
top:

```text
SORT region [materialize]
  GROUP_BY region AGG orders, net_total, net_mean, net_max [stream aggregate state]
    WITH_COLUMNS net [stream]
      WITH_COLUMNS region [stream]
        JOIN left on customer_id [stream probe; materialize build]
          SELECT order_id, customer_id, amount, discount [stream]
            WITH_COLUMNS discount [stream]
              SELECT order_id, customer_id, amount, discount [stream]
                FILTER [stream]
                  GROUP_BY order_id, customer_id, order_date, amount, discount AGG __unique_key_0, __unique_key_1 [stream aggregate state]
                    SCAN CSV examples/eda_orders.csv [stream]
          SCAN CSV examples/eda_customers.csv [project customer_id, region] [stream]
```

The customers scan carries `[project customer_id, region]`: the query never
uses `segment`, so that column is not read. The orders scan reads every
column, because `unique()` compares whole rows. The two `GROUP_BY` lines are
`unique()` and the final aggregation.

`collect()` returns the same frame as the eager steps, and the program
asserts that the two are equal.

## 8. Export

```mojo
makedirs("build", exist_ok=True)
var path = "build/eda_region_summary.csv"
summary.write_csv(path)
var reread = read_csv(path, CsvSchema.of(summary))
assert_true(reread.equals(summary))
print(summary.write_csv())
```

```text
region,orders,net_total,net_mean,net_max
east,2,113.0,56.5,90.375
north,1,99.75,99.75,99.75
unknown,2,210.0,105.0,150.0
west,2,112.0,56.0,80.0
```

The program writes the summary to `build/eda_region_summary.csv`, reads it
back with the summary's own types and checks that nothing changed.
`write_parquet` and `write_ipc` write the other formats; they need the
native library described in [Parquet](parquet.md).

## Order guarantees used here

| Step | Row order of the result |
|---|---|
| `read_csv`, `filter`, `with_columns` | input order |
| `unique` | unspecified, or input order with `maintain_order=True` |
| `join` | unspecified; sort afterwards |
| `group_by(...).agg(...)` | unspecified, or first appearance with `maintain_order=True` |
| `sort` | by the keys; rows with equal keys in unspecified order unless `maintain_order=True` |

See also [Lazy queries](lazy.md), [CSV](csv.md) and
[Coming from pandas or Polars](migration.md).
