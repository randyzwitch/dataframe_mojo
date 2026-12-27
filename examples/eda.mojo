"""Explore, clean, join and summarize a small orders table from start to end.

Run from the repository root: `pixi run mojo run -I . examples/eda.mojo`.
The walkthrough is in docs/dev/eda.md.
"""
from std.os import makedirs
from std.testing import assert_equal, assert_true
from dataframe import (
    Column,
    CsvField,
    CsvSchema,
    DataFrame,
    Series,
    col,
    read_csv,
    scan_csv,
)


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


def main() raises:
    # 1. Load eagerly and look at the table.
    var orders = read_csv("examples/eda_orders.csv", orders_schema())
    var customers = read_csv("examples/eda_customers.csv")
    print("== schema ==")
    print(orders.schema())
    print(customers.schema())
    print("== first rows ==")
    print(orders.head(5))
    assert_equal(orders.height(), 11)
    assert_equal(orders.width(), 5)

    # 2. Count what is missing. Null means no value was recorded. NaN is a
    # float value that is not a number. They are counted separately.
    print("== nulls per column ==")
    print(orders.null_count())
    var nan_amounts = orders.select(
        col("amount").is_nan().sum().alias("nan_amounts")
    )
    print(nan_amounts)
    assert_equal(orders.column("amount").null_count(), 1)
    assert_true(nan_amounts.column("nan_amounts").uint32().value(0) == 1)

    # 3. Find repeated rows, then keep the first copy of each.
    var repeats = orders.height() - orders.n_unique()
    print("repeated rows:", repeats)
    assert_equal(repeats, 1)
    var distinct = orders.unique(maintain_order=True)
    assert_equal(distinct.height(), 10)
    # After that, order_id identifies a row.
    assert_equal(distinct.n_unique(["order_id"]), distinct.height())

    # 4. Keep rows with a usable, positive amount. NaN sorts above every
    # number, so `amount > 0` alone would keep it. The null amount fails the
    # comparison and is dropped.
    var clean = distinct.filter(
        col("amount").is_not_nan(), col("amount") > 0
    ).with_columns(col("discount").fill_null(0.0))
    print("== clean orders ==")
    print(clean)
    assert_equal(clean.height(), 7)
    assert_equal(clean.column("discount").null_count(), 0)

    # 5. Check the join before trusting it.
    # Each customer must appear once, or the join would repeat orders.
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

    # 6. Summarize by region. The sort fixes the row order.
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
    print("== net sales by region ==")
    print(summary)
    var expected = DataFrame(
        [
            Series(
                "region", Column[String](["east", "north", "unknown", "west"])
            ),
            Series("orders", Column[Int64]([2, 1, 2, 2])),
            Series("net_total", Column[Float64]([113.0, 99.75, 210.0, 112.0])),
            Series("net_mean", Column[Float64]([56.5, 99.75, 105.0, 56.0])),
            Series("net_max", Column[Float64]([90.375, 99.75, 150.0, 80.0])),
        ]
    )
    assert_true(summary.equals(expected))

    # 7. The same steps as one lazy plan. Nothing is read until collect().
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
    print("== lazy plan ==")
    print(plan.explain())
    assert_true(plan.collect().equals(expected))

    # 8. Export the summary and read it back.
    makedirs("build", exist_ok=True)
    var path = "build/eda_region_summary.csv"
    summary.write_csv(path)
    var reread = read_csv(path, CsvSchema.of(summary))
    assert_true(reread.equals(summary))
    print("== exported CSV ==")
    print(summary.write_csv())
