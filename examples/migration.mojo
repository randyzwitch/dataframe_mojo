"""Check the dtype and ordering rules in docs/dev/migration.md."""
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Series, col, scan_csv


def main() raises:
    # A signed integer beside an unsigned one computes in a type that holds
    # every value of both, so no cast is needed.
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
    assert_true(promoted.column("i8_u8").dtype() == DataType.INT64)
    assert_true(promoted.column("i8_lt_u8").dtype() == DataType.BOOL)
    assert_true(promoted.column("i64_u64").dtype() == DataType.INT128)
    # No integer type holds both UInt128 and negative numbers, so this pair
    # computes in Float64 and loses digits above 2**53.
    assert_true(promoted.column("i64_u128").dtype() == DataType.FLOAT64)
    assert_true(promoted.column("exact").dtype() == DataType.INT128)
    assert_equal(promoted.column("i8_u8").int64().value(0), 254)
    assert_equal(
        promoted.column("i64_u128").float64().value(0), 9007199254740991.0
    )
    var expected = DataFrame(
        [
            Series("i8_u8", Column[Int64]([254, 200])),
            Series("i8_lt_u8", Column[Bool]([True, False])),
            Series("i64_u64", Column[Int128]([18446744073709551614, 200])),
            Series(
                "i64_u128",
                Column[Float64]([9007199254740991.0, 200.0]),
            ),
            Series("exact", Column[Int128]([9007199254740992, 200])),
        ]
    )
    assert_true(promoted.equals(expected))

    # A scan records a plan. Nothing is read until `collect()` runs it.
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
    # `group_by` alone does not fix the row order. The sort does.
    var ranked = DataFrame(
        [
            Series("region", Column[String](["west", "east"])),
            Series("gross_sales", Column[Int64]([200, 100])),
        ]
    )
    assert_true(totals.equals(ranked))
