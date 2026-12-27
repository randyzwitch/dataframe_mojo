"""Fixed row integer windows expose exact numerators and checked output widths."""
# contract-group: expr.order_windows
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series, col


def test_integer_row_rolling_exact_mean_counted_overflow_and_unsigned_widening() raises:
    var large = Int64(1) << 60
    var f = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("v", Column[Int64]([0, large, 1])).slice(1, 2),
                    Series(
                        "v", Column[Int64]([0, -large, 0], [True, True, False])
                    ).slice(1, 2),
                ]
            )
        ]
    )
    var result = f.lazy().select(col("v").rolling_mean(3)).collect(engine="cpu")
    assert_equal(result.item(2, "v").float64(), Float64(1) / Float64(3))
    assert_true(result.item(3, "v").is_null())
    var extreme = DataFrame(
        [
            Series(
                "v",
                Column[Int64]([Int64.max, Int64.max, 0], [True, True, False]),
            )
        ]
    )
    assert_equal(
        extreme.lazy()
        .select(col("v").rolling_mean(2))
        .collect(engine="cpu")
        .item(1, "v")
        .float64(),
        Int64.max.cast[DType.float64](),
    )
    with assert_raises(contains="overflow"):
        _ = extreme.lazy().select(col("v").rolling_sum(2)).collect(engine="cpu")
    assert_equal(
        extreme.lazy()
        .select(col("v").rolling_sum(3, 3))
        .collect(engine="cpu")
        .column("v")
        .null_count(),
        3,
    )
    var u = DataFrame([Series("u", Column[UInt64]([UInt64.max, 0, 0]))])
    assert_equal(
        u.lazy()
        .select(col("u").rolling_sum(2, 1))
        .collect(engine="cpu")
        .item(1, "u")
        .uint64(),
        UInt64.max,
    )
    with assert_raises(contains="overflow"):
        _ = u.lazy().select(col("u").rolling_mean(8, 8)).collect(engine="cpu")


def test_integer_row_rolling_center_and_narrow_result_dtype() raises:
    var f = DataFrame(
        [
            Series(
                "v",
                Column[UInt32](
                    [4, 9, 2, 0, 0], [True, True, True, False, False]
                ),
            )
        ]
    )
    var out = (
        f.lazy()
        .select(col("v").rolling_sum(2, 0, center=True))
        .collect(engine="cpu")
    )
    assert_true(
        out.equals(
            DataFrame(
                [
                    Series(
                        "v",
                        Column[Int64](
                            [4, 13, 11, 2, 0], [True, True, True, True, False]
                        ),
                    )
                ]
            )
        )
    )
    var narrow = DataFrame([Series("v", Column[Int16]([Int16.max, Int16.max]))])
    var sum = (
        narrow.lazy().select(col("v").rolling_sum(2)).collect(engine="cpu")
    )
    assert_equal(sum.column("v").dtype().name(), "int64")
    assert_equal(sum.item(1, "v").int64(), Int64(65534))
    var i32 = DataFrame([Series("v", Column[Int32]([Int32.max, 1]))])
    var wide = i32.lazy().select(col("v").rolling_sum(2)).collect(engine="cpu")
    assert_equal(wide.column("v").dtype().name(), "int64")
    assert_equal(wide.item(1, "v").int64(), Int64(Int32.max) + 1)
