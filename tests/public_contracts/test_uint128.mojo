"""UInt128 is an ordinary integer type over its whole range: values above
2^127, which no Int128 holds, are computed, compared, sorted, grouped, joined,
cast and written exactly, or raise, the same eager and lazy."""
# contract-group: types.uint128
from std.os import getenv
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    AnyValue,
    read_csv,
    read_ipc,
    read_parquet,
    write_csv,
    write_ipc,
    write_ndjson,
    write_parquet,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    concat,
    lit,
    when,
)

comptime _HIGH = (UInt128(1) << 127) + 5
"""Just above Int128's range: read as signed, it is negative."""


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series(
                "u",
                Column[UInt128](
                    [_HIGH, 3, 0, UInt128.max, 7],
                    [True, True, False, True, True],
                ),
            ),
            Series("g", Column[Int64]([1, 2, 1, 2, 1])),
            Series("s", Column[UInt64]([1, UInt64.max, 3, 4, 5])),
            Series("i", Column[Int64]([1, 2, 3, 4, 5])),
        ]
    )


def _run(frame: DataFrame, exprs: List[Expr], lazy: Bool) raises -> DataFrame:
    if lazy:
        return frame.lazy().select_exprs(exprs).collect()
    return frame.select_exprs(exprs)


def _u(frame: DataFrame, row: Int, name: String) raises -> UInt128:
    return frame.item(row, name).uint128()


def test_uint128_identity_display_and_values() raises:
    var dtype = DataType.UINT128
    assert_equal(dtype.name(), "uint128")
    assert_equal(dtype.short_name(), "u128")
    assert_true(DataType.parse("uint128") == dtype)
    assert_true(DataType.parse("u128") == dtype)
    assert_equal(dtype.bit_width(), 128)
    assert_true(dtype.is_integer() and dtype.is_unsigned())
    assert_true(dtype.sum_type() == dtype and dtype.product_type() == dtype)
    var frame = _frame()
    assert_equal(_u(frame, 3, "u"), UInt128.max)
    assert_true("340282366920938463463374607431768211455" in String(frame))
    assert_true(frame.item(0, "u") == AnyValue(_HIGH))
    assert_true(frame.item(0, "u") != AnyValue(UInt128(3)))


def test_uint128_arithmetic() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("u") // 2).alias("half"),
                (col("u") % 10).alias("digit"),
                (col("u") - col("u")).alias("zero"),
                (col("u") / 2).alias("float"),
                (col("u") // col("s")).alias("mixed"),
                (col("u") + col("i")).alias("signed"),
                (col("u") > lit(UInt128(1) << 127)).alias("above"),
                (col("u") > 3).alias("bare"),
                col("u").is_in([lit(_HIGH), lit(UInt128(7))]).alias("in"),
                col("u").is_in([lit(Int64(-1))]).alias("in_negative"),
                when(col("g") == 1)
                .then(col("u"))
                .otherwise(lit(UInt128.max))
                .alias("branch"),
                col("u").fill_null(9).alias("filled"),
            ],
            lazy,
        )
        assert_equal(_u(out, 3, "half"), UInt128.max // 2)
        assert_equal(_u(out, 3, "digit"), 5)
        assert_equal(_u(out, 0, "zero"), 0)
        assert_equal(out.item(0, "float").float64(), 8.507059173023462e37)
        assert_true(out.column("mixed").dtype() == DataType.UINT128)
        assert_equal(_u(out, 0, "mixed"), _HIGH)
        assert_true(out.column("signed").dtype() == DataType.FLOAT64)
        assert_true(out.item(0, "above").bool())
        assert_true(not out.item(1, "above").bool())
        assert_true(out.item(2, "above").is_null())
        assert_true(out.item(0, "bare").bool())
        assert_true(not out.item(1, "bare").bool())
        assert_true(out.item(0, "in").bool())
        assert_true(not out.item(3, "in").bool())
        assert_true(not out.item(3, "in_negative").bool())
        assert_equal(_u(out, 0, "branch"), _HIGH)
        assert_equal(_u(out, 1, "branch"), UInt128.max)
        assert_equal(_u(out, 2, "filled"), 9)
        for wrong in [
            col("u") + 1,
            col("u") - 4,
            col("u") * 2,
            col("u").sum(),
            col("u").product(),
            col("u").cum_sum(),
            col("u").cum_prod(),
            -col("u"),
        ]:
            with assert_raises(contains="overflow"):
                _ = _run(frame, [wrong.copy()], lazy)


def test_uint128_casts() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("u").cast("string").alias("text"),
                col("u").cast("string").cast("uint128").alias("back"),
                col("u").cast("float64").alias("float"),
                col("u")
                .cast("float64")
                .cast("uint128", strict=False)
                .alias("unfloat"),
                col("u").cast("int128", strict=False).alias("signed"),
                col("u").cast("uint8", strict=False).alias("byte"),
                col("u")
                .cast(DataType.decimal(38, 2), strict=False)
                .alias("decimal"),
                col("u").cast("bool").alias("flag"),
                (col("i") - 2).cast("uint128", strict=False).alias("from_i"),
                col("s").cast("uint128").alias("from_s"),
            ],
            lazy,
        )
        assert_equal(
            out.item(0, "text").string(),
            "170141183460469231731687303715884105733",
        )
        assert_true(out.item(2, "text").is_null())
        assert_equal(_u(out, 3, "back"), UInt128.max)
        assert_equal(out.item(0, "float").float64(), 1.7014118346046923e38)
        # 2^128 itself does not fit; 2^127 does.
        assert_true(out.item(3, "unfloat").is_null())
        assert_equal(_u(out, 0, "unfloat"), UInt128(1) << 127)
        for name in ["signed", "byte", "decimal"]:
            assert_true(out.item(0, name).is_null())
            assert_true(not out.item(1, name).is_null())
        assert_equal(String(out.item(1, "decimal")), "3.00")
        assert_true(out.item(0, "flag").bool())
        assert_true(out.item(0, "from_i").is_null())
        assert_equal(_u(out, 2, "from_i"), 1)
        assert_equal(_u(out, 1, "from_s"), UInt64.max.cast[DType.uint128]())
        for target in ["int128", "int64", "uint64", "date", "decimal[38,0]"]:
            with assert_raises(contains="uint128"):
                _ = _run(frame, [col("u").cast(target)], lazy)
        with assert_raises(contains="out of uint128 range"):
            _ = _run(frame, [(col("i") - 2).cast("uint128")], lazy)
        with assert_raises():
            _ = _run(frame, [lit("-1").cast("uint128")], lazy)


def test_uint128_aggregates() raises:
    var frame = _frame()
    var reductions: List[Expr] = [
        col("u").min().alias("min"),
        col("u").max().alias("max"),
        col("u").first().alias("first"),
        col("u").last().alias("last"),
        col("u").count().alias("count"),
        col("u").n_unique().alias("n"),
        col("u").mean().alias("mean"),
        col("u").median().alias("median"),
        col("u").arg_max().alias("arg_max"),
        (col("u") // 4).sum().alias("sum"),
    ]
    for lazy in [False, True]:
        var out = _run(frame, reductions, lazy)
        assert_equal(_u(out, 0, "min"), 3)
        assert_equal(_u(out, 0, "max"), UInt128.max)
        assert_equal(_u(out, 0, "first"), _HIGH)
        assert_equal(_u(out, 0, "last"), 7)
        assert_equal(out.item(0, "count").int64(), 4)
        assert_equal(String(out.item(0, "arg_max")), "3")
        assert_equal(
            _u(out, 0, "sum"), _HIGH // 4 + UInt128.max // 4 + UInt128(1)
        )
        # (2^127 + 2^128) / 4, far past any 128-bit total's range of error.
        assert_equal(out.item(0, "mean").float64(), 1.2760588759535192e38)
        var grouped = (
            frame.lazy()
            .group_by("g")
            .agg(reductions)
            .sort("g")
            .collect() if lazy else frame.group_by("g")
            .agg(reductions)
            .sort("g")
        )
        assert_equal(_u(grouped, 0, "min"), 7)
        assert_equal(_u(grouped, 0, "max"), _HIGH)
        assert_equal(_u(grouped, 1, "min"), 3)
        assert_equal(_u(grouped, 1, "max"), UInt128.max)
        assert_equal(_u(grouped, 0, "first"), _HIGH)
        assert_equal(_u(grouped, 1, "last"), UInt128.max)
        assert_equal(_u(grouped, 0, "sum"), _HIGH // 4 + 1)
        assert_equal(grouped.item(0, "mean").float64(), 8.507059173023462e37)
        with assert_raises(contains="overflow"):
            _ = frame.lazy().group_by("g").agg(col("u").sum()).collect()


def test_uint128_keys_and_sort() raises:
    # Equal low words, values on both sides of 2^127.
    var high = (UInt128(1) << 127) + 1
    var frame = DataFrame(
        [
            Series(
                "k",
                Column[UInt128]([high, 1, high, UInt128.max, 2]),
            ),
            Series("v", Column[Int64]([1, 2, 3, 4, 5])),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[UInt128]([high, UInt128.max, 5])),
            Series("w", Column[Int64]([10, 20, 30])),
        ]
    )
    for lazy in [False, True]:
        var up = frame.lazy().sort("k").collect() if lazy else frame.sort("k")
        var wanted: List[UInt128] = [1, 2, high, high, UInt128.max]
        for row in range(5):
            assert_equal(_u(up, row, "k"), wanted[row])
        var down = (
            frame.lazy()
            .sort("k", descending=True)
            .head(1)
            .collect() if lazy else frame.sort("k", descending=True)
            .head(1)
        )
        assert_equal(_u(down, 0, "k"), UInt128.max)
        var grouped = (
            frame.lazy()
            .group_by("k")
            .agg(col("v").sum())
            .sort("k")
            .collect() if lazy else frame.group_by("k")
            .agg(col("v").sum())
            .sort("k")
        )
        assert_equal(grouped.height(), 4)
        assert_equal(_u(grouped, 2, "k"), high)
        assert_equal(grouped.item(2, "v").int64(), 4)
        var joined = (
            frame.lazy()
            .join(right.lazy(), on="k")
            .sort("v")
            .collect() if lazy else frame.join(right, on="k")
            .sort("v")
        )
        assert_equal(joined.height(), 3)
        assert_equal(_u(joined, 2, "k"), UInt128.max)
        assert_equal(joined.item(2, "w").int64(), 20)
        var flags = _run(
            frame,
            [
                col("k").is_duplicated().alias("dup"),
                col("k").rank("min").alias("rank"),
                col("v").sum().over("k").alias("over"),
                col("k").max().over("v").alias("max_over"),
            ],
            lazy,
        )
        assert_true(flags.item(0, "dup").bool())
        assert_true(not flags.item(1, "dup").bool())
        assert_equal(String(flags.item(3, "rank")), "5")
        assert_equal(String(flags.item(0, "over")), "4")
        assert_equal(_u(flags, 3, "max_over"), UInt128.max)
        var kept = (
            frame.lazy()
            .filter(col("k") >= lit(high))
            .collect() if lazy else frame.filter(col("k") >= lit(high))
        )
        assert_equal(kept.height(), 3)


def test_uint128_windows() raises:
    var frame = DataFrame(
        [Series("u", Column[UInt128]([5, _HIGH, 7, UInt128.max - 10]))]
    )
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("u").cum_max().alias("cum_max"),
                col("u").cum_min().alias("cum_min"),
                col("u").rolling_max(2).alias("rolling_max"),
                col("u").rolling_min(2).alias("rolling_min"),
                col("u").rolling_mean(2).alias("rolling_mean"),
                (col("u") // 4).rolling_sum(2).alias("rolling_sum"),
                col("u").shift(1).alias("shift"),
            ],
            lazy,
        )
        assert_equal(_u(out, 2, "cum_max"), _HIGH)
        assert_equal(_u(out, 3, "cum_min"), 5)
        var sums = _run(frame, [col("u").head(3).cum_sum().alias("s")], lazy)
        assert_equal(_u(sums, 2, "s"), _HIGH + 12)
        assert_equal(_u(out, 2, "rolling_max"), _HIGH)
        assert_equal(_u(out, 2, "rolling_min"), 7)
        assert_equal(
            out.item(1, "rolling_mean").float64(), 8.507059173023462e37
        )
        assert_equal(_u(out, 1, "rolling_sum"), _HIGH // 4 + 1)
        assert_equal(_u(out, 2, "shift"), _HIGH)


def test_uint128_concat_and_replace() raises:
    var a = DataFrame([Series("x", Column[UInt64]([1, UInt64.max]))])
    var b = DataFrame([Series("x", Column[UInt128]([_HIGH]))])
    var stacked = concat([b.copy(), a.copy()])
    assert_true(stacked.column("x").dtype() == DataType.UINT128)
    assert_equal(_u(stacked, 0, "x"), _HIGH)
    assert_equal(_u(stacked, 2, "x"), UInt64.max.cast[DType.uint128]())
    for lazy in [False, True]:
        var out = _run(
            stacked,
            [col("x").replace([lit(_HIGH)], [lit(UInt128.max)]).alias("x")],
            lazy,
        )
        assert_equal(_u(out, 0, "x"), UInt128.max)
        assert_equal(_u(out, 1, "x"), 1)


def test_uint128_files() raises:
    var base = getenv("COVERAGE_TEST_TMP")
    var frame = DataFrame(
        [
            Series(
                "u",
                Column[UInt128]([UInt128.max, 1, 0], [True, True, False]),
            )
        ]
    )
    var csv = base + "/uint128.csv"
    write_csv(frame, csv)
    var schema: List[Tuple[String, DataType]] = [("u", DataType.UINT128)]
    var text = read_csv(csv, schema)
    assert_equal(_u(text, 0, "u"), UInt128.max)
    assert_true(text.item(2, "u").is_null())
    var json = base + "/uint128.json"
    write_ndjson(frame, json)
    with open(json, "r") as file:
        assert_true("340282366920938463463374607431768211455" in file.read())
    # Arrow's widest integer-like type is decimal(38, 0): what fits it is
    # written as it, and what does not raises.
    var fits = DataFrame([Series("u", Column[UInt128]([UInt128(1) << 100]))])
    for parquet in [False, True]:
        var path = base + ("/uint128.parquet" if parquet else "/uint128.arrow")
        with assert_raises(contains="38 digits"):
            if parquet:
                write_parquet(frame, path)
            else:
                write_ipc(frame, path)
        if parquet:
            write_parquet(fits, path)
        else:
            write_ipc(fits, path)
        var back = read_parquet(path) if parquet else read_ipc(path)
        assert_true(back.column("u").dtype() == DataType.decimal(38, 0))
        assert_equal(
            back.column("u").cast(DataType.UINT128).get(0).uint128(),
            UInt128(1) << 100,
        )
