"""Int128 is an ordinary integer column type: named, parsed, cast, computed
with overflow checks, compared, sorted, grouped, joined and stacked, the same
eager and lazy. Mixed with UInt64 it is the type both promote to."""
# contract-group: types.int128
from std.os import getenv
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    AnyValue,
    read_csv,
    read_ipc,
    read_parquet,
    write_csv,
    write_ipc,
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


def _big() -> Int128:
    """A value no 64-bit integer holds."""
    return (Int128(1) << 100) + Int128(7)


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series(
                "h",
                Column[Int128](
                    [_big(), Int128(-3), Int128(0), Int128(5)],
                    [True, True, False, True],
                ),
            ),
            Series("g", Column[Int64]([1, 2, 1, 2])),
            Series("i", Column[Int64]([-1, 2, 3, Int64.min])),
            Series("u", Column[UInt64]([UInt64.max, 1, 2, 3])),
        ]
    )


def _run(frame: DataFrame, exprs: List[Expr], lazy: Bool) raises -> DataFrame:
    if lazy:
        return frame.lazy().select_exprs(exprs).collect()
    return frame.select_exprs(exprs)


def _int128(frame: DataFrame, row: Int, name: String) raises -> Int128:
    return frame.item(row, name).numeric[DType.int128]()


def test_int128_dtype_identity() raises:
    var dtype = DataType.INT128
    assert_true(dtype == DataType.of(DType.int128))
    assert_equal(dtype.name(), "int128")
    assert_equal(dtype.short_name(), "i128")
    assert_true(DataType.parse("int128") == dtype)
    assert_equal(dtype.bit_width(), 128)
    assert_true(dtype.is_integer())
    assert_true(dtype.is_numeric())
    assert_true(dtype.is_signed())
    assert_true(not dtype.is_unsigned())
    assert_true(dtype.sum_type() == dtype)
    assert_true(dtype.product_type() == dtype)
    assert_true(dtype.physical() == dtype)


def test_int128_values_display_and_read_back() raises:
    var frame = _frame()
    assert_true(frame.column("h").dtype() == DataType.INT128)
    assert_equal(_int128(frame, 0, "h"), _big())
    assert_true(frame.item(2, "h").is_null())
    assert_equal(String(frame.item(0, "h")), "1267650600228229401496703205383")
    var text = String(frame)
    assert_true("i128" in text)
    assert_true("1267650600228229401496703205383" in text)


def test_int128_arithmetic_eager_and_lazy() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("h") + col("h")).alias("add"),
                (col("h") - 1).alias("sub"),
                (col("h") * 2).alias("mul"),
                (col("h") // 2).alias("div"),
                (col("h") % 4).alias("mod"),
                (col("h") / 2).alias("true_div"),
                col("h").abs().alias("abs"),
                (-col("h")).alias("neg"),
                (col("h") % 100).pow(2).alias("pow"),
            ],
            lazy,
        )
        assert_true(out.column("add").dtype() == DataType.INT128)
        assert_true(out.column("sub").dtype() == DataType.INT128)
        assert_true(out.column("mul").dtype() == DataType.INT128)
        assert_true(out.column("div").dtype() == DataType.INT128)
        assert_true(out.column("mod").dtype() == DataType.INT128)
        assert_true(out.column("true_div").dtype() == DataType.FLOAT64)
        assert_true(out.column("abs").dtype() == DataType.INT128)
        assert_true(out.column("neg").dtype() == DataType.INT128)
        assert_equal(_int128(out, 0, "add"), _big() * 2)
        assert_equal(_int128(out, 0, "sub"), _big() - 1)
        assert_equal(_int128(out, 1, "mul"), Int128(-6))
        assert_equal(_int128(out, 0, "div"), _big() // 2)
        assert_equal(_int128(out, 1, "div"), Int128(-2))
        assert_equal(_int128(out, 1, "mod"), Int128(1))
        assert_equal(out.item(3, "true_div").float64(), 2.5)
        assert_equal(_int128(out, 1, "abs"), Int128(3))
        assert_equal(_int128(out, 0, "neg"), -_big())
        assert_equal(_int128(out, 3, "pow"), Int128(25))
        assert_equal(_int128(out, 1, "pow"), Int128(9409))
        assert_true(out.item(2, "add").is_null())


def test_int128_overflow_raises() raises:
    var top = DataFrame(
        [
            Series("h", Column[Int128]([Int128.max, Int128.min])),
            Series("one", Column[Int128]([1, 1])),
        ]
    )
    var pair = DataFrame([Series("h", Column[Int128]([Int128.max, 2]))])
    for lazy in [False, True]:
        with assert_raises(contains="overflow"):
            _ = _run(top, [col("h").head(1) + col("one").head(1)], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(top, [col("h").tail(1) - col("one").tail(1)], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(top, [col("h") * 2], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(top, [col("h").tail(1) // -1], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(top, [(-col("h")).tail(1)], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(top, [col("h").abs().tail(1)], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(top, [col("h").head(1).pow(2)], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(pair, [col("h").sum()], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(pair, [col("h").cum_sum()], lazy)
        with assert_raises(contains="overflow"):
            _ = _run(pair, [col("h").product()], lazy)


def test_uint64_beside_signed_promotes_to_int128() raises:
    # -1 + UInt64.max needs 65 bits; the result type holds it exactly.
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("i") + col("u")).alias("add"),
                (col("i") * col("u")).alias("mul"),
                (col("i") < col("u")).alias("lt"),
                (col("h") + col("u")).alias("wide"),
                (col("h") + col("i")).alias("signed"),
                (col("h") + 1.5).alias("float"),
                when(col("g") == 1)
                .then(col("i"))
                .otherwise(col("u"))
                .alias("branch"),
            ],
            lazy,
        )
        assert_true(out.column("add").dtype() == DataType.INT128)
        assert_true(out.column("mul").dtype() == DataType.INT128)
        assert_true(out.column("wide").dtype() == DataType.INT128)
        assert_true(out.column("signed").dtype() == DataType.INT128)
        assert_true(out.column("float").dtype() == DataType.FLOAT64)
        assert_true(out.column("branch").dtype() == DataType.INT128)
        assert_equal(
            _int128(out, 0, "add"), Int128(UInt64.max.cast[DType.int128]() - 1)
        )
        assert_equal(_int128(out, 0, "mul"), -UInt64.max.cast[DType.int128]())
        assert_equal(
            _int128(out, 3, "mul"),
            Int128(Int64.min) * Int128(3),
        )
        assert_true(out.item(0, "lt").bool())
        assert_equal(_int128(out, 1, "branch"), Int128(1))
        assert_equal(_int128(out, 0, "branch"), Int128(-1))


def test_int128_casts() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("h").cast(DataType.STRING).alias("text"),
                col("h").cast(DataType.FLOAT64).alias("f64"),
                col("i").cast(DataType.INT128).alias("from_i64"),
                col("u").cast("int128").alias("from_u64"),
                col("h").cast(DataType.INT64, strict=False).alias("narrow"),
                lit("-170141183460469231731687303715884105728")
                .cast(DataType.INT128)
                .alias("parsed"),
                lit(2.5e30).cast(DataType.INT128).alias("from_float"),
            ],
            lazy,
        )
        assert_equal(
            out.item(0, "text").string(), "1267650600228229401496703205383"
        )
        assert_equal(out.item(0, "f64").float64(), Float64(_big()))
        assert_equal(_int128(out, 3, "from_i64"), Int128(Int64.min))
        assert_equal(
            _int128(out, 0, "from_u64"), UInt64.max.cast[DType.int128]()
        )
        assert_true(out.item(0, "narrow").is_null())
        assert_equal(out.item(1, "narrow").int64(), -3)
        assert_equal(_int128(out, 0, "parsed"), Int128.min)
        assert_equal(
            _int128(out, 0, "from_float"), Float64(2.5e30).cast[DType.int128]()
        )
        with assert_raises():
            _ = _run(frame, [col("h").cast(DataType.INT64)], lazy)
        with assert_raises():
            _ = _run(
                frame,
                [
                    lit("170141183460469231731687303715884105728").cast(
                        DataType.INT128
                    )
                ],
                lazy,
            )


def test_int128_filter_sort_and_compare() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var kept = (
            frame.lazy()
            .filter(col("h") > 0)
            .collect() if lazy else frame.filter(col("h") > 0)
        )
        assert_equal(kept.height(), 2)
        assert_equal(_int128(kept, 0, "h"), _big())
        var sorted = (
            frame.lazy()
            .sort("h", nulls_last=True)
            .collect() if lazy else frame.sort("h", nulls_last=True)
        )
        assert_equal(_int128(sorted, 0, "h"), Int128(-3))
        assert_equal(_int128(sorted, 1, "h"), Int128(5))
        assert_equal(_int128(sorted, 2, "h"), _big())
        assert_true(sorted.item(3, "h").is_null())
        var down = (
            frame.lazy()
            .sort("h", descending=True, nulls_last=True)
            .collect() if lazy else frame.sort(
                "h", descending=True, nulls_last=True
            )
        )
        assert_equal(_int128(down, 0, "h"), _big())


def test_int128_reductions_and_groups() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("h").sum().alias("sum"),
                col("h").min().alias("min"),
                col("h").max().alias("max"),
                col("h").mean().alias("mean"),
                col("h").count().alias("count"),
                col("h").n_unique().alias("n_unique"),
                col("h").head(2).product().alias("product"),
                col("h").std().alias("std"),
            ],
            lazy,
        )
        assert_true(out.column("sum").dtype() == DataType.INT128)
        assert_equal(_int128(out, 0, "sum"), _big() + 2)
        assert_equal(_int128(out, 0, "min"), Int128(-3))
        assert_equal(_int128(out, 0, "max"), _big())
        assert_equal(out.item(0, "mean").float64(), Float64(_big() + 2) / 3)
        assert_equal(String(out.item(0, "count")), "3")
        assert_equal(String(out.item(0, "n_unique")), "4")
        assert_true(out.column("product").dtype() == DataType.INT128)
        assert_equal(_int128(out, 0, "product"), _big() * -3)
        assert_true(out.column("std").dtype() == DataType.FLOAT64)
        var grouped = (
            frame.lazy()
            .group_by("g")
            .agg([col("h").sum().alias("s"), col("h").max().alias("m")])
            .sort("g")
            .collect() if lazy else frame.group_by("g")
            .agg([col("h").sum().alias("s"), col("h").max().alias("m")])
            .sort("g")
        )
        assert_true(grouped.column("s").dtype() == DataType.INT128)
        assert_equal(_int128(grouped, 0, "s"), _big())
        assert_equal(_int128(grouped, 1, "s"), Int128(2))
        assert_equal(_int128(grouped, 1, "m"), Int128(5))
        var keyed = (
            frame.lazy()
            .group_by("h")
            .agg(col("g").sum().alias("s"))
            .sort("h", nulls_last=True)
            .collect() if lazy else frame.group_by("h")
            .agg(col("g").sum().alias("s"))
            .sort("h", nulls_last=True)
        )
        assert_equal(keyed.height(), 4)
        assert_equal(_int128(keyed, 2, "h"), _big())
        assert_equal(keyed.item(2, "s").int64(), 1)


def test_int128_join_keys_and_concat() raises:
    var left = DataFrame(
        [
            Series("k", Column[Int128]([_big(), Int128(-1), Int128(2)])),
            Series("a", Column[Int64]([1, 2, 3])),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int128]([Int128(2), _big()])),
            Series("b", Column[Int64]([20, 10])),
        ]
    )
    for lazy in [False, True]:
        var joined = (
            left.lazy()
            .join(right.lazy(), on="k")
            .sort("a")
            .collect() if lazy else left.join(right, on="k")
            .sort("a")
        )
        assert_equal(joined.height(), 2)
        assert_equal(_int128(joined, 0, "k"), _big())
        assert_equal(joined.item(0, "b").int64(), 10)
        assert_equal(joined.item(1, "b").int64(), 20)
    # Int64 and UInt64 stack as Int128, which holds both.
    var a = DataFrame([Series("x", Column[Int64]([-1]))])
    var b = DataFrame([Series("x", Column[UInt64]([UInt64.max]))])
    var stacked = concat([a.copy(), b.copy()])
    assert_true(stacked.column("x").dtype() == DataType.INT128)
    assert_equal(_int128(stacked, 0, "x"), Int128(-1))
    assert_equal(_int128(stacked, 1, "x"), UInt64.max.cast[DType.int128]())
    var lazy_stacked = concat([a.lazy(), b.lazy()]).collect()
    assert_true(lazy_stacked.column("x").dtype() == DataType.INT128)
    # Int64 and UInt64 join keys match by value through Int128.
    var signed = DataFrame([Series("k", Column[Int64]([-1, 7]))])
    var unsigned = DataFrame(
        [
            Series("k", Column[UInt64]([7, UInt64.max])),
            Series("v", Column[Int64]([70, 1])),
        ]
    )
    var matched = signed.join(unsigned, on="k")
    assert_equal(matched.height(), 1)
    assert_equal(matched.item(0, "v").int64(), 70)


def test_int128_literal_and_sequence_ops() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("h") + lit(_big())).alias("lit"),
                col("h").fill_null(lit(Int128(9))).alias("filled"),
                col("h").shift(1).alias("shifted"),
                col("h").cum_sum().alias("cum"),
                col("h").is_in([lit(Int128(5)), lit(_big())]).alias("in"),
                col("h").rolling_sum(2).alias("rolling"),
                col("h").cum_max().alias("cum_max"),
                col("h").max().over("g").alias("max_over"),
                col("h").sum().over("g").alias("sum_over"),
                col("h").diff().alias("diff"),
            ],
            lazy,
        )
        assert_equal(out.column("lit").dtype().name(), "int128")
        assert_equal(_int128(out, 0, "lit"), _big() * 2)
        assert_equal(_int128(out, 2, "filled"), Int128(9))
        assert_true(out.item(0, "shifted").is_null())
        assert_equal(_int128(out, 1, "shifted"), _big())
        assert_equal(_int128(out, 3, "cum"), _big() + 2)
        assert_true(out.item(0, "in").bool())
        assert_true(not out.item(1, "in").bool())
        assert_equal(_int128(out, 1, "rolling"), _big() - 3)
        assert_true(out.item(2, "rolling").is_null())
        assert_equal(_int128(out, 3, "cum_max"), _big())
        assert_equal(_int128(out, 2, "max_over"), _big())
        assert_equal(_int128(out, 3, "max_over"), Int128(5))
        assert_equal(_int128(out, 1, "sum_over"), Int128(2))
        assert_equal(_int128(out, 1, "diff"), Int128(-3) - _big())


def test_int128_files() raises:
    # CSV keeps Int128 as text; Arrow, IPC and Parquet have no 128-bit
    # integer, so they hold it as decimal[38,0], the same 16-byte values.
    var frame = DataFrame(
        [
            Series(
                "h",
                Column[Int128](
                    [_big(), -_big(), Int128(0)], [True, True, False]
                ),
            )
        ]
    )
    var base = getenv("COVERAGE_TEST_TMP")
    var csv = base + "/int128.csv"
    write_csv(frame, csv)
    var schema: List[Tuple[String, DataType]] = [("h", DataType.INT128)]
    var text = read_csv(csv, schema)
    assert_true(text.column("h").dtype() == DataType.INT128)
    assert_equal(_int128(text, 1, "h"), -_big())
    assert_true(text.item(2, "h").is_null())
    for parquet in [False, True]:
        var path = base + ("/int128.parquet" if parquet else "/int128.arrow")
        if parquet:
            write_parquet(frame, path)
        else:
            write_ipc(frame, path)
        var back = read_parquet(path) if parquet else read_ipc(path)
        assert_true(back.column("h").dtype() == DataType.decimal(38, 0))
        var wide = back.column("h").cast(DataType.INT128)
        assert_equal(wide.get(0).numeric[DType.int128](), _big())
        assert_equal(wide.get(1).numeric[DType.int128](), -_big())
        assert_true(wide.get(2).is_null())


def test_decimal_csv_columns_still_parse_scaled_text() raises:
    # Decimals are stored as Int128 too; their CSV text keeps the decimal
    # parser.
    var path = getenv("COVERAGE_TEST_TMP") + "/decimal128.csv"
    with open(path, "w") as file:
        file.write("d\n1.25\n-3.50\n\n7\n")
    var schema: List[Tuple[String, DataType]] = [("d", DataType.decimal(20, 2))]
    var frame = read_csv(path, schema)
    assert_equal(String(frame.item(0, "d")), "1.25")
    assert_equal(String(frame.item(1, "d")), "-3.50")
    assert_true(frame.item(2, "d").is_null())
    assert_equal(String(frame.item(3, "d")), "7.00")


def test_int128_keys_differing_only_above_64_bits_stay_apart() raises:
    # Equal low words, different high words: every key route must compare
    # all 128 bits.
    var high = Int128(1) << 70
    var frame = DataFrame(
        [
            Series(
                "k",
                Column[Int128]([high + 1, Int128(1), high + 1, Int128(2)]),
            ),
            Series("v", Column[Int64]([1, 2, 3, 4])),
        ]
    )
    for lazy in [False, True]:
        var grouped = (
            frame.lazy()
            .group_by("k")
            .agg(col("v").sum())
            .sort("k")
            .collect() if lazy else frame.group_by("k")
            .agg(col("v").sum())
            .sort("k")
        )
        assert_equal(grouped.height(), 3)
        assert_equal(_int128(grouped, 0, "k"), Int128(1))
        assert_equal(grouped.item(0, "v").int64(), 2)
        assert_equal(_int128(grouped, 2, "k"), high + 1)
        assert_equal(grouped.item(2, "v").int64(), 4)
        var flags = _run(frame, [col("k").is_duplicated().alias("dup")], lazy)
        assert_true(flags.item(0, "dup").bool())
        assert_true(not flags.item(1, "dup").bool())
        var unique = (
            frame.lazy()
            .unique(["k"])
            .collect() if lazy else frame.unique(["k"])
        )
        assert_equal(unique.height(), 3)


def test_int128_words_are_never_read_at_64_bits() raises:
    # 1 and 2^64 fold to one 64-bit hash word; enough rows to group in
    # parallel.
    var n = 200_000
    var keys = List[Int128](capacity=n)
    var wide = List[UInt128](capacity=n)
    for i in range(n):
        keys.append(Int128(1) if i % 2 == 0 else Int128(1) << 64)
        wide.append(UInt128(1) if i % 2 == 0 else UInt128(1) << 64)
    var many = DataFrame(
        [
            Series("k", Column[Int128](keys^)),
            Series("u", Column[UInt128](wide^)),
        ]
    )
    var few = DataFrame(
        [
            Series("h", Column[Int128]([_big(), 2, 3])),
            Series("i", Column[Int64]([-1, 2, 3])),
        ]
    )
    for lazy in [False, True]:
        for name in ["k", "u"]:
            var firsts = _run(
                many, [col(name).is_first_distinct().sum().alias("n")], lazy
            )
            assert_equal(String(firsts.item(0, "n")), "2")
        var out = _run(
            few,
            [
                col("h").cum_prod().alias("product"),
                col("h").replace([lit(_big())], [lit(_big() + 1)]).alias("new"),
                # The bits of -1, but another value.
                col("i").is_in([lit(UInt64.max)]).alias("in"),
            ],
            lazy,
        )
        assert_equal(_int128(out, 2, "product"), _big() * 6)
        assert_equal(_int128(out, 0, "new"), _big() + 1)
        assert_true(not out.item(0, "in").bool())
        with assert_raises(contains="precision"):
            # 10^37 * 10^3 wraps past 128 bits.
            _ = _run(
                few,
                [(col("h") * 0 + lit(Int128(10) ** 37)).cast("decimal[38,3]")],
                lazy,
            )
