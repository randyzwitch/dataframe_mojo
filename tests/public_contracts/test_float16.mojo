"""Float16 is a float column type: named, parsed, cast, computed (in Float32
and rounded back), summarized (in Float64 and rounded back), compared,
sorted, grouped, joined, stacked and stored, the same eager and lazy.
Expected values are Polars 2.1's answers for the same data."""
# contract-group: types.float16
from std.math import isinf, isnan
from std.os import getenv
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    ArrowArray,
    ArrowSchema,
    read_csv,
    read_ipc,
    read_parquet,
    scan_parquet,
    write_csv,
    write_ipc,
    write_parquet,
    export_arrow,
    import_arrow,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    concat,
    lit,
)


def _half(value: Float64) -> Float16:
    """`value` rounded to Float16 as a cast rounds it (a FloatLiteral beyond
    65504 does not become infinity)."""
    return value.cast[DType.float16]()


def _nan() -> Float16:
    return _half(Float64(0) / Float64(0))


def _frame() raises -> DataFrame:
    # Row 4 is 70000 rounded to Float16, which overflows to infinity; row 6
    # is the smallest subnormal (6e-8 rounds to 2**-24).
    var x: List[Float16] = [
        _half(1.5),
        _half(-2.7),
        _half(0),
        _nan(),
        _half(70000),
        _half(65504),
        _half(6e-8),
        _half(-0.0),
        _half(0.1),
    ]
    var valid: List[Bool] = [
        True,
        True,
        False,
        True,
        True,
        True,
        True,
        True,
        True,
    ]
    return DataFrame(
        [
            Series("x", Column[Float16](x^, valid)),
            Series("g", Column[Int64]([1, 2, 1, 2, 1, 2, 1, 2, 1])),
            Series("i8", Column[Int8]([1, 2, 3, 4, 5, 6, 7, 8, 9])),
            Series("i16", Column[Int16]([1, 2, 3, 4, 5, 6, 7, 8, 9])),
            Series("i32", Column[Int32]([1, 2, 3, 4, 5, 6, 7, 8, 9])),
            Series("f32", Column[Float32]([1, 2, 3, 4, 5, 6, 7, 8, 9])),
        ]
    )


def _run(frame: DataFrame, exprs: List[Expr], lazy: Bool) raises -> DataFrame:
    if lazy:
        return frame.lazy().select_exprs(exprs).collect()
    return frame.select_exprs(exprs)


def _f16(frame: DataFrame, row: Int, name: String) raises -> Float16:
    return frame.item(row, name).numeric[DType.float16]()


def _assert_halves(
    frame: DataFrame, name: String, expected: List[Float64]
) raises:
    """Column `name` is Float16 and holds `expected` (NaN for NaN; nulls
    are checked separately)."""
    assert_true(frame.column(name).dtype() == DataType.FLOAT16, name)
    for i in range(len(expected)):
        if frame.item(i, name).is_null():
            continue
        var got = _f16(frame, i, name).cast[DType.float64]()
        var want = expected[i]
        if isnan(want):
            assert_true(isnan(got), name + " row " + String(i))
        else:
            assert_equal(got, want, name + " row " + String(i))


def test_float16_dtype_identity() raises:
    var dtype = DataType.FLOAT16
    assert_true(dtype == DataType.of(DType.float16))
    assert_equal(dtype.name(), "float16")
    assert_equal(dtype.short_name(), "f16")
    assert_true(DataType.parse("float16") == dtype)
    assert_true(DataType.parse("f16") == dtype)
    assert_equal(dtype.bit_width(), 16)
    assert_true(dtype.is_float())
    assert_true(dtype.is_numeric())
    assert_true(dtype.sum_type() == dtype)
    assert_true(dtype.product_type() == dtype)


def test_float16_values_and_display() raises:
    var frame = _frame()
    assert_true(frame.column("x").dtype() == DataType.FLOAT16)
    assert_equal(_f16(frame, 0, "x"), Float16(1.5))
    assert_equal(String(frame.item(1, "x")), "-2.6992188")
    assert_true(frame.item(2, "x").is_null())
    assert_true(isnan(_f16(frame, 3, "x")))
    assert_true(isinf(_f16(frame, 4, "x")))
    assert_equal(String(frame.item(5, "x")), "65504.0")
    assert_equal(_f16(frame, 6, "x").cast[DType.float64](), 2.0**-24)
    assert_equal(String(frame.item(7, "x")), "-0.0")
    assert_true("f16" in String(frame))


def test_float16_arithmetic_rounds_each_result() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("x") + col("x")).alias("add"),
                (col("x") * col("x")).alias("mul"),
                (-col("x")).alias("neg"),
                col("x").sqrt().alias("sqrt"),
                col("x").exp().alias("exp"),
                col("x").floor().alias("floor"),
                (col("x") + 1).alias("lit_int"),
                (col("x") + 1.5).alias("lit_float"),
                (col("x") / lit(Float16(3))).alias("div"),
            ],
            lazy,
        )
        var nan = Float64(0) / Float64(0)
        var inf = Float64(1) / Float64(0)
        # 65504 + 65504 overflows to infinity; the subnormal doubles exactly.
        _assert_halves(
            out,
            "add",
            [
                3.0,
                -5.3984375,
                0,
                nan,
                inf,
                inf,
                2.0**-23,
                -0.0,
                0.199951171875,
            ],
        )
        _assert_halves(
            out,
            "mul",
            [2.25, 7.28515625, 0, nan, inf, inf, 0.0, 0.0, 0.0099945068359375],
        )
        _assert_halves(
            out,
            "neg",
            [-1.5, 2.69921875, 0, nan, -inf, -65504, -(2.0**-24), 0.0],
        )
        _assert_halves(
            out,
            "sqrt",
            [1.224609375, nan, 0, nan, inf, 255.875, 0.000244140625, -0.0],
        )
        _assert_halves(
            out, "exp", [4.48046875, 0.0672607421875, 0, nan, inf, inf, 1.0]
        )
        _assert_halves(out, "floor", [1.0, -3.0, 0, nan, inf, 65504.0, 0.0])
        _assert_halves(
            out, "lit_int", [2.5, -1.69921875, 0, nan, inf, 65504.0, 1.0]
        )
        _assert_halves(
            out, "lit_float", [3.0, -1.19921875, 0, nan, inf, 65504.0, 1.5]
        )
        # The true quotient rounded once (Polars multiplies by the rounded
        # reciprocal of a literal divisor and gives -0.8994140625 and 21824).
        _assert_halves(out, "div", [0.5, -0.89990234375, 0, nan, inf, 21840.0])
        assert_true(out.item(2, "add").is_null())


def test_float16_promotion_with_other_numbers() raises:
    # Float16 widens to the narrowest float that holds every value of the
    # other operand exactly: itself for 8-bit integers, Float32 for 16-bit
    # integers and Float32, Float64 for wider integers.
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("x") + col("i8")).alias("i8"),
                (col("x") + col("i16")).alias("i16"),
                (col("x") + col("i32")).alias("i32"),
                (col("x") + col("f32")).alias("f32"),
                (col("x") + col("x").cast(DataType.FLOAT64)).alias("f64"),
            ],
            lazy,
        )
        assert_true(out.column("i8").dtype() == DataType.FLOAT16)
        assert_true(out.column("i16").dtype() == DataType.FLOAT32)
        assert_true(out.column("i32").dtype() == DataType.FLOAT64)
        assert_true(out.column("f32").dtype() == DataType.FLOAT32)
        assert_true(out.column("f64").dtype() == DataType.FLOAT64)
        # 65504 + 6 rounds back to 65504 in Float16 but not in Float32.
        assert_equal(_f16(out, 5, "i8"), Float16(65504))
        assert_equal(out.item(5, "i16").float32(), Float32(65510))
        assert_equal(out.item(8, "i8").float16(), _half(9.1015625))
        assert_equal(out.item(8, "i32").float64(), 9.0999755859375)
    var a = DataFrame([Series("x", Column[Float16]([Float16(1.5)]))])
    var b = DataFrame([Series("x", Column[Int8]([3]))])
    var c = DataFrame([Series("x", Column[Int32]([3]))])
    assert_true(
        concat([a.copy(), b.copy()]).column("x").dtype() == DataType.FLOAT16
    )
    assert_true(
        concat([a.copy(), c.copy()]).column("x").dtype() == DataType.FLOAT64
    )
    assert_true(
        concat([a.lazy(), c.lazy()]).collect().column("x").dtype()
        == DataType.FLOAT64
    )


def test_float16_reductions_compute_wide() raises:
    var frame = _frame()
    var finite = col("x").filter(col("x").is_finite())
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("x").sum().alias("sum"),
                finite.copy().sum().alias("sum_finite"),
                finite.copy().mean().alias("mean"),
                finite.copy().std().alias("std"),
                finite.copy().var().alias("var"),
                col("x").min().alias("min"),
                col("x").max().alias("max"),
                col("x").median().alias("median"),
                col("x").quantile(0.3).alias("quantile"),
            ],
            lazy,
        )
        for name in [
            "sum",
            "sum_finite",
            "mean",
            "std",
            "var",
            "min",
            "max",
            "median",
            "quantile",
        ]:
            assert_true(out.column(name).dtype() == DataType.FLOAT16, name)
        assert_true(isnan(_f16(out, 0, "sum")))
        assert_equal(_f16(out, 0, "sum_finite"), Float16(65504))
        assert_equal(_f16(out, 0, "mean"), Float16(10920))
        assert_equal(_f16(out, 0, "std"), Float16(26736))
        # The variance is about 7.1e8, far beyond Float16's range.
        assert_true(isinf(_f16(out, 0, "var")))
        assert_equal(_f16(out, 0, "min"), _half(-2.7))
        assert_true(isinf(_f16(out, 0, "max")))
        assert_equal(_f16(out, 0, "median"), _half(0.7998046875))
        assert_equal(_f16(out, 0, "quantile"), _half(0.0099945068359375))
    # 3000 tenths: a Float16 running total would stop growing at 256,
    # where a tenth is under half a step; the Float64 total is 299.93,
    # which rounds to 300.
    var tenths = DataFrame(
        [
            Series(
                "t",
                Column[Float16](List[Float16](length=3000, fill=_half(0.1))),
            )
        ]
    )
    for lazy in [False, True]:
        var out = _run(
            tenths,
            [col("t").sum().alias("sum"), col("t").mean().alias("mean")],
            lazy,
        )
        assert_equal(_f16(out, 0, "sum"), Float16(300))
        assert_equal(_f16(out, 0, "mean"), _half(0.0999755859375))


def test_float16_groups_and_windows() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var aggs: List[Expr] = [
            col("x").sum().alias("s"),
            col("x").mean().alias("m"),
            col("x").max().alias("mx"),
            col("x").median().alias("md"),
        ]
        var grouped = (
            frame.lazy()
            .group_by("g")
            .agg(aggs.copy())
            .sort("g")
            .collect() if lazy else frame.group_by("g")
            .agg(aggs.copy())
            .sort("g")
        )
        for name in ["s", "m", "mx", "md"]:
            assert_true(grouped.column(name).dtype() == DataType.FLOAT16)
        assert_true(isinf(_f16(grouped, 0, "s")))
        assert_true(isnan(_f16(grouped, 1, "s")))
        assert_equal(_f16(grouped, 1, "mx"), Float16(65504))
        assert_equal(_f16(grouped, 0, "md"), _half(0.7998046875))
        assert_equal(_f16(grouped, 1, "md"), Float16(32752))
        var out = _run(
            frame,
            [
                col("x").cum_sum().alias("cum"),
                col("x").rolling_sum(2).alias("rolling"),
                col("x").rolling_mean(2).alias("rolling_mean"),
                col("x").ewm_mean(alpha=0.5).alias("ewm"),
                col("x").diff().alias("diff"),
            ],
            lazy,
        )
        _assert_halves(out, "cum", [1.5, -1.19921875])
        _assert_halves(out, "rolling", [0, -1.19921875])
        # -1.94921875 / 1.5 rounded once (Polars rounds each Float16 step
        # and gives -1.298828125).
        _assert_halves(out, "ewm", [1.5, -1.2998046875])
        _assert_halves(out, "diff", [0, -4.19921875])
        # As in Polars, an interpolated window of Float16 is Float64.
        assert_true(out.column("rolling_mean").dtype() == DataType.FLOAT64)
        assert_equal(out.item(1, "rolling_mean").float64(), -0.599609375)


def test_float16_casts() raises:
    var frame = _frame()
    var text = Series(
        "s", Column[Int64]([0, 1, 2049, 65519, 65520, -1, 100000, 3, 4])
    ).cast(DataType.STRING)
    var with_text = DataFrame(
        [frame.column("x"), frame.column("i8"), frame.column("f32"), text^]
    )
    for lazy in [False, True]:
        var out = _run(
            with_text,
            [
                col("x").cast(DataType.INT8, strict=False).alias("i8"),
                col("x").cast(DataType.INT32, strict=False).alias("i32"),
                col("x").cast(DataType.UINT16, strict=False).alias("u16"),
                col("x").cast(DataType.INT128, strict=False).alias("i128"),
                col("x").cast(DataType.FLOAT32).alias("f32"),
                col("x").cast(DataType.FLOAT64).alias("f64"),
                col("x").cast(DataType.STRING).alias("text"),
                col("s").cast(DataType.FLOAT16).alias("from_text"),
                col("s").cast(DataType.INT64).cast("f16").alias("from_int"),
                col("s").cast(DataType.INT128).cast("f16").alias("from_i128"),
                col("f32").cast(DataType.FLOAT16).alias("from_f32"),
                (col("i8") > 3).cast(DataType.FLOAT16).alias("from_bool"),
            ],
            lazy,
        )
        # Truncation toward zero; NaN, infinity and values outside the
        # target are null.
        assert_equal(String(out.item(1, "i8")), "-2")
        assert_true(out.item(5, "i8").is_null())
        assert_true(out.item(3, "i8").is_null())
        assert_true(out.item(4, "i32").is_null())
        assert_equal(String(out.item(5, "i32")), "65504")
        assert_true(out.item(1, "u16").is_null())
        assert_equal(String(out.item(5, "u16")), "65504")
        assert_equal(String(out.item(1, "i128")), "-2")
        # Widening is exact.
        assert_equal(out.item(1, "f64").float64(), -2.69921875)
        assert_equal(out.item(6, "f64").float64(), 2.0**-24)
        assert_equal(out.item(1, "f32").float32(), Float32(-2.69921875))
        assert_equal(out.item(1, "text").string(), "-2.6992188")
        assert_equal(out.item(8, "text").string(), "0.099975586")
        # Rounding to nearest, ties to even; 65520 and beyond overflow.
        for name in ["from_text", "from_int", "from_i128"]:
            _assert_halves(
                out,
                name,
                [0.0, 1.0, 2048.0, 65504.0, Float64(1) / Float64(0), -1.0],
            )
            assert_true(isinf(_f16(out, 6, name)))
        _assert_halves(out, "from_f32", [1.0, 2.0, 3.0])
        _assert_halves(out, "from_bool", [0.0, 0.0, 0.0, 1.0])
        with assert_raises():
            _ = _run(frame, [col("x").cast(DataType.INT8)], lazy)


def test_float16_compare_sort_and_nan() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("x") > 1).alias("gt"),
                (col("x") == 0).alias("zero"),
                col("x").is_nan().alias("nan"),
                col("x").is_infinite().alias("inf"),
                col("x").fill_nan(lit(Float16(9))).alias("fill_nan"),
                col("x").fill_null(2).alias("fill_null"),
                col("x").is_in([lit(Float16(1.5))]).alias("in"),
            ],
            lazy,
        )
        var kept = _run(frame, [col("x").drop_nans().alias("x")], lazy)
        assert_equal(kept.height(), 8)
        assert_true(kept.column("x").dtype() == DataType.FLOAT16)
        # NaN compares above every number, as for other floats.
        assert_true(out.item(3, "gt").bool())
        assert_true(not out.item(6, "gt").bool())
        assert_true(out.item(7, "zero").bool())
        assert_true(out.item(3, "nan").bool())
        assert_true(not out.item(4, "nan").bool())
        assert_true(out.item(4, "inf").bool())
        assert_true(out.item(2, "nan").is_null())
        assert_equal(_f16(out, 3, "fill_nan"), Float16(9))
        assert_true(out.column("fill_null").dtype() == DataType.FLOAT16)
        assert_equal(_f16(out, 2, "fill_null"), Float16(2))
        assert_true(out.item(0, "in").bool())
        var up = (
            frame.lazy()
            .sort("x", nulls_last=True)
            .collect() if lazy else frame.sort("x", nulls_last=True)
        )
        var down = (
            frame.lazy()
            .sort("x", descending=True, nulls_last=True)
            .collect() if lazy else frame.sort(
                "x", descending=True, nulls_last=True
            )
        )
        _assert_halves(
            up,
            "x",
            [-2.69921875, -0.0, 2.0**-24, 0.0999755859375, 1.5, 65504],
        )
        assert_true(isinf(_f16(up, 6, "x")))
        assert_true(isnan(_f16(up, 7, "x")))
        assert_true(up.item(8, "x").is_null())
        assert_true(isnan(_f16(down, 0, "x")))
        assert_equal(_f16(down, 7, "x"), _half(-2.7))


def test_float16_group_and_join_keys() raises:
    # -0.0 and 0.0 are one key, and every NaN is one key, as for the other
    # floats.
    var keys: List[Float16] = [
        _half(0.0),
        _half(-0.0),
        _nan(),
        -_nan(),
        _half(1.5),
        _half(1.5),
    ]
    var frame = DataFrame(
        [
            Series("k", Column[Float16](keys^)),
            Series("v", Column[Int64]([1, 2, 3, 4, 5, 6])),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[Float16]([_half(-0.0), _nan(), _half(1.5)])),
            Series("w", Column[Int64]([10, 20, 30])),
        ]
    )
    for lazy in [False, True]:
        var grouped = (
            frame.lazy()
            .group_by("k")
            .agg(col("v").sum().alias("s"))
            .sort("k")
            .collect() if lazy else frame.group_by("k")
            .agg(col("v").sum().alias("s"))
            .sort("k")
        )
        assert_equal(grouped.height(), 3)
        assert_true(grouped.column("k").dtype() == DataType.FLOAT16)
        assert_equal(grouped.item(0, "s").int64(), 3)
        assert_equal(grouped.item(1, "s").int64(), 11)
        assert_equal(grouped.item(2, "s").int64(), 7)
        var joined = (
            frame.lazy()
            .join(right.lazy(), on="k")
            .sort("v")
            .collect() if lazy else frame.join(right, on="k")
            .sort("v")
        )
        assert_equal(joined.height(), 6)
        assert_equal(joined.item(0, "w").int64(), 10)
        assert_equal(joined.item(1, "w").int64(), 10)
        assert_equal(joined.item(2, "w").int64(), 20)
        assert_equal(joined.item(3, "w").int64(), 20)
        assert_equal(joined.item(5, "w").int64(), 30)


def test_float16_files_keep_the_type() raises:
    var frame = _frame().select(["x"])
    var base = getenv("COVERAGE_TEST_TMP")
    var csv = base + "/float16.csv"
    write_csv(frame, csv)
    var schema: List[Tuple[String, DataType]] = [("x", DataType.FLOAT16)]
    var text = read_csv(csv, schema)
    assert_true(text.column("x").equals(frame.column("x")))
    # Arrow's half-float format "e" and Parquet's FLOAT16 logical type
    # carry the values unchanged (Parquet used to widen them to Float32).
    for parquet in [False, True]:
        var path = base + ("/float16.parquet" if parquet else "/float16.arrow")
        if parquet:
            write_parquet(frame, path)
        else:
            write_ipc(frame, path)
        var back = read_parquet(path) if parquet else read_ipc(path)
        assert_true(back.column("x").dtype() == DataType.FLOAT16)
        assert_true(back.column("x").equals(frame.column("x")))
    # A filtered scan reads the Float16 row-group statistics.
    var kept = (
        scan_parquet(base + "/float16.parquet").filter(col("x") > 1).collect()
    )
    assert_equal(kept.height(), 4)
    assert_true(kept.column("x").dtype() == DataType.FLOAT16)
    for source in [frame.copy(), frame.slice(1, 5)]:
        var array = ArrowArray()
        var arrow_schema = ArrowSchema()
        export_arrow(source, array, arrow_schema)
        var back = import_arrow(array, arrow_schema)
        assert_true(back.column("x").dtype() == DataType.FLOAT16)
        assert_true(back.column("x").equals(source.column("x")))
