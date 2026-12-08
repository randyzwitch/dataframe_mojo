"""Narwhals names (#1700): shorthands and constructors agree with the
longer forms they stand for, eager and lazy, with Polars' answers."""
# contract-group: api.narwhals
# contract-group: table.schema
# contract-group: reduce.global
# contract-group: expr.temporal
# contract-group: expr.text_binary
# contract-group: io.sinks
from std.collections import Dict, Optional
from std.os import getenv, mkdir
from std.os.path import exists
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    AnyValue,
    Column,
    DataFrame,
    DataType,
    Expr,
    Field,
    LazyFrame,
    Series,
    col,
    format,
    from_dict,
    from_dicts,
    lit,
    max as col_max,
    mean as col_mean,
    median as col_median,
    min as col_min,
    new_series,
    read_csv,
    read_parquet,
    sum as col_sum,
)
from tests.support.coverage_compare import assert_frame


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("a", Column[Int64]([1, 2, 0], [True, True, False])),
            Series("b", Column[Float64]([1.0, 3.0, 5.0])),
            Series(
                "s",
                Column[String](["x", "", "y"], [True, False, True]),
            ),
        ]
    )


def _both(frame: DataFrame, exprs: List[Expr], expected: DataFrame) raises:
    assert_frame(frame.select_exprs(exprs), expected)
    assert_frame(frame.lazy().select_exprs(exprs).collect(), expected)


def test_column_shorthands_match_col_aggregates() raises:
    var frame = _frame()
    # Polars: pl.sum("a", "b") -> a=3, b=9.0; pl.median("a") -> 1.5.
    var expected = DataFrame(
        [
            Series("a", Column[Int64]([3])),
            Series("b", Column[Float64]([9.0])),
        ]
    )
    _both(frame, [col_sum("a", "b")], expected)
    _both(frame, [col_sum(["a", "b"])], expected)
    for pair in [
        (col_mean("a", "b"), col(["a", "b"]).mean()),
        (col_min("a", "b"), col(["a", "b"]).min()),
        (col_max("a", "b"), col(["a", "b"]).max()),
        (col_median("a", "b"), col(["a", "b"]).median()),
        (col_median("a"), col("a").median()),
    ]:
        _both(frame, [pair[0].copy()], frame.select_exprs([pair[1].copy()]))
    assert_equal(
        frame.select_exprs([col_median("a")]).column("a").get(0).float64(), 1.5
    )


def test_any_value_is_one_value_of_the_group() raises:
    var frame = _frame()
    var expected = DataFrame(
        [
            Series("a", Column[Int64]([1])),
            Series("s", Column[String](["x"])),
        ]
    )
    _both(
        frame,
        [col("a").any_value(), col("s").any_value(ignore_nulls=True)],
        expected,
    )
    var nulls_first = frame.reverse()
    var skipped = nulls_first.select_exprs(
        [col("a").any_value(ignore_nulls=True)]
    )
    assert_equal(skipped.column("a").get(0).int64(), 2)
    assert_true(
        nulls_first.select_exprs([col("a").any_value()])
        .column("a")
        .get(0)
        .is_null()
    )
    var grouped = DataFrame(
        [
            Series("k", Column[Int64]([1, 1, 2])),
            Series("v", Column[Int64]([0, 7, 9], [False, True, True])),
        ]
    )
    var want = DataFrame(
        [
            Series("k", Column[Int64]([1, 2])),
            Series("v", Column[Int64]([7, 9])),
        ]
    )
    var aggs: List[Expr] = [col("v").any_value(ignore_nulls=True)]
    assert_frame(grouped.group_by("k").agg(aggs).sort("k"), want)
    assert_frame(
        grouped.lazy().group_by("k").agg(aggs).sort("k").collect(), want
    )


def _double(e: Expr) raises -> Expr:
    return (e * lit(2)).alias("twice")


def _height(frame: DataFrame) raises -> Int:
    return frame.height()


def _width(plan: LazyFrame) raises -> Int:
    return len(plan.columns())


def test_pipe_on_expr_frame_and_lazy_frame() raises:
    var frame = _frame()
    _both(
        frame,
        [col("b").pipe(_double)],
        frame.select_exprs([(col("b") * lit(2)).alias("twice")]),
    )
    assert_equal(frame.pipe(_height), 3)
    assert_equal(frame.lazy().pipe(_width), 3)


def test_schema_names_clone_and_lazy() raises:
    var frame = _frame()
    var plan = frame.lazy().with_columns([(col("a") * lit(2)).alias("c")])
    assert_equal(frame.collect_schema(), frame.lazy().collect_schema())
    assert_equal(
        frame.collect_schema(),
        List[String](["a: int64", "b: float64", "s: string"]),
    )
    assert_equal(plan.columns(), List[String](["a", "b", "s", "c"]))
    var fields = plan.schema()
    assert_equal(len(fields), 4)
    assert_equal(fields[3].name, "c")
    assert_true(fields[3].dtype == DataType.INT64)
    assert_equal(plan.lazy().collect_schema(), plan.collect_schema())
    assert_frame(plan.lazy().collect(), plan.collect())
    assert_frame(frame.clone(), frame)
    # A schema is computed without reading rows: an error a row would
    # raise does not happen.
    assert_equal(
        frame.lazy().select_exprs([col("s").cast("int64")]).columns(),
        List[String](["s"]),
    )


def test_dt_to_string_and_total_units() raises:
    var durations = DataFrame(
        [
            Series("d", Column[Int64]([1500, 0, -3], [True, False, True])).cast(
                DataType.duration("ms")
            )
        ]
    )
    # Polars: 1500 ms -> 1_500_000 us, 1_500_000_000 ns.
    var expected = DataFrame(
        [
            Series(
                "us",
                Column[Int64]([1_500_000, 0, -3000], [True, False, True]),
            ),
            Series(
                "ns",
                Column[Int64](
                    [1_500_000_000, 0, -3_000_000], [True, False, True]
                ),
            ),
        ]
    )
    _both(
        durations,
        [
            col("d").dt().total_microseconds().alias("us"),
            col("d").dt().total_nanoseconds().alias("ns"),
        ],
        expected,
    )
    var d = durations.column("d")
    assert_frame(
        DataFrame(
            [
                d.dt().total_microseconds().rename("us"),
                d.dt().total_nanoseconds().rename("ns"),
            ]
        ),
        expected,
    )
    # 2024-01-02 03:04:05 in microseconds.
    var times = DataFrame(
        [
            Series("t", Column[Int64]([1704164645000000])).cast(
                DataType.datetime("us")
            )
        ]
    )
    var text = DataFrame([Series("t", Column[String](["2024/01/02 03"]))])
    _both(times, [col("t").dt().to_string("%Y/%m/%d %H")], text)
    _both(times, [col("t").dt().strftime("%Y/%m/%d %H")], text)
    assert_frame(
        DataFrame([times.column("t").dt().to_string("%Y/%m/%d %H")]), text
    )


def test_cat_get_categories_lists_present_labels() raises:
    var labels = DataFrame(
        [
            Series(
                "c",
                Column[String](["b", "a", "", "b"], [True, True, False, True]),
            ).cast("categorical")
        ]
    )
    # Narwhals: unique().drop_nulls().cast(String); Polars gives b, a.
    var expected = DataFrame([Series("c", Column[String](["b", "a"]))])
    _both(labels, [col("c").cat().get_categories()], expected)
    assert_frame(
        DataFrame([labels.column("c").cat().get_categories()]), expected
    )


def test_format_fills_placeholders_in_order() raises:
    var frame = DataFrame(
        [
            Series("a", Column[String](["x", ""], [True, False])),
            Series("b", Column[Int64]([1, 2])),
        ]
    )
    # Polars: pl.format("foo_{}_bar_{}", "a", "b") -> "foo_x_bar_1", null.
    var expected = DataFrame(
        [Series("a", Column[String](["foo_x_bar_1", ""], [True, False]))]
    )
    _both(frame, [format("foo_{}_bar_{}", col("a"), col("b"))], expected)
    _both(frame, [format("foo_{}_bar_{}", [col("a"), col("b")])], expected)
    with assert_raises(contains="placeholders"):
        _ = format("{} and {}", col("a"))


def test_new_series_and_dict_constructors_invert_exports() raises:
    var frame = _frame()
    assert_frame(from_dict(frame.to_dict()), frame)
    assert_frame(DataFrame.from_dict(frame.to_dict()), frame)
    assert_frame(from_dicts(frame.to_dicts()), frame)
    assert_frame(DataFrame.from_dicts(frame.to_dicts()), frame)
    # Every column type a row can hold round-trips, nulls included.
    var temporal = DataFrame(
        [
            Series("d", Column[Int64]([5, 0], [True, False])).cast(
                DataType.duration("ms")
            ),
            Series("t", Column[Int64]([1, 2])).cast(DataType.datetime("us")),
        ]
    )
    assert_frame(from_dicts(temporal.to_dicts()), temporal)
    var texts = Series(
        "s", Column[String](["1.25", "-3.50", ""], [True, True, False])
    )
    var mixed = DataFrame(
        [
            texts.cast("decimal[10,2]"),
            texts.rename("c").cast("categorical"),
        ]
    )
    # A categorical value reads back as its label, so without a schema the
    # column is String (as in Polars); the schema restores the dtype.
    assert_equal(
        from_dicts(mixed.to_dicts()).collect_schema(),
        List[String](["s: decimal[10,2]", "c: string"]),
    )
    var restore: List[Field] = [
        Field("s", DataType.parse("decimal[10,2]")),
        Field("c", DataType.parse("categorical")),
    ]
    var mixed_rows = from_dicts(mixed.to_dicts(), Optional(restore^))
    assert_equal(mixed_rows.collect_schema(), mixed.collect_schema())
    assert_frame(mixed_rows, mixed)
    var lists = DataFrame(
        [Series("i", Column[Int64]([1, 2, 3])).implode().rename("l")]
    )
    assert_frame(from_dicts(lists.to_dicts()), lists)
    # Polars from_dicts: names in first-seen order, missing keys null, an
    # integer column with a float value widens to Float64.
    var rows = List[Dict[String, AnyValue]]()
    var r0 = Dict[String, AnyValue]()
    r0["a"] = AnyValue(Int64(1))
    r0["b"] = AnyValue(String("x"))
    var r1 = Dict[String, AnyValue]()
    r1["a"] = AnyValue(Float64(2.5))
    var r2 = Dict[String, AnyValue]()
    r2["b"] = AnyValue(String("y"))
    r2["c"] = AnyValue(True)
    rows.append(r0^)
    rows.append(r1^)
    rows.append(r2^)
    var expected = DataFrame(
        [
            Series("a", Column[Float64]([1.0, 2.5, 0.0], [True, True, False])),
            Series("b", Column[String](["x", "", "y"], [True, False, True])),
            Series(
                "c", Column[Bool]([False, False, True], [False, False, True])
            ),
        ]
    )
    assert_frame(from_dicts(rows), expected)
    var schema: List[Field] = [
        Field("c", DataType.BOOL),
        Field("b", DataType.STRING),
        Field("a", DataType.FLOAT32),
    ]
    var typed = from_dicts(rows, Optional(schema^))
    assert_equal(typed.columns(), List[String](["c", "b", "a"]))
    assert_true(typed.column("a").dtype() == DataType.FLOAT32)
    var wide: List[Field] = [
        Field("a", DataType.FLOAT64),
        Field("b", DataType.FLOAT64),
        Field("s", DataType.STRING),
    ]
    var cast = from_dict(frame.to_dict(), Optional(wide^))
    assert_true(cast.column("a").dtype() == DataType.FLOAT64)
    with assert_raises(contains="not in the schema"):
        var narrow: List[Field] = [Field("a", DataType.FLOAT64)]
        _ = from_dicts(rows, Optional(narrow^))
    # new_series: typed lists, or values of any dtype with an optional cast.
    var ints: List[Int64] = [1, 2]
    assert_frame(
        DataFrame([new_series("x", ints^)]),
        DataFrame([Series("x", Column[Int64]([1, 2]))]),
    )
    var values: List[AnyValue] = [
        AnyValue(Int64(1)),
        AnyValue.null(DataType.INT64),
        AnyValue(Int64(3)),
    ]
    assert_frame(
        DataFrame([new_series("x", values, DataType.FLOAT64)]),
        DataFrame(
            [Series("x", Column[Float64]([1.0, 0.0, 3.0], [True, False, True]))]
        ),
    )
    assert_frame(
        DataFrame([new_series("x", values)]),
        DataFrame([Series("x", Column[Int64]([1, 0, 3], [True, False, True]))]),
    )


def _path(name: String) raises -> String:
    var root = getenv("COVERAGE_TEST_TMP") + "/narwhals-names"
    if not exists(root):
        mkdir(root)
    return root + "/" + name


def test_write_csv_and_parquet_methods() raises:
    var frame = _frame()
    assert_equal(frame.write_csv(), "a,b,s\n1,1.0,x\n2,3.0,\n,5.0,y\n")
    assert_equal(frame.write_csv(separator=";").split("\n")[0], "a;b;s")
    var path = _path("frame.csv")
    frame.write_csv(path)
    assert_frame(read_csv(path), frame)
    var parquet = _path("frame.parquet")
    frame.write_parquet(parquet)
    assert_frame(read_parquet(parquet), frame)
