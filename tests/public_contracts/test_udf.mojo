"""Mojo functions inside expressions: map_batches on whole columns and
groups, map_elements per value, the same eager and lazy, with filters and
slices kept on their own side of the call."""
# contract-group: expr.udf
from std.memory import bitcast
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    lit,
    Schema,
)
from dataframe.row_expressions import len as row_len
from tests.support.group_strategy_reference import (
    ScopedEnvironment,
    StrategyTrace,
)


def _double(values: Series) raises -> Series:
    return values.apply(col(values.name()) * 2)


def _running(values: Series) raises -> Series:
    return values.apply(col(values.name()).cum_sum())


def _total(values: Series) raises -> Series:
    return values.apply(col(values.name()).sum())


def _first_two(values: Series) raises -> Series:
    return values.apply(col(values.name()).head(2))


def _as_text(values: Series) raises -> Series:
    return values.cast(DataType.STRING)


def _name_length(values: Series) raises -> Series:
    """The input's name length on every row: shows the name it sees."""
    var n = Int64(values.name().byte_length())
    return values.apply(lit(n) + col(values.name()) * 0)


def _never(values: Series) raises -> Series:
    raise Error("called")


def _never_element(x: Int64) raises -> Int64:
    raise Error("called")


def _times_ten(x: Int64) -> Int64:
    return x * 10


def _half(x: Float64) -> Float64:
    return x / 2


def _shout(text: String) -> String:
    return text.upper() + "!"


def _is_big(x: Int64) -> Bool:
    return x > 3


def _null_as_minus_one(x: Optional[Int64]) -> Int64:
    return x.value() if x else -1


def _drop_three(x: Int64) -> Optional[Int64]:
    if x == 3:
        return None
    return x


def _fails_on_four(x: Int64) raises -> Int64:
    if x == 4:
        raise Error("four is not allowed")
    return x


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 2, 2, 2])),
            Series(
                "x",
                Column[Int64]([1, 0, 3, 4, 5], [True, False, True, True, True]),
            ),
            Series("s", Column[String](["a", "b", "c", "d", "e"])),
        ]
    )


def _select(
    frame: DataFrame, exprs: List[Expr], lazy: Bool
) raises -> DataFrame:
    if lazy:
        return frame.lazy().select_exprs(exprs).collect()
    return frame.select_exprs(exprs)


# A null in `_ints` and `_check`.
comptime N = Int64.min


def _ints(frame: DataFrame, name: String) raises -> List[Int64]:
    var out = List[Int64]()
    var column = frame.column(name)
    for i in range(len(column)):
        var value = column.get(i)
        out.append(N if value.is_null() else value.int64())
    return out^


def _check(got: List[Int64], want: List[Int64]) raises:
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_equal(got[i], want[i], "row " + String(i))


def test_map_batches_whole_column() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _select(
            frame,
            [
                col("x").map_batches(_double, DataType.INT64).alias("d"),
                col("x").map_batches(_running, DataType.INT64).alias("r"),
                col("g"),
            ],
            lazy,
        )
        _check(_ints(out, "d"), [2, N, 6, 8, 10])
        _check(_ints(out, "r"), [1, N, 4, 8, 13])
        var total = _select(
            frame,
            [col("x").map_batches(_total, DataType.INT64, returns_scalar=True)],
            lazy,
        )
        assert_equal(total.height(), 1)
        assert_equal(total.item(0, "x").int64(), 13)
        # The result may be shorter than the input when selected alone.
        var short = _select(
            frame, [col("x").map_batches(_first_two, DataType.INT64)], lazy
        )
        _check(_ints(short, "x"), [1, N])


def test_map_batches_sees_input_name() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _select(
            frame,
            [
                col("x")
                .map_batches(_name_length, DataType.INT64)
                .alias("longer_name"),
                col("g")
                .alias("abc")
                .map_batches(_name_length, DataType.INT64)
                .alias("y"),
            ],
            lazy,
        )
        assert_equal(out.item(0, "longer_name").int64(), 1)
        assert_equal(out.item(0, "y").int64(), 3)


def test_map_batches_return_dtype_checked() raises:
    var frame = _frame()
    for lazy in [False, True]:
        # The schema comes from return_dtype; the function is not called.
        var schema = (
            frame.lazy()
            .select(col("x").map_batches(_as_text, DataType.STRING))
            .collect_schema()
        )
        assert_equal(schema, Schema({"x": "string"}))
        var unused = (
            frame.lazy()
            .select_exprs(
                [
                    col("x").map_batches(_never, DataType.FLOAT64),
                    col("g")
                    .map_batches(_never, DataType.BOOL, returns_scalar=True)
                    .alias("b"),
                    col("x").map_elements(_never_element).sum().alias("e"),
                ]
            )
            .collect_schema()
        )
        assert_equal(
            unused, Schema({"x": "float64", "b": "bool", "e": "int64"})
        )
        with assert_raises(contains="return_dtype is int64"):
            _ = _select(
                frame, [col("x").map_batches(_as_text, DataType.INT64)], lazy
            )
        with assert_raises(contains="returns_scalar"):
            _ = _select(
                frame,
                [
                    col("x").map_batches(
                        _double, DataType.INT64, returns_scalar=True
                    )
                ],
                lazy,
            )
        with assert_raises(contains="is_elementwise"):
            _ = _select(
                frame,
                [
                    col("x").map_batches(
                        _first_two, DataType.INT64, is_elementwise=True
                    )
                ],
                lazy,
            )


def test_map_batches_per_group() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var exprs: List[Expr] = [
            col("x").map_batches(_running, DataType.INT64).alias("r"),
            col("x")
            .map_batches(_total, DataType.INT64, returns_scalar=True)
            .alias("t"),
            col("x")
            .map_batches(_double, DataType.INT64, is_elementwise=True)
            .alias("e"),
        ]
        var out = (
            frame.lazy()
            .group_by(["g"], maintain_order=True)
            .agg(exprs)
            .collect() if lazy else frame.group_by(["g"], maintain_order=True)
            .agg(exprs)
        )
        assert_equal(out.height(), 2)
        _check(_ints(out, "t"), [1, 12])
        var r = out.column("r")
        assert_equal(r.dtype(), DataType.list(DataType.INT64))
        assert_equal(String(r.get(1)), "[3, 7, 12]")
        assert_equal(String(out.column("e").get(0)), "[2, null]")
        var windows = _select(
            frame,
            [
                col("x").map_batches(_running, DataType.INT64).over("g"),
                col("x")
                .map_batches(_total, DataType.INT64, returns_scalar=True)
                .over("g")
                .alias("t"),
            ],
            lazy,
        )
        _check(_ints(windows, "x"), [1, N, 3, 7, 12])
        _check(_ints(windows, "t"), [1, 1, 12, 12, 12])


def test_map_batches_filters_stay_put() raises:
    var frame = _frame()
    var running = col("x").map_batches(_running, DataType.INT64)
    # A filter before the call narrows what it sees.
    var before = (
        frame.lazy().filter(col("g") == 2).select(running.copy()).collect()
    )
    _check(_ints(before, "x"), [3, 7, 12])
    # A filter after it does not move below it.
    var after = (
        frame.lazy()
        .select_exprs([running.copy(), col("g")])
        .filter(col("g") == 2)
        .collect()
    )
    _check(_ints(after, "x"), [4, 8, 13])
    var tail = (
        frame.lazy()
        .with_columns([running.copy().alias("r")])
        .tail(2)
        .select(col("r"))
        .collect()
    )
    _check(_ints(tail, "r"), [8, 13])
    var eager = frame.with_columns([running.copy().alias("r")]).filter(
        col("g") == 2
    )
    _check(_ints(eager, "r"), [4, 8, 13])


def test_map_elements_types_and_nulls() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _select(
            frame,
            [
                col("x").map_elements(_times_ten).alias("ten"),
                col("x").map_elements(_half).alias("half"),
                col("s").map_elements(_shout).alias("loud"),
                col("x").map_elements(_is_big).alias("big"),
                col("x")
                .map_elements(_null_as_minus_one, skip_nulls=False)
                .alias("seen"),
                col("x").map_elements(_drop_three).alias("drop"),
                col("x")
                .map_elements(_times_ten, DataType.FLOAT64)
                .alias("as_float"),
            ],
            lazy,
        )
        _check(_ints(out, "ten"), [10, N, 30, 40, 50])
        assert_equal(out.column("half").dtype(), DataType.FLOAT64)
        assert_equal(out.item(2, "half").float64(), 1.5)
        assert_true(out.item(1, "half").is_null())
        assert_equal(out.item(4, "loud").string(), "E!")
        assert_equal(out.column("big").dtype(), DataType.BOOL)
        assert_true(out.item(3, "big").bool())
        assert_true(not out.item(2, "big").bool())
        _check(_ints(out, "seen"), [1, -1, 3, 4, 5])
        _check(_ints(out, "drop"), [1, N, N, 4, 5])
        assert_equal(out.column("as_float").dtype(), DataType.FLOAT64)
        assert_equal(out.item(4, "as_float").float64(), 50.0)


def test_map_elements_converts_input() raises:
    var frame = DataFrame(
        [
            Series("i", Column[Int32]([1, 2, 3])),
            Series("f", Column[Float32]([1.0, 2.0, 3.0])),
        ]
    )
    for lazy in [False, True]:
        var out = _select(
            frame,
            [
                col("i").map_elements(_times_ten),
                col("f").map_elements(_half),
            ],
            lazy,
        )
        _check(_ints(out, "i"), [10, 20, 30])
        assert_equal(out.item(2, "f").float64(), 1.5)
        with assert_raises(contains="takes int64 values, but the input is"):
            _ = _select(
                frame.with_columns([col("i").cast(DataType.STRING)]),
                [col("i").map_elements(_times_ten)],
                lazy,
            )
        with assert_raises(contains="needs a function that takes an Optional"):
            _ = _select(
                frame,
                [col("i").map_elements(_times_ten, skip_nulls=False)],
                lazy,
            )
        with assert_raises(contains="four is not allowed"):
            _ = _select(_frame(), [col("x").map_elements(_fails_on_four)], lazy)


def test_map_elements_per_group() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var exprs: List[Expr] = [
            col("x").map_elements(_times_ten).alias("ten"),
            col("x").map_elements(_times_ten).sum().alias("total"),
        ]
        var out = (
            frame.lazy()
            .group_by(["g"], maintain_order=True)
            .agg(exprs)
            .collect() if lazy else frame.group_by(["g"], maintain_order=True)
            .agg(exprs)
        )
        assert_equal(String(out.column("ten").get(1)), "[30, 40, 50]")
        _check(_ints(out, "total"), [10, 120])
        var windows = _select(
            frame,
            [
                col("x").map_elements(_times_ten).cum_sum().over("g"),
            ],
            lazy,
        )
        _check(_ints(windows, "x"), [10, N, 30, 70, 120])


def test_series_map_elements() raises:
    var values = Series("v", Column[Int64]([1, 2, 3], [True, False, True]))
    var out = values.map_elements(_times_ten)
    assert_equal(out.name(), "v")
    assert_equal(out.get(2).int64(), 30)
    assert_true(out.get(1).is_null())


def _grouped(
    frame: DataFrame, exprs: List[Expr], lazy: Bool
) raises -> Tuple[DataFrame, Bool]:
    """The aggregation by "g" in first-row order, and whether its states
    were the aggregate table's (no row lists per group)."""
    var enabled = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var observed = StrategyTrace()
    var out: DataFrame
    if lazy:
        out = (
            frame.lazy()
            .group_by(["g"], maintain_order=True)
            .agg(exprs)
            .collect()
        )
    else:
        out = frame.group_by(["g"], maintain_order=True).agg(exprs)
    var paths = observed.text()
    _ = observed^
    _ = enabled^
    return (
        out^,
        "dataframe-path: pipeline.group_table\n" in paths
        and "dataframe-path: group_by.row_lists\n" not in paths,
    )


def test_grouped_calls_reduce_in_the_aggregate_table() raises:
    var frame = _frame()
    var ten = col("x").map_elements(_times_ten)
    for lazy in [False, True]:
        var result = _grouped(
            frame,
            [
                ten.copy().sum().alias("sum"),
                ten.copy().max().alias("max"),
                ten.copy().count().alias("count"),
                col("x").min().alias("plain"),
                (ten.copy() + col("x")).sum().alias("inside"),
                (ten.copy().sum() + row_len()).alias("outside"),
                (col("x") + 1)
                .map_elements(_times_ten)
                .map_batches(_double, DataType.INT64, is_elementwise=True)
                .sum()
                .alias("nested"),
                ten.copy().filter(col("x") > 3).sum().alias("filtered"),
                col("x")
                .filter(col("x").map_elements(_is_big))
                .sum()
                .alias("by_call"),
                col("x").map_elements(_drop_three).drop_nulls().first(),
            ],
            lazy,
        )
        ref out = result[0]
        assert_true(result[1], "the aggregate table was not used")
        _check(_ints(out, "g"), [1, 2])
        _check(_ints(out, "sum"), [10, 120])
        _check(_ints(out, "max"), [10, 50])
        _check(_ints(out, "count"), [1, 3])
        _check(_ints(out, "plain"), [1, 3])
        _check(_ints(out, "inside"), [11, 132])
        _check(_ints(out, "outside"), [12, 123])
        _check(_ints(out, "nested"), [40, 300])
        _check(_ints(out, "filtered"), [0, 90])
        _check(_ints(out, "by_call"), [0, 9])
        _check(_ints(out, "x"), [1, 4])


def test_grouped_calls_keep_their_rows() raises:
    var frame = _frame()
    var fails = col("x").map_elements(_fails_on_four)
    for lazy in [False, True]:
        # A filter before the call hides the row; one after it does not.
        var hidden = _grouped(
            frame,
            [col("x").filter(col("x") != 4).map_elements(_fails_on_four).sum()],
            lazy,
        )
        _check(_ints(hidden[0], "x"), [1, 8])
        with assert_raises(contains="four is not allowed"):
            _ = _grouped(
                frame, [fails.copy().filter(col("x") != 4).sum()], lazy
            )
        # An aggregation that does not bind raises before any call.
        with assert_raises(contains="Duplicate expression output name"):
            _ = _grouped(frame, [fails.copy().sum(), col("x").max()], lazy)
        # A function that may change the length is called once per group.
        var groups = _grouped(
            frame,
            [
                col("x").map_batches(_first_two, DataType.INT64).sum(),
                col("x").map_elements(_times_ten).sum().alias("ten"),
            ],
            lazy,
        )
        assert_true(not groups[1])
        _check(_ints(groups[0], "x"), [1, 7])
        _check(_ints(groups[0], "ten"), [10, 120])
    var grouped = frame.lazy().group_by("g").agg(fails.copy().sum())
    # Neither a filter on the groups nor a join above moves below the call.
    var first = DataFrame([Series("g", Column[Int64]([1]))])
    with assert_raises(contains="four is not allowed"):
        _ = grouped.filter(col("g") == 1).collect()
    with assert_raises(contains="four is not allowed"):
        _ = grouped.join(first.lazy(), ["g"]).collect()
    var below = (
        frame.lazy()
        .filter(col("x") != 4)
        .group_by(["g"], maintain_order=True)
        .agg(fails.copy().sum())
        .collect()
    )
    _check(_ints(below, "x"), [1, 8])


def _check_grouped_call_nan_key[
    D: DType, U: DType
](first: Scalar[U], later: Scalar[U], canonical: Scalar[U]) raises:
    var keys = Column[Scalar[D]]([bitcast[D](first), 1, bitcast[D](later)])
    var frame = DataFrame(
        [Series("g", keys^), Series("x", Column[Int64]([1, 2, 4]))]
    )
    for lazy in [False, True]:
        var result = _grouped(
            frame, [col("x").map_elements(_times_ten).sum()], lazy
        )
        assert_true(result[1], "the aggregate table was not used")
        assert_equal(result[0].columns(), ["g", "x"])
        var grouped_keys = result[0].column("g").numeric[D]()
        assert_equal(bitcast[U](grouped_keys._get(0)), canonical)
        assert_equal(grouped_keys._get(1), Scalar[D](1))
        _check(_ints(result[0], "x"), [50, 20])


def test_grouped_calls_show_a_float_key_as_its_first_row() raises:
    var frame = DataFrame(
        [
            Series("g", Column[Float64]([-0.0, 0.0, 1.5])),
            Series("x", Column[Int64]([1, 2, 3])),
        ]
    )
    for lazy in [False, True]:
        var result = _grouped(
            frame, [col("x").map_elements(_times_ten).sum()], lazy
        )
        assert_true(result[1], "the aggregate table was not used")
        assert_equal(result[0].columns(), ["g", "x"])
        assert_equal(String(result[0].item(0, "g").float64()), "-0.0")
        _check(_ints(result[0], "x"), [30, 30])
    # A signaling NaN and a later quiet NaN with a different sign and payload
    # produce one canonical group key at the source width.
    _check_grouped_call_nan_key[DType.float16, DType.uint16](
        0x7C03, 0xFE12, 0x7E00
    )
    _check_grouped_call_nan_key[DType.float32, DType.uint32](
        0x7F800123, 0xFFC00009, 0x7FC00000
    )
    _check_grouped_call_nan_key[DType.float64, DType.uint64](
        0x7FF0000000000123, 0xFFF8000000000009, 0x7FF8000000000000
    )
