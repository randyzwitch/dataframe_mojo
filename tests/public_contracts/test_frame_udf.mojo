"""Mojo functions over whole frames: LazyFrame.map_batches, map_groups on
eager and lazy groupings, and DataFrame.map_rows."""
# contract-group: expr.udf
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    AnyValue,
    Column,
    DataFrame,
    DataType,
    Field,
    RowView,
    Schema,
    Series,
    col,
    lit,
)


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("g", Column[Int64]([2, 1, 2, 1, 2])),
            Series("x", Column[Int64]([1, 2, 3, 4, 5])),
        ]
    )


def _with_total(frame: DataFrame) raises -> DataFrame:
    """Each row plus its frame's total of x, as a new column."""
    return frame.with_columns([col("x").sum().alias("total")])


def _first_row(frame: DataFrame) raises -> DataFrame:
    return frame.head(1)


def _summary(frame: DataFrame) raises -> DataFrame:
    return frame.select_exprs([col("g").first(), col("x").sum().alias("sum")])


def _wrong(frame: DataFrame) raises -> DataFrame:
    return frame.select_exprs([col("x").cast(DataType.FLOAT64)])


def _never(frame: DataFrame) raises -> DataFrame:
    raise Error("called")


def _row_sum(row: RowView) raises -> AnyValue:
    return AnyValue(row["g"].int64() * 10 + row["x"].int64())


def _row_pair(row: RowView) raises -> List[AnyValue]:
    var x = row["x"].int64()
    return [AnyValue(x * 2), AnyValue(String(x))]


def _ints(frame: DataFrame, name: String) raises -> List[Int64]:
    var out = List[Int64]()
    var column = frame.column(name)
    for i in range(len(column)):
        out.append(column.get(i).int64())
    return out^


def _check(got: List[Int64], want: List[Int64]) raises:
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_equal(got[i], want[i], "row " + String(i))


def test_lazy_map_batches() raises:
    var frame = _frame()
    var schema: List[Field] = [
        Field("g", DataType.INT64),
        Field("x", DataType.INT64),
        Field("total", DataType.INT64),
    ]
    var out = frame.lazy().map_batches(_with_total, schema).collect()
    _check(_ints(out, "total"), [15, 15, 15, 15, 15])
    # A filter before it narrows what it sees; one after it stays after.
    var before = (
        frame.lazy()
        .filter(col("g") == 1)
        .map_batches(_with_total, schema)
        .collect()
    )
    _check(_ints(before, "total"), [6, 6])
    var after = (
        frame.lazy()
        .map_batches(_with_total, schema)
        .filter(col("g") == 1)
        .select(col("total"))
        .collect()
    )
    _check(_ints(after, "total"), [15, 15])
    var sliced = frame.lazy().map_batches(_with_total, schema).head(1).collect()
    _check(_ints(sliced, "total"), [15])
    # The schema comes from the declaration, without a call.
    assert_equal(
        frame.lazy().map_batches(_never, schema).collect_schema(),
        Schema({"g": "int64", "x": "int64", "total": "int64"}),
    )
    # Without a schema, the output is assumed to be the input's.
    var same = frame.lazy().map_batches(_first_row).collect()
    assert_equal(same.height(), 1)
    assert_equal(
        frame.lazy().map_batches(_never).collect_schema(),
        Schema({"g": "int64", "x": "int64"}),
    )
    with assert_raises(contains="but the schema is"):
        _ = frame.lazy().map_batches(_wrong, schema).collect()


def test_map_groups() raises:
    var frame = _frame()
    var schema: List[Field] = [
        Field("g", DataType.INT64),
        Field("sum", DataType.INT64),
    ]
    var eager = frame.group_by(["g"], maintain_order=True).map_groups(_summary)
    _check(_ints(eager, "g"), [2, 1])
    _check(_ints(eager, "sum"), [9, 6])
    var lazy = (
        frame.lazy()
        .group_by(["g"], maintain_order=True)
        .map_groups(_summary, schema)
        .collect()
    )
    _check(_ints(lazy, "g"), [2, 1])
    _check(_ints(lazy, "sum"), [9, 6])
    var heads = frame.group_by(["g"], maintain_order=True).map_groups(
        _first_row
    )
    _check(_ints(heads, "x"), [1, 2])
    var filtered = (
        frame.lazy()
        .filter(col("x") > 1)
        .group_by(["g"], maintain_order=True)
        .map_groups(_summary, schema)
        .collect()
    )
    _check(_ints(filtered, "g"), [1, 2])
    _check(_ints(filtered, "sum"), [6, 8])
    assert_equal(
        frame.lazy()
        .group_by(["g"])
        .map_groups(_never, schema)
        .collect_schema(),
        Schema({"g": "int64", "sum": "int64"}),
    )


def test_map_rows() raises:
    var frame = _frame()
    var one = frame.map_rows(_row_sum, DataType.INT64)
    assert_equal(one.columns(), ["map"])
    _check(_ints(one, "map"), [21, 12, 23, 14, 25])
    var two = frame.map_rows(_row_pair, [DataType.INT64, DataType.STRING])
    assert_equal(two.columns(), ["column_0", "column_1"])
    _check(_ints(two, "column_0"), [2, 4, 6, 8, 10])
    assert_equal(two.item(4, "column_1").string(), "5")
    with assert_raises(contains="return_dtype is float64"):
        _ = frame.map_rows(_row_sum, DataType.FLOAT64)
