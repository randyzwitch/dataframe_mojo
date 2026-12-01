"""Transposition: cells, names, headers, type rules and errors."""
# contract-group: table.sets_reshape
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series
from dataframe.storage.string import StringColumn
from tests.support.coverage_generators import chunk_layout


def numbers() raises -> DataFrame:
    return DataFrame(
        [
            Series("a", Column[Int64]([1, 2, 3])),
            Series("b", Column[Int64]([4, 0, 6], [True, False, True])),
        ]
    )


def test_transpose_cells_and_default_names() raises:
    for layout in range(2):
        var frame = chunk_layout(numbers()) if layout == 1 else numbers()
        var actual = frame.transpose()
        assert_equal(actual.columns(), ["column_0", "column_1", "column_2"])
        assert_equal(actual.height(), 2)
        for r in range(3):
            var column = actual.column("column_" + String(r))
            assert_equal(column.dtype(), DataType.INT64)
            assert_equal(column.get(0), frame.item(r, "a"))
            assert_equal(column.get(1), frame.item(r, "b"))
        assert_true(actual.item(1, "column_1").is_null())
        var round_trip = actual.transpose(["a", "b"])
        assert_equal(round_trip.columns(), ["a", "b"])
        for r in range(3):
            assert_equal(round_trip.item(r, "a"), frame.item(r, "a"))
            assert_equal(round_trip.item(r, "b"), frame.item(r, "b"))


def test_transpose_header_and_names() raises:
    var frame = numbers()
    var headed = frame.transpose(include_header=True)
    assert_equal(
        headed.columns(), ["column", "column_0", "column_1", "column_2"]
    )
    assert_equal(headed.column("column").dtype(), DataType.STRING)
    assert_equal(headed.item(0, "column").string(), "a")
    assert_equal(headed.item(1, "column").string(), "b")
    var named = frame.transpose(
        ["x", "y", "z"], include_header=True, header_name="h"
    )
    assert_equal(named.columns(), ["h", "x", "y", "z"])
    assert_equal(named.item(1, "z").int64(), 6)
    var keyed = DataFrame(
        [
            Series("name", StringColumn(["x", "y"])),
            Series("a", Column[Int64]([1, 2])),
        ]
    )
    var by_column = keyed.transpose(column_names="name", include_header=True)
    assert_equal(by_column.columns(), ["column", "x", "y"])
    assert_equal(by_column.height(), 1)
    assert_equal(by_column.item(0, "column").string(), "a")
    assert_equal(by_column.item(0, "y").int64(), 2)
    with assert_raises(contains="column_names has 1 names for 3 rows"):
        _ = frame.transpose(["x"])
    with assert_raises(contains="header_name"):
        _ = frame.transpose(["column", "y", "z"], include_header=True)
    with assert_raises(contains="must be String"):
        _ = keyed.transpose(column_names="a")
    var null_names = DataFrame(
        [
            Series("name", StringColumn(["x", ""], [True, False])),
            Series("a", Column[Int64]([1, 2])),
        ]
    )
    with assert_raises(contains="holds nulls"):
        _ = null_names.transpose(column_names="name")


def test_transpose_types() raises:
    # Numeric types meet in the type that holds both.
    var mixed = DataFrame(
        [
            Series("i", Column[Int32]([1, 2])),
            Series("f", Column[Float64]([1.5, 2.5])),
        ]
    ).transpose()
    assert_equal(mixed.column("column_0").dtype(), DataType.FLOAT64)
    assert_equal(mixed.item(0, "column_0").float64(), 1.0)
    assert_equal(mixed.item(1, "column_1").float64(), 2.5)
    var widths = DataFrame(
        [
            Series("i", Column[Int32]([7])),
            Series("u", Column[UInt8]([200])),
        ]
    ).transpose()
    assert_equal(widths.column("column_0").dtype(), DataType.INT32)
    assert_equal(widths.item(1, "column_0").int32(), 200)
    # Strings, booleans and nulls take the gathered route.
    var texts = DataFrame(
        [
            Series("a", StringColumn(["p", ""], [True, False])),
            Series("b", StringColumn(["q", "r"])),
        ]
    ).transpose()
    assert_equal(texts.column("column_1").dtype(), DataType.STRING)
    assert_equal(texts.item(0, "column_0").string(), "p")
    assert_true(texts.item(0, "column_1").is_null())
    assert_equal(texts.item(1, "column_1").string(), "r")
    var flags = DataFrame(
        [
            Series("a", Column[Bool]([True, False])),
            Series("b", Column[Bool]([False, True], [True, False])),
        ]
    ).transpose()
    assert_equal(flags.item(0, "column_0").bool(), True)
    assert_equal(flags.item(1, "column_0").bool(), False)
    assert_true(flags.item(1, "column_1").is_null())
    with assert_raises(contains="one type"):
        _ = DataFrame(
            [
                Series("a", Column[Int64]([1])),
                Series("b", StringColumn(["s"])),
            ]
        ).transpose()
    with assert_raises(contains="one type"):
        _ = DataFrame(
            [
                Series("a", Column[Int64]([1])),
                Series("b", Column[Bool]([True])),
            ]
        ).transpose()


def test_transpose_shapes() raises:
    var none = DataFrame(List[Series]()).transpose()
    assert_equal(none.width(), 0)
    assert_equal(none.height(), 0)
    var no_rows = DataFrame(
        [Series("a", Column[Int64](List[Int64]()))]
    ).transpose(include_header=True)
    assert_equal(no_rows.columns(), ["column"])
    assert_equal(no_rows.height(), 1)
    # Many rows: several tasks, every cell in place.
    var n = 6000
    var a = List[Int64](capacity=n)
    var b = List[Int64](capacity=n)
    var labels = List[String](capacity=n)
    for i in range(n):
        a.append(Int64(i))
        b.append(Int64(3 * i + 1))
        labels.append("s" + String(i))
    var tall = DataFrame(
        [
            Series("a", Column[Int64](a^)),
            Series("b", Column[Int64](b^)),
            Series("t", StringColumn(labels)).cast(
                DataType.INT64, strict=False
            ),
        ]
    )
    var wide = tall.transpose()
    assert_equal(wide.width(), n)
    assert_equal(wide.height(), 3)
    for r in range(0, n, 97):
        var column = wide.column("column_" + String(r))
        assert_equal(column.get(0).int64(), Int64(r))
        assert_equal(column.get(1).int64(), Int64(3 * r + 1))
        assert_true(column.get(2).is_null())
    var text = DataFrame(
        [Series("t", StringColumn(labels)), Series("u", StringColumn(labels))]
    ).transpose()
    assert_equal(text.width(), n)
    for r in range(0, n, 97):
        assert_equal(text.item(1, "column_" + String(r)).string(), labels[r])


def test_transpose_wide_names_and_nulls() raises:
    # A null in some rows only: just those output columns hold one.
    var n = 300
    var a = List[Int64](capacity=n)
    var valid = List[Bool](capacity=n)
    var names = List[String](capacity=n)
    for i in range(n):
        a.append(Int64(i))
        valid.append(i % 7 != 0)
        names.append("r" + String(i))
    var tall = DataFrame(
        [
            Series("a", Column[Int64](a.copy())),
            Series("b", Column[Int64](a^, valid)),
        ]
    )
    var wide = tall.transpose(names)
    assert_equal(wide.width(), n)
    for r in range(n):
        var column = wide.column("r" + String(r))
        assert_equal(column.null_count(), 1 if r % 7 == 0 else 0)
        assert_equal(column.get(0).int64(), Int64(r))
        assert_equal(column.get(1).is_null(), r % 7 == 0)
    # Repeated names among many columns are found wherever they sit.
    names[n - 1] = names[n // 2]
    with assert_raises(contains="Duplicate column name: r150"):
        _ = tall.transpose(names)
    var columns = List[Series]()
    for i in range(100):
        columns.append(Series("c" + String(i), Column[Int64]([1])))
    columns.append(Series("c3", Column[Int64]([1])))
    with assert_raises(contains="Duplicate column name: c3"):
        _ = DataFrame(columns^)
