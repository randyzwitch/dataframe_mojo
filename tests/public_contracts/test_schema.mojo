"""Ordered schemas and name validation, independently of storage implementation."""
# contract-group: table.schema
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    sum_horizontal,
)
from dataframe.column_names import ColumnNames


def test_schema_names_heights_and_simultaneous_renames() raises:
    var frame = DataFrame(
        [
            Series("", Column[Int64]([1, 2])),
            Series("A", Column[String](["x", "y"])),
            Series("a", Column[Bool]([True, False])),
        ],
        height=2,
    )
    assert_equal(frame.columns(), ["", "A", "a"])
    assert_equal(frame.shape(), (2, 3))
    assert_equal(frame.select(List[String]()).shape(), (2, 0))
    assert_equal(DataFrame(List[Series]()).shape(), (0, 0))
    assert_equal(DataFrame(List[Series](), height=7).shape(), (7, 0))
    var swapped = frame.rename({"A": "a", "a": "A"})
    assert_equal(swapped.columns(), ["", "a", "A"])
    assert_equal(swapped.item(0, "a").string(), "x")
    assert_equal(swapped.item(1, "A").bool(), False)
    assert_equal(frame.drop(["A", "a"]).columns(), [""])
    var invalid_names: List[List[String]] = [["missing"], ["A", "A"]]
    for names in invalid_names:
        with assert_raises():
            _ = frame.drop(names)
    for mapping in [{"missing": "b"}, {"a": "A"}]:
        with assert_raises():
            _ = frame.rename(mapping)
    with assert_raises():
        _ = frame.select(["missing"])
    with assert_raises():
        _ = DataFrame(
            [Series("x", Column[Int64]([1])), Series("x", Column[Int64]([2]))]
        )
    with assert_raises():
        _ = DataFrame(
            [
                Series("x", Column[Int64]([1])),
                Series("y", Column[Int64]([2, 3])),
            ]
        )
    with assert_raises():
        _ = DataFrame([Series("x", Column[Int64]([1]))], height=2)
    with assert_raises():
        _ = DataFrame(List[Series](), height=-2)
    with assert_raises():
        _ = frame.with_column(Series("bad", Column[Int64]([1])))
    var indexed = frame.with_row_index("row", 11)
    assert_equal(indexed.columns(), ["row", "", "A", "a"])
    assert_equal(indexed.item(0, "row").int64(), Int64(11))
    assert_equal(indexed.item(1, "row").int64(), Int64(12))
    with assert_raises():
        _ = frame.with_row_index("A")


def test_all_logical_type_schemas_survive_empty_projection_and_clear() raises:
    var types: List[DataType] = [
        DataType.INT8,
        DataType.INT16,
        DataType.INT32,
        DataType.INT64,
        DataType.UINT8,
        DataType.UINT16,
        DataType.UINT32,
        DataType.UINT64,
        DataType.FLOAT32,
        DataType.FLOAT64,
        DataType.BOOL,
        DataType.STRING,
        DataType.BINARY,
        DataType.DATE,
        DataType.TIME,
        DataType.datetime("ns", "UTC"),
        DataType.datetime("us"),
        DataType.datetime("ms"),
        DataType.duration("ns"),
        DataType.duration("us"),
        DataType.duration("ms"),
        DataType.decimal(9, 2, 32),
        DataType.decimal(18, 4, 64),
        DataType.decimal(38, 8),
        DataType.list(DataType.INT64),
        DataType.list(DataType.list(DataType.STRING)),
        DataType.struct(["x", "y"], [DataType.INT64, DataType.STRING]),
        DataType.geometry(),
    ]
    var columns = List[Series]()
    var names = List[String]()
    for index in range(len(types)):
        names.append("column_" + String(index))
        columns.append(Series.full_null(names[index], types[index], 3))
    columns.append(
        Series("category", Column[String](["z", "a", "z"])).cast(
            DataType.CATEGORICAL
        )
    )
    names.append("category")
    var categorical_type = columns[len(columns) - 1].dtype()
    assert_true(categorical_type.is_categorical())
    assert_equal(String(categorical_type.dictionary()[].get(0)), "z")
    assert_equal(String(categorical_type.dictionary()[].get(1)), "a")
    types.append(categorical_type)
    var frame = DataFrame(columns^)
    assert_equal(frame.columns(), names)
    assert_equal(frame.dtypes(), types)
    var schema = frame.schema()
    for index in range(len(types)):
        assert_equal(schema.names()[index], names[index])
        assert_true(schema[names[index]] == types[index])
        assert_true(frame.column(names[index]).dtype() == types[index])
        assert_true(
            frame.slice(1, 1).column(names[index]).dtype() == types[index]
        )
        assert_true(frame.clear().column(names[index]).dtype() == types[index])
        if index < len(types) - 1:
            for row in range(3):
                assert_true(frame.item(row, names[index]).is_null())
                assert_true(
                    frame.item(row, names[index]).dtype() == types[index]
                )
    assert_equal(frame.select(List[String]()).height(), 3)
    assert_equal(frame.clear().shape(), (0, len(types)))


def test_column_positions_by_name_in_narrow_and_wide_lists() raises:
    # Names shorter and longer than a hashed word, and the empty name.
    for width in [0, 1, 3, 200]:
        var columns = List[Series](capacity=width)
        var names = List[String](capacity=width)
        for c in range(width):
            var name = String("") if c == 2 else "c" + String(c)
            if c % 3 == 1:
                name = "a_longer_column_name_" + String(c)
            names.append(name)
            columns.append(Series(name, Column[Int64]([Int64(c)])))
        var positions = ColumnNames()
        # Asked again and again, the lookups start as scans and end in
        # the table; both give the same answers.
        for _ in range(12):
            for c in range(width):
                assert_equal(positions.find(columns, names[c]), c)
            assert_equal(positions.find(columns, "missing"), -1)
            assert_equal(positions.find(columns, "c"), -1)
            if width < 3:
                assert_equal(positions.find(columns, ""), -1)
        assert_equal(positions.built(), width > 0)
        # A few names of a wide list are found by scanning alone.
        var few = ColumnNames()
        if width > 0:
            assert_equal(few.find(columns, names[width - 1]), width - 1)
            assert_true(not few.built())
    # A list may repeat a name (a frame may not): the first is found, as
    # a scan finds it.
    var repeated: List[Series] = [
        Series("a", Column[Int64]([1])),
        Series("b", Column[Int64]([2])),
        Series("a", Column[Int64]([3])),
    ]
    var positions = ColumnNames()
    for _ in range(20):
        assert_equal(positions.find(repeated, "a"), 0)
        assert_equal(positions.find(repeated, "b"), 1)
    assert_true(positions.built())


def test_wide_frames_select_and_replace_columns_by_name() raises:
    var width = 300
    var columns = List[Series](capacity=width)
    var names = List[String](capacity=width)
    for c in range(width):
        names.append("c" + String(c))
        columns.append(Series(names[c], Column[Int64]([Int64(c), Int64(-c)])))
    var frame = DataFrame(columns^)
    # Many names, in an order of their own.
    var backwards = List[String](capacity=width)
    for c in range(width):
        backwards.append(names[width - 1 - c])
    var selected = frame.select(backwards)
    assert_equal(selected.columns(), backwards)
    assert_equal(selected.item(1, "c7").int64(), -7)
    with assert_raises(contains="Unknown column: nope"):
        _ = frame.select(["c1", "nope"])
    with assert_raises(contains="Unknown column: nope"):
        _ = frame.select(["nope"])
    with assert_raises():
        _ = frame.select(["c1", "c1"])
    # Every other column replaced where it is, and two columns added.
    var exprs = List[Expr]()
    exprs.append((col("c5") * 2).alias("first_new"))
    for c in range(0, width, 2):
        exprs.append((col(names[c]) + 1000).alias(names[c]))
    exprs.append((col("c0") + col("c299")).alias("last_new"))
    var expected = names.copy()
    expected.append("first_new")
    expected.append("last_new")
    for lazy in [False, True]:
        var made = (
            frame.lazy()
            .with_columns(exprs)
            .collect() if lazy else frame.with_columns(exprs)
        )
        assert_equal(made.columns(), expected)
        assert_equal(made.item(0, "c0").int64(), 1000)
        assert_equal(made.item(1, "c298").int64(), 702)
        assert_equal(made.item(1, "c299").int64(), -299)
        assert_equal(made.item(0, "first_new").int64(), 10)
        assert_equal(made.item(0, "last_new").int64(), 299)
    # Reductions beside row values, which the projection spreads over
    # the rows, and bare columns passed through.
    var sums = List[Expr]()
    for c in range(width):
        if c % 3 == 0:
            sums.append(col(names[c]).sum().alias(names[c]))
        elif c % 3 == 1:
            sums.append((col(names[c]) - col(names[c]).max()).alias(names[c]))
        else:
            sums.append(col(names[c]))
    for lazy in [False, True]:
        var made = (
            frame.lazy()
            .with_columns(sums)
            .collect() if lazy else frame.with_columns(sums)
        )
        assert_equal(made.columns(), names)
        assert_equal(made.item(1, "c297").int64(), 0)
        assert_equal(made.item(1, "c298").int64(), -596)
        assert_equal(made.item(1, "c299").int64(), -299)


def test_one_expression_reads_every_column_of_a_wide_frame() raises:
    var width = 300
    var columns = List[Series](capacity=width)
    var cells = List[Expr](capacity=width)
    for c in range(width):
        var name = "c" + String(c)
        columns.append(Series(name, Column[Int64]([Int64(c), Int64(-c)])))
        # Last column first, so each read is far into the list.
        cells.append(col("c" + String(width - 1 - c)))
    var frame = DataFrame(columns^)
    var total = sum_horizontal(cells).alias("total")
    for lazy in [False, True]:
        var made = (
            frame.lazy()
            .with_columns([total.copy()])
            .collect() if lazy else frame.with_columns([total.copy()])
        )
        assert_equal(made.width(), width + 1)
        assert_equal(made.item(0, "total").int64(), 44850)
        assert_equal(made.item(1, "total").int64(), -44850)
    # A name that is not there, met after the reads that are.
    cells.append(col("nope"))
    with assert_raises(contains="nope"):
        _ = frame.with_columns([sum_horizontal(cells).alias("total")])
