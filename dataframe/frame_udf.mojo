"""Mojo functions over whole frames: `LazyFrame.map_batches` and
`GroupBy.map_groups` call a `def(DataFrame) -> DataFrame`, and
`DataFrame.map_rows` a function per row.

A frame function rides in its plan node as an address, as an expression's
does (udf.mojo). The node is a boundary in the plan: nothing moves across
it, it reads every column of its input, and its output columns are the
declared schema's (or, with none declared, its input's).
"""
from std.memory import ArcPointer, Pointer
from dataframe.dtype import DataType, NUMERIC_DTYPES
from dataframe.frame import DataFrame, Field, concat
from dataframe.frame_iter import RowView
from dataframe.series import Series
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.storage.string import StringColumn
from dataframe.value import AnyValue
from dataframe.kernels.hashing import encode_rows

comptime FrameFunction = def(DataFrame) raises thin -> DataFrame
"""The function `LazyFrame.map_batches` and `map_groups` call."""

comptime RowFunction = def(RowView) raises thin -> AnyValue
"""A `DataFrame.map_rows` function returning one value per row."""

comptime RowsFunction = def(RowView) raises thin -> List[AnyValue]
"""A `DataFrame.map_rows` function returning several values per row."""


def frame_address(function: FrameFunction) -> Int:
    """`function` as the integer a plan node stores."""
    var held = function
    return Pointer(to=held).unsafe_bitcast[Int]()[]


def schema_type(schema: List[Field]) raises -> DataType:
    """A declared output schema as the struct type a plan node keeps."""
    var names = List[String](capacity=len(schema))
    var dtypes = List[DataType](capacity=len(schema))
    for field in schema:
        names.append(field.name)
        dtypes.append(field.dtype)
    return DataType.struct(names, dtypes)


def schema_frame(schema: DataType) raises -> DataFrame:
    """No rows of the struct type `schema`'s fields."""
    var names = schema.field_names()
    var dtypes = schema.field_dtypes()
    var columns = List[Series](capacity=len(names))
    for k in range(len(names)):
        columns.append(Series.full_null(names[k], dtypes[k], 0))
    return DataFrame(columns^, height=0)


def _describe(frame: DataFrame) -> String:
    var text = String("[")
    var first = True
    for field in frame.schema():
        if not first:
            text += ", "
        text += field.name + ": " + field.dtype.name()
        first = False
    return text + "]"


def call_frame(
    function: Int, frame: DataFrame, schema: Optional[DataType], what: String
) raises -> DataFrame:
    """The function at `function` applied to `frame`, its result checked
    against `schema` (names, order and types) when one is declared."""
    var held = function
    var call = Pointer(to=held).unsafe_bitcast[FrameFunction]()[]
    var output = call(frame)
    if schema:
        var expected = schema_frame(schema.value())
        var same = output.width() == expected.width()
        if same:
            for k in range(output.width()):
                same = same and (
                    output._columns[k].name() == expected._columns[k].name()
                    and output._columns[k].dtype()
                    == expected._columns[k].dtype()
                )
        if not same:
            raise Error(
                what
                + ": the function returned "
                + _describe(output)
                + ", but the schema is "
                + _describe(expected)
            )
    return output^


def map_frame(
    input: DataFrame,
    keys: List[Series],
    grouped: Bool,
    function: Int,
    schema: Optional[DataType],
    empty: Bool,
) raises -> DataFrame:
    """A map_batches or map_groups (`grouped`, by `keys`) node over its
    whole input: the function on all rows, or on each group's rows in
    order of the groups' first rows, the results stacked. In a schema run (`empty`), or
    with no rows, the function is not called: the result is the declared
    schema's columns, or the input's, with no rows."""
    var what = "map_groups" if grouped else "map_batches"
    if empty or input.height() == 0:
        if schema:
            return schema_frame(schema.value())
        return input.clear()
    if not grouped:
        return call_frame(function, input, schema, what)
    var groups = encode_rows(keys, nulls_equal=True)
    var rows = List[List[Int]](length=groups.count(), fill=List[Int]())
    for r in range(len(groups.ids)):
        rows[groups.ids[r]].append(r)
    var parts = List[DataFrame](capacity=len(rows))
    for g in range(len(rows)):
        parts.append(call_frame(function, input.take(rows[g]), schema, what))
    return concat(parts)


def _column(
    name: String, values: List[AnyValue], dtype: DataType
) raises -> Series:
    """One column of `values`, each null or of `dtype` (numeric, Bool or
    String)."""
    var n = len(values)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        if not values[i].is_null() and values[i].dtype() != dtype:
            raise Error(
                "map_rows: row "
                + String(i)
                + " returned "
                + values[i].dtype().name()
                + ", but return_dtype is "
                + dtype.name()
            )
        valid.append(not values[i].is_null())
    if dtype == DataType.BOOL:
        var bools = List[Bool](capacity=n)
        for i in range(n):
            bools.append(values[i].bool() if valid[i] else False)
        return Series(name, BoolColumn(bools, valid))
    if dtype == DataType.STRING:
        var texts = List[String](capacity=n)
        for i in range(n):
            texts.append(values[i].string() if valid[i] else String())
        return Series(name, StringColumn(texts, valid))
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if dtype == DataType.of(D):
            var numbers = List[Scalar[D]](capacity=n)
            for i in range(n):
                numbers.append(
                    values[i].numeric[D]() if valid[i] else Scalar[D](0)
                )
            return Series(name, Column[Scalar[D]](numbers^, valid))
    raise Error(
        "map_rows returns numeric, Bool or String values, not " + dtype.name()
    )


def map_rows(
    frame: DataFrame, function: RowFunction, dtype: DataType
) raises -> DataFrame:
    """`DataFrame.map_rows` with one value per row: a column "map"."""
    var shared = ArcPointer(frame.copy())
    var values = List[AnyValue](capacity=frame.height())
    for r in range(frame.height()):
        values.append(function(RowView(shared.copy(), r)))
    var columns: List[Series] = [_column("map", values, dtype)]
    return DataFrame(columns^, height=frame.height())


def map_rows(
    frame: DataFrame, function: RowsFunction, dtypes: List[DataType]
) raises -> DataFrame:
    """`DataFrame.map_rows` with several values per row: columns
    "column_0", "column_1", ..."""
    var shared = ArcPointer(frame.copy())
    var values = List[List[AnyValue]](length=len(dtypes), fill=List[AnyValue]())
    for r in range(frame.height()):
        var row = function(RowView(shared.copy(), r))
        if len(row) != len(dtypes):
            raise Error(
                "map_rows: row "
                + String(r)
                + " returned "
                + String(len(row))
                + " values, but there are "
                + String(len(dtypes))
                + " return_dtypes"
            )
        for k in range(len(dtypes)):
            values[k].append(row[k].copy())
    var columns = List[Series](capacity=len(dtypes))
    for k in range(len(dtypes)):
        columns.append(_column("column_" + String(k), values[k], dtypes[k]))
    return DataFrame(columns^, height=frame.height())
