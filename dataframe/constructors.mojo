"""Series and frames built from plain values: new_series, from_dict and
from_dicts, the inverses of Series.to_list, DataFrame.to_dict and
DataFrame.to_dicts."""
from std.collections import Dict, Optional
from .dtype import DataType
from .storage.column import Column
from .frame import DataFrame, Field, concat
from .frame_udf import _column
from .promotion import common_type
from .series import Series
from .value import AnyValue


def _values_dtype(name: String, values: List[AnyValue]) raises -> DataType:
    """The one dtype holding every non-null value: their common type, or
    NULL when every value is null."""
    var dtype = DataType.NULL
    for value in values:
        if value.is_null() and value.dtype() == DataType.NULL:
            continue
        if dtype == DataType.NULL:
            dtype = value.dtype()
            continue
        var common = common_type(dtype, value.dtype())
        if not common:
            raise Error(
                "column "
                + name
                + " mixes "
                + dtype.name()
                + " and "
                + value.dtype().name()
                + " values; pass a dtype"
            )
        dtype = common.value()
    return dtype


def _series(
    name: String, values: List[AnyValue], dtype: Optional[DataType]
) raises -> Series:
    var target = dtype.value() if dtype else _values_dtype(name, values)
    var exact = True
    var nulls = 0
    for value in values:
        if value.is_null():
            nulls += 1
        elif value.dtype() != target:
            exact = False
    if nulls == len(values):
        return Series.full_null(name, target, len(values))
    if exact and (
        target == DataType.BOOL
        or target == DataType.STRING
        or (target.is_numeric() and not target.is_decimal())
    ):
        return _column(name, values, target)
    if exact and target.is_temporal():
        var ticks = List[Int64](capacity=len(values))
        var valid = List[Bool](capacity=len(values))
        for value in values:
            ticks.append(0 if value.is_null() else value.to_physical())
            valid.append(not value.is_null())
        return Series(name, Column[Int64](ticks^, valid)).cast(target)
    # Any other dtype (decimal, categorical, nested, binary) or a value
    # needing a cast: each value as a one-row column of its own dtype, cast
    # and stacked.
    var parts = List[DataFrame](capacity=len(values))
    for value in values:
        var one = _one(name, value, target)
        if one.dtype() != target:
            one = one.cast(target)
        parts.append(DataFrame([one^]))
    return concat(parts).column(name)


def _one(name: String, value: AnyValue, target: DataType) raises -> Series:
    """`value` as a one-row column of its own dtype (`target` for a null)."""
    if value.is_null():
        return Series.full_null(name, target, 1)
    var dtype = value.dtype()
    if (
        dtype == DataType.BOOL
        or dtype == DataType.STRING
        or (dtype.is_numeric() and not dtype.is_decimal())
    ):
        return _column(name, [value.copy()], dtype)
    if dtype.is_temporal():
        return Series(name, Column[Int64]([value.to_physical()])).cast(dtype)
    if dtype.is_decimal() or dtype.is_categorical():
        # Both carry their text; a cast from String parses it exactly.
        return Series(name, Column[String]([value._string])).cast(dtype)
    if dtype.is_list_like():
        return value.list().implode().rename(name).cast(dtype)
    # A struct or binary value is held as a one-row column.
    return value._nested.value()[].get().rename(name)


def new_series(
    name: String, values: List[AnyValue], dtype: Optional[DataType] = None
) raises -> Series:
    """A series from values of any dtype, cast to `dtype` when given;
    otherwise the values' common type (integers and floats widen, as when
    stacking columns). All-null values without a dtype give a Null series.
    """
    return _series(name, values, dtype)


def new_series(
    var name: String,
    var values: List[Int64],
    dtype: Optional[DataType] = None,
) raises -> Series:
    """A series from values, cast to `dtype` when given."""
    return Series.from_iterable(name^, values^, dtype)


def new_series(
    var name: String,
    var values: List[Float64],
    dtype: Optional[DataType] = None,
) raises -> Series:
    """A series from values, cast to `dtype` when given."""
    return Series.from_iterable(name^, values^, dtype)


def new_series(
    var name: String,
    var values: List[Bool],
    dtype: Optional[DataType] = None,
) raises -> Series:
    """A series from values, cast to `dtype` when given."""
    return Series.from_iterable(name^, values^, dtype)


def new_series(
    var name: String,
    var values: List[String],
    dtype: Optional[DataType] = None,
) raises -> Series:
    """A series from values, cast to `dtype` when given."""
    return Series.from_iterable(name^, values^, dtype)


def _schema_dtype(
    schema: Optional[List[Field]], name: String
) raises -> Optional[DataType]:
    if not schema:
        return None
    for field in schema.value():
        if field.name == name:
            return field.dtype
    raise Error("column " + name + " is not in the schema")


def _check_schema_names(
    schema: Optional[List[Field]], names: List[String]
) raises:
    if not schema:
        return
    for field in schema.value():
        if field.name not in names:
            raise Error("schema column " + field.name + " is not in the data")


def from_dict(
    data: Dict[String, Series], schema: Optional[List[Field]] = None
) raises -> DataFrame:
    """A frame from name-to-series pairs in insertion order, each series
    renamed to its key and cast to its `schema` dtype when a schema is
    given. With a schema, the columns are in schema order and the names
    must match. The inverse of DataFrame.to_dict."""
    var names = List[String]()
    for item in data.items():
        names.append(item.key)
    _check_schema_names(schema, names)
    var order = names.copy()
    if schema:
        order = List[String]()
        for field in schema.value():
            order.append(field.name)
    var columns = List[Series](capacity=len(order))
    for name in order:
        var column = data[name].rename(name)
        var dtype = _schema_dtype(schema, name)
        if dtype and column.dtype() != dtype.value():
            column = column.cast(dtype.value())
        columns.append(column^)
    return DataFrame(columns^)


def from_dicts(
    data: List[Dict[String, AnyValue]], schema: Optional[List[Field]] = None
) raises -> DataFrame:
    """A frame from rows of name-to-value pairs. The columns are every name
    seen, in order of first appearance (schema order when a schema is
    given); a name missing from a row is null there. Each column has its
    `schema` dtype, or else its values' common type. The inverse of
    DataFrame.to_dicts."""
    var names = List[String]()
    if schema:
        for field in schema.value():
            names.append(field.name)
    for row in data:
        for item in row.items():
            if item.key not in names:
                if schema:
                    raise Error("column " + item.key + " is not in the schema")
                names.append(item.key)
    var columns = List[Series](capacity=len(names))
    for name in names:
        var dtype = _schema_dtype(schema, name)
        var values = List[AnyValue](capacity=len(data))
        for row in data:
            if name in row:
                values.append(row[name].copy())
            else:
                values.append(
                    AnyValue.null(dtype.value() if dtype else DataType.NULL)
                )
        columns.append(_series(name, values, dtype))
    return DataFrame(columns^, height=len(data))
