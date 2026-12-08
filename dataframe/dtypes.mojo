"""Data types under their Narwhals names: `from dataframe import dtypes`.

Every member is a `DataType`, or a function returning one, so it goes
wherever a dtype does:

```mojo
frame.select(col("x").cast(dtypes.Int32))
var t = dtypes.Datetime("ms", "UTC")
var nested = dtypes.List(dtypes.Struct({"a": dtypes.Int64}))
var schema = Schema({"id": dtypes.Int64, "name": dtypes.String})
```

Dtype names as strings (`"int32"`, `"datetime[ms, UTC]"`) stay accepted
as shorthand. Parameterized types are functions with Narwhals' defaults, so
they are always called: `dtypes.Datetime()` is a microsecond, naive
datetime. `Field` (a struct field's name and dtype) is the top-level
`Field`. Narwhals' `Object`, `Unknown` and `Map` have no counterpart here.
"""
from std.collections import List as _List
from std.collections.string import String as _String

from .dtype import DataType
from .schema import Field, Schema

comptime Int8 = DataType.INT8
"""8-bit signed integer."""
comptime Int16 = DataType.INT16
"""16-bit signed integer."""
comptime Int32 = DataType.INT32
"""32-bit signed integer."""
comptime Int64 = DataType.INT64
"""64-bit signed integer."""
comptime Int128 = DataType.INT128
"""128-bit signed integer."""
comptime UInt8 = DataType.UINT8
"""8-bit unsigned integer."""
comptime UInt16 = DataType.UINT16
"""16-bit unsigned integer."""
comptime UInt32 = DataType.UINT32
"""32-bit unsigned integer."""
comptime UInt64 = DataType.UINT64
"""64-bit unsigned integer."""
comptime UInt128 = DataType.UINT128
"""128-bit unsigned integer."""
comptime Float16 = DataType.FLOAT16
"""16-bit floating point."""
comptime Float32 = DataType.FLOAT32
"""32-bit floating point."""
comptime Float64 = DataType.FLOAT64
"""64-bit floating point."""
comptime Boolean = DataType.BOOL
"""True or false."""
comptime String = DataType.STRING
"""UTF-8 text."""
comptime Binary = DataType.BINARY
"""Arbitrary bytes."""
comptime Categorical = DataType.CATEGORICAL
"""Text stored as codes into a dictionary of labels found in the data."""
comptime Date = DataType.DATE
"""A calendar date."""
comptime Time = DataType.TIME
"""A time of day."""


def Datetime(
    time_unit: _String = "us", time_zone: _String = ""
) raises -> DataType:
    """An instant counted in `time_unit` ("ns", "us" or "ms") since the
    epoch; naive without a `time_zone`, else in that zone."""
    return DataType.datetime(time_unit, time_zone)


def Duration(time_unit: _String = "us") raises -> DataType:
    """A signed length of time counted in `time_unit`."""
    return DataType.duration(time_unit)


def Decimal(precision: Int = 38, scale: Int = 0) raises -> DataType:
    """A fixed-point number of `precision` digits, `scale` of them after
    the point."""
    return DataType.decimal(precision, scale)


def Enum(categories: _List[_String]) raises -> DataType:
    """Text restricted to `categories`, ordered as listed."""
    return DataType.enum(categories)


def List(inner: DataType) -> DataType:
    """A variable-length list of `inner` values."""
    return DataType.list(inner)


def Array(inner: DataType, shape: Int) raises -> DataType:
    """A list of exactly `shape` values of `inner`."""
    return DataType.array(inner, shape)


def Struct(fields: _List[Field]) raises -> DataType:
    """A record of named fields, in order."""
    var names = _List[_String](capacity=len(fields))
    var types = _List[DataType](capacity=len(fields))
    for field in fields:
        names.append(field.name)
        types.append(field.dtype)
    return DataType.struct(names, types)


def Struct(fields: Schema) raises -> DataType:
    """A record with a field per schema entry, in order:
    `dtypes.Struct({"a": dtypes.Int64})`."""
    return DataType.struct(fields.names(), fields.dtypes())
