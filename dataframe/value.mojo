"""A runtime-tagged scalar for row access and single-cell results."""
from dataframe.geo.wkb import _wkb_display
from std.collections import Optional
from std.memory import ArcPointer

from .dtype import DataType, is_wide
from dataframe.storage.nested import _Box
from dataframe.storage.string import StringColumn, escape_bytes
from .series import Series
from dataframe.time.temporal import format as format_temporal
from .decimal import format_decimal


struct AnyValue(Copyable, Deinitable, Equatable, Movable, Writable):
    """One nullable cell of a supported dtype.

    Only the payload field matching `dtype` is meaningful. Equality is
    structural: nulls equal nulls of the same dtype and NaN equals NaN.
    """

    var _dtype: DataType
    var _valid: Bool
    var _int: Int64
    var _float: Float64
    var _bool: Bool
    var _string: String
    # A list value's elements, or a one-row series holding a struct value.
    var _nested: Optional[ArcPointer[_Box[Series]]]

    def __init__[D: DType](out self, value: Scalar[D]):
        """A numeric value, preserving integer precision including UInt64,
        Int128 and UInt128, and floating-point precision."""
        comptime if is_wide(D):
            # Keep the exact wide scalar in the existing text slot; the
            # ordinary integer slot intentionally remains Int64-sized.
            self = Self(DataType.of(D), True, 0, 0, False, String(value))
        elif D.is_floating_point():
            self = Self(DataType.of(D), True, 0, Float64(value), False, "")
        elif D == DType.uint64:
            self = Self(
                DataType.of(D),
                True,
                Int64(value.cast[DType.int64]()),
                0,
                False,
                "",
            )
        else:
            self = Self(DataType.of(D), True, Int64(value), 0, False, "")

    def __init__(out self, value: Bool):
        self = Self(DataType.BOOL, True, 0, 0, value, "")

    def __init__(out self, value: String):
        self = Self(DataType.STRING, True, 0, 0, False, value)

    def __init__(
        out self,
        dtype: DataType,
        valid: Bool,
        integer: Int64,
        floating: Float64,
        boolean: Bool,
        var string: String,
    ):
        self._dtype = dtype
        self._valid = valid
        self._int = integer
        self._float = floating
        self._bool = boolean
        self._string = string^
        self._nested = None

    @staticmethod
    def nested(dtype: DataType, var series: Series) -> Self:
        """A list value (its elements as a series) or a struct value (a
        one-row series of the struct column)."""
        var result = Self(dtype, True, 0, 0, False, "")
        result._nested = ArcPointer(_Box[Series](series^))
        return result^

    @staticmethod
    def binary(var row: Series) -> Self:
        """A binary value, held as a one-row binary series so its bytes
        never pass through a String."""
        var result = Self(row.dtype(), True, 0, 0, False, "")
        result._nested = ArcPointer(_Box[Series](row^))
        return result^

    def bytes(self) raises -> List[UInt8]:
        """A binary value's bytes."""
        if not self._dtype._is_bytes() or not self._valid:
            raise Error("Expected a non-null binary or geometry value")
        var out = List[UInt8]()
        out.extend(self._binary_span())
        return out^

    def _binary_span(self) -> Span[UInt8, ImmutAnyOrigin]:
        return self._nested.value()[].get()._data[StringColumn]._row_bytes(0)

    def list(self) raises -> Series:
        """A list value's elements."""
        if not self._dtype.is_list_like():
            raise Error("Expected a list value, found " + self._dtype.name())
        if not self._valid:
            raise Error("Cannot read a null value")
        return self._nested.value()[].get().copy()

    def struct_field(self, name: String) raises -> Self:
        """One field of a struct value."""
        if not self._dtype.is_struct():
            raise Error("Expected a struct value, found " + self._dtype.name())
        if not self._valid:
            raise Error("Cannot read a null value")
        return self._nested.value()[].get().struct_column().field(name).get(0)

    @staticmethod
    def null(dtype: DataType) -> Self:
        return Self(dtype, False, 0, 0, False, "")

    @staticmethod
    def null(dtype: String) raises -> Self:
        return Self(DataType.parse(dtype), False, 0, 0, False, "")

    @staticmethod
    def decimal(dtype: DataType, value: Int128) raises -> Self:
        if not dtype.is_decimal():
            raise Error("AnyValue.decimal requires a decimal dtype")
        return Self(
            dtype, True, 0, 0, False, format_decimal(value, dtype.scale())
        )

    @staticmethod
    def temporal(dtype: DataType, value: Int64) raises -> Self:
        """A date, datetime, duration, or time from its stored Int64."""
        if not dtype.is_temporal():
            raise Error("AnyValue.temporal requires a temporal dtype")
        return Self(dtype, True, value, 0, False, "")

    def to_physical(self) raises -> Int64:
        """The stored Int64 of an Int64 or temporal value."""
        if self._dtype.physical() != DataType.INT64:
            raise Error(
                "Expected an integer-backed value, found " + self._dtype.name()
            )
        if not self._valid:
            raise Error("Cannot read a null value")
        return self._int

    def dtype(self) -> DataType:
        return self._dtype

    def is_null(self) -> Bool:
        return not self._valid

    def _check(self, dtype: DataType) raises:
        if self._dtype != dtype:
            raise Error(
                "Expected "
                + dtype.name()
                + " value, found "
                + self._dtype.name()
            )
        if not self._valid:
            raise Error("Cannot read a null value")

    def numeric[D: DType](self) raises -> Scalar[D]:
        """The value as Scalar[D]; the dtype must match exactly."""
        self._check(DataType.of(D))
        comptime if D == DType.int128:
            var bytes = self._string.as_bytes()
            var negative = bytes[0] == 45
            var value = Int128(0)
            for i in range(Int(negative), len(bytes)):
                var digit = Int128(bytes[i] - 48)
                value = value * 10 - digit if negative else value * 10 + digit
            return rebind[Scalar[D]](value)
        elif D == DType.uint128:
            var value = UInt128(0)
            for byte in self._string.as_bytes():
                value = value * 10 + UInt128(byte - 48)
            return rebind[Scalar[D]](value)
        elif D.is_floating_point():
            return self._float.cast[D]()
        else:
            return self._int.cast[D]()

    def int64(self) raises -> Int64:
        return self.numeric[DType.int64]()

    def float64(self) raises -> Float64:
        return self.numeric[DType.float64]()

    def int8(self) raises -> Int8:
        return self.numeric[DType.int8]()

    def int16(self) raises -> Int16:
        return self.numeric[DType.int16]()

    def int32(self) raises -> Int32:
        return self.numeric[DType.int32]()

    def uint8(self) raises -> UInt8:
        return self.numeric[DType.uint8]()

    def uint16(self) raises -> UInt16:
        return self.numeric[DType.uint16]()

    def uint32(self) raises -> UInt32:
        return self.numeric[DType.uint32]()

    def uint64(self) raises -> UInt64:
        return self.numeric[DType.uint64]()

    def float32(self) raises -> Float32:
        return self.numeric[DType.float32]()

    def float16(self) raises -> Float16:
        return self.numeric[DType.float16]()

    def int128(self) raises -> Int128:
        return self.numeric[DType.int128]()

    def uint128(self) raises -> UInt128:
        return self.numeric[DType.uint128]()

    def bool(self) raises -> Bool:
        self._check(DataType.BOOL)
        return self._bool

    def string(self) raises -> String:
        self._check(DataType.STRING)
        return self._string

    def __eq__(self, other: Self) -> Bool:
        if self._dtype != other._dtype or self._valid != other._valid:
            return False
        if not self._valid:
            return True
        if self._dtype == DataType.INT128 or self._dtype == DataType.UINT128:
            return self._string == other._string
        if self._dtype.physical() == DataType.INT64 or self._dtype.is_integer():
            return self._int == other._int
        if self._dtype.is_float():
            var both_nan = (
                self._float != self._float and other._float != other._float
            )
            return both_nan or self._float == other._float
        if self._dtype == DataType.BOOL:
            return self._bool == other._bool
        if self._dtype._is_bytes():
            var a = self._binary_span()
            var b = other._binary_span()
            if len(a) != len(b):
                return False
            for i in range(len(a)):
                if a[i] != b[i]:
                    return False
            return True
        if self._dtype.is_nested():
            if not self._nested or not other._nested:
                return False
            return (
                self._nested.value()[]
                .get()
                .equals(other._nested.value()[].get())
            )
        return self._string == other._string

    def write_to(self, mut writer: Some[Writer]):
        if not self._valid:
            writer.write("null")
        elif self._dtype.is_geometry():
            writer.write(_wkb_display(self._binary_span()))
        elif self._dtype._is_bytes():
            writer.write(escape_bytes(self._binary_span()))
        elif self._dtype.is_list_like():
            writer.write("[")
            try:
                var items = self.list()
                for i in range(len(items)):
                    if i > 0:
                        writer.write(", ")
                    writer.write(items.get(i))
            except:
                pass
            writer.write("]")
        elif self._dtype.is_struct():
            writer.write("{")
            try:
                var row = self._nested.value()[].get().struct_column()
                var names = row.field_names()
                for i in range(len(names)):
                    if i > 0:
                        writer.write(", ")
                    writer.write(names[i], ": ", row.field(i).get(0))
            except:
                pass
            writer.write("}")
        elif self._dtype == DataType.INT128 or self._dtype == DataType.UINT128:
            writer.write(self._string)
        elif self._dtype == DataType.UINT64:
            writer.write(self._int.cast[DType.uint64]())
        elif self._dtype.is_integer():
            writer.write(self._int)
        elif self._dtype.is_temporal():
            writer.write(format_temporal(self._int, self._dtype))
        elif self._dtype == DataType.FLOAT32:
            writer.write(self._float.cast[DType.float32]())
        elif self._dtype == DataType.FLOAT16:
            writer.write(self._float.cast[DType.float16]())
        elif self._dtype == DataType.FLOAT64:
            writer.write(self._float)
        elif self._dtype == DataType.BOOL:
            writer.write("true" if self._bool else "false")
        else:
            writer.write(self._string)
