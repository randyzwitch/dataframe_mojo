"""Frame schemas: an ordered mapping from column name to `DataType`.

`DataFrame.schema()`, `LazyFrame.collect_schema()` and the readers return a
`Schema`; `from_dict`, `from_dicts`, `read_csv` and the scan options accept
one. It behaves as an ordered dictionary: names are unique, iteration
yields the names in order, and `schema[name]` is that column's dtype.
"""
from std.collections import Dict, Optional
from std.iter import Iterator, StopIteration

from .dtype import DataType
from .io.arrow import ArrowSchema


@fieldwise_init
struct Field(Copyable, Equatable, Writable):
    """One schema entry: a column (or struct field) name and its dtype."""

    var name: String
    var dtype: DataType

    def __eq__(self, other: Self) -> Bool:
        return self.name == other.name and self.dtype == other.dtype

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.name, ": ", self.dtype)


def _parse(name: String, dtype: String) raises -> DataType:
    try:
        return DataType.parse(dtype)
    except:
        raise Error("Unknown dtype for column " + name + ": " + dtype)


struct SchemaIterator(Iterator, Movable):
    """Yield a schema's names in order."""

    comptime Element = String
    var _names: List[String]
    var _next: Int

    def __init__(out self, var names: List[String]):
        self._names = names^
        self._next = 0

    def __iter__(var self) -> Self:
        return self^

    def __next__(mut self) raises StopIteration -> String:
        if self._next == len(self._names):
            raise StopIteration()
        self._next += 1
        return self._names[self._next - 1]

    def bounds(self) -> Tuple[Int, Optional[Int]]:
        var remaining = len(self._names) - self._next
        return (remaining, Optional(remaining))


struct Schema(Copyable, Equatable, Sized, Writable):
    """An ordered mapping from column name to `DataType`.

    Build one from a dictionary literal (`Schema({"a": dtypes.Int64})`, or
    dtype names: `Schema({"a": "int32"})`), a `Dict[String, DataType]`, a
    `Dict[String, String]`, a list of `Field`s or of (name, dtype) tuples,
    or parallel name and dtype lists. As with a Python
    dictionary, a repeated name keeps its first position and its last
    dtype. Two schemas are equal when they hold the same names in the same
    order with equal dtypes; categoricals (not enums) are equal whatever
    labels their data holds, as their dtype names are.
    """

    var _names: List[String]
    var _dtypes: List[DataType]

    def __init__(out self):
        """An empty schema."""
        self._names = List[String]()
        self._dtypes = List[DataType]()

    def __init__(
        out self,
        var keys: List[String],
        var values: List[DataType],
        __dict_literal__: NoneType,
    ):
        """A schema from a dictionary literal of names to dtypes."""
        self._names = List[String]()
        self._dtypes = List[DataType]()
        for i in range(len(keys)):
            self._set(keys[i], values[i])

    def __init__(
        out self,
        var keys: List[String],
        var values: List[String],
        __dict_literal__: NoneType,
    ) raises:
        """A schema from a dictionary literal of names to dtype names:
        `Schema({"a": "int32"})`."""
        self._names = List[String]()
        self._dtypes = List[DataType]()
        for i in range(len(keys)):
            self._set(keys[i], _parse(keys[i], values[i]))

    def __init__(out self, names: List[String], dtypes: List[DataType]) raises:
        """A schema from names and dtypes at the same positions."""
        if len(names) != len(dtypes):
            raise Error(
                "Schema needs one dtype per name; got "
                + String(len(names))
                + " names and "
                + String(len(dtypes))
                + " dtypes"
            )
        self._names = List[String]()
        self._dtypes = List[DataType]()
        for i in range(len(names)):
            self._set(names[i], dtypes[i])

    @implicit
    def __init__(out self, fields: List[Field]):
        """A schema from fields in order."""
        self._names = List[String]()
        self._dtypes = List[DataType]()
        for field in fields:
            self._set(field.name, field.dtype)

    @implicit
    def __init__(out self, pairs: List[Tuple[String, DataType]]):
        """A schema from (name, dtype) pairs in order."""
        self._names = List[String]()
        self._dtypes = List[DataType]()
        for pair in pairs:
            self._set(pair[0], pair[1])

    @implicit
    def __init__(out self, mapping: Dict[String, DataType]):
        """A schema from a dictionary, in insertion order."""
        self._names = List[String]()
        self._dtypes = List[DataType]()
        for item in mapping.items():
            self._set(item.key, item.value)

    @implicit
    def __init__(out self, mapping: Dict[String, String]) raises:
        """A schema from dtype names (as `cast` takes them), in insertion
        order; raises for an unknown dtype name."""
        self._names = List[String]()
        self._dtypes = List[DataType]()
        for item in mapping.items():
            self._set(item.key, _parse(item.key, item.value))

    @staticmethod
    def _unchecked(var names: List[String], var dtypes: List[DataType]) -> Self:
        """A schema from names already known to be unique (a frame's)."""
        var schema = Self()
        schema._names = names^
        schema._dtypes = dtypes^
        return schema^

    def _find(self, name: String) -> Int:
        for i in range(len(self._names)):
            if self._names[i] == name:
                return i
        return -1

    def _set(mut self, name: String, dtype: DataType):
        var at = self._find(name)
        if at >= 0:
            self._dtypes[at] = dtype
            return
        self._names.append(name)
        self._dtypes.append(dtype)

    def names(self) -> List[String]:
        """The column names, in order."""
        return self._names.copy()

    def dtypes(self) -> List[DataType]:
        """The column dtypes, in order."""
        return self._dtypes.copy()

    def keys(self) -> List[String]:
        """The column names, in order (as `names`)."""
        return self.names()

    def values(self) -> List[DataType]:
        """The column dtypes, in order (as `dtypes`)."""
        return self.dtypes()

    def items(self) -> List[Field]:
        """Each column's name and dtype, in order."""
        var fields = List[Field](capacity=len(self._names))
        for i in range(len(self._names)):
            fields.append(Field(self._names[i], self._dtypes[i]))
        return fields^

    def len(self) -> Int:
        """The number of columns."""
        return len(self._names)

    def __len__(self) -> Int:
        return len(self._names)

    def __bool__(self) -> Bool:
        """Whether the schema has any columns."""
        return len(self._names) > 0

    def __contains__(self, name: String) -> Bool:
        return self._find(name) >= 0

    def __getitem__(self, name: String) raises -> DataType:
        """The dtype of column `name`; raises when there is none."""
        var at = self._find(name)
        if at < 0:
            raise Error("Unknown column: " + name)
        return self._dtypes[at]

    def get(self, name: String) -> Optional[DataType]:
        """The dtype of column `name`, or None when there is none."""
        var at = self._find(name)
        if at < 0:
            return None
        return self._dtypes[at]

    def _dtype_names(self) -> Dict[String, String]:
        """Each column's dtype name, for readers that take dtype names."""
        var names = Dict[String, String]()
        for i in range(len(self._names)):
            names[self._names[i]] = self._dtypes[i].name()
        return names^

    def __iter__(self) -> SchemaIterator:
        """Iterate over the names, as a dictionary does."""
        return SchemaIterator(self._names.copy())

    def __eq__(self, other: Self) -> Bool:
        if len(self._names) != len(other._names):
            return False
        for i in range(len(self._names)):
            if self._names[i] != other._names[i]:
                return False
            ref mine = self._dtypes[i]
            ref theirs = other._dtypes[i]
            if (
                mine.is_categorical()
                and theirs.is_categorical()
                and not mine.is_enum()
                and not theirs.is_enum()
            ):
                continue
            if mine != theirs:
                return False
        return True

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Schema({")
        for i in range(len(self._names)):
            if i > 0:
                writer.write(", ")
            writer.write('"', self._names[i], '": ', self._dtypes[i])
        writer.write("})")

    def to_arrow(self) raises -> ArrowSchema:
        """This schema as an Arrow C Data Interface struct schema (format
        `+s`, one child per column), as `export_arrow` describes a frame.
        The caller owns the result and must call its `release` once."""
        from .io.arrow import export_arrow_schema

        var schema = ArrowSchema()
        export_arrow_schema(self, schema)
        return schema^

    @staticmethod
    def from_arrow(mut schema: ArrowSchema) raises -> Schema:
        """The schema an Arrow struct schema (format `+s`, as `to_arrow`
        and `export_arrow` write) describes. `schema` is released, even on
        errors."""
        from .io.arrow import import_arrow_schema

        return import_arrow_schema(schema)
