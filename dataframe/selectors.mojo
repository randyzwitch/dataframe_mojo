"""Column selectors: `from dataframe import selectors as cs`.

A selector picks columns by their dtype or name, and expands into one
expression per column it matches when the frame's schema is known, so the
same selector works eagerly and in lazy plans:

```mojo
frame.select(cs.numeric().sum())
frame.select(cs.numeric() - cs.matches("^id$"))
frame.with_columns(cs.string().str().to_uppercase())
```

Selectors combine as sets: `a | b` (union), `a & b` (intersection),
`a - b` (difference), `a ^ b` (symmetric difference) and `~a` (every other
column). Those operators are set operations only while both sides are
selectors from this module with nothing applied to them; once a selector
is part of a larger expression it stands for its columns' values, and the
operators are Boolean or arithmetic again. The columns a selector or a set
operation picks come in schema order.

A selector matching no columns adds no outputs.
"""
from std.collections import Optional
from .dtype import DataType
from .expr import Expr, encode_name, join_names, selector_set


def _kind(kind: String) -> Expr:
    return selector_set(join_names(["kind", kind]))


def _with_count(tag: String, items: List[String]) -> String:
    """`tag`, the number of items, then the items, as spec items."""
    var parts = List[String](capacity=len(items) + 2)
    parts.append(tag)
    parts.append(String(len(items)))
    parts.extend(items.copy())
    return join_names(parts)


def all() -> Expr:
    """Every column."""
    return selector_set(encode_name("all"))


def numeric() -> Expr:
    """Integer, float and decimal columns."""
    return _kind("numeric")


def string() -> Expr:
    """String columns (not categoricals; see `categorical`)."""
    return _kind("strings")


def boolean() -> Expr:
    """Boolean columns."""
    return _kind("boolean")


def categorical() -> Expr:
    """Categorical columns. An enum, whose categories are fixed, is
    selected by `enum` instead."""
    return _kind("categorical")


def `enum`() -> Expr:
    """Enum columns."""
    return _kind("enum")


def _datetime(units: List[String], zones: List[Optional[String]]) -> Expr:
    var wanted = List[String](capacity=len(zones))
    for zone in zones:
        if not zone:
            wanted.append("-")
        elif zone.value() == "*":
            wanted.append("*")
        else:
            wanted.append("=" + zone.value())
    var items = List[String]()
    items.append("datetime")
    items.append(String(len(units)))
    items.extend(units.copy())
    items.append(String(len(wanted)))
    items.extend(wanted^)
    return selector_set(join_names(items))


def _units(time_unit: Optional[String]) -> List[String]:
    var units = List[String]()
    if time_unit:
        units.append(time_unit.value())
    return units^


def datetime(time_unit: Optional[String] = None) -> Expr:
    """Datetime columns in `time_unit` ("ns", "us" or "ms"; any when None),
    with or without a time zone."""
    return _datetime(_units(time_unit), [String("*"), None])


def datetime(
    time_unit: Optional[String] = None, *, time_zone: Optional[String]
) -> Expr:
    """Datetime columns in `time_unit` (any when None) and `time_zone`:
    None selects columns without a time zone and "*" columns with any
    time zone."""
    return _datetime(_units(time_unit), [time_zone])


def datetime(
    time_unit: Optional[String] = None,
    *,
    time_zone: List[Optional[String]],
) -> Expr:
    """Datetime columns in `time_unit` (any when None) and any of the time
    zones listed, where None stands for no time zone and "*" for any."""
    return _datetime(_units(time_unit), time_zone)


def datetime(time_unit: List[String]) -> Expr:
    """Datetime columns in any of the listed time units, with or without a
    time zone."""
    return _datetime(time_unit, [String("*"), None])


def datetime(time_unit: List[String], *, time_zone: Optional[String]) -> Expr:
    """Datetime columns in any of the listed time units and `time_zone`
    (None for no time zone, "*" for any)."""
    return _datetime(time_unit, [time_zone])


def datetime(
    time_unit: List[String], *, time_zone: List[Optional[String]]
) -> Expr:
    """Datetime columns in any of the listed time units and time zones."""
    return _datetime(time_unit, time_zone)


def by_dtype(dtypes: List[String]) -> Expr:
    """Columns of any of the listed dtypes, given by name as in `cast`
    (`"int32"`, `"datetime[ms]"`, `"decimal[10,2]"`). A family name without
    parameters (`"datetime"`, `"duration"`, `"decimal"`, `"enum"`,
    `"list"`, `"array"`, `"struct"`) selects every dtype in the family."""
    return selector_set(_with_count("dtype", dtypes))


def by_dtype(*dtypes: String) -> Expr:
    """`by_dtype` with the dtypes as separate arguments."""
    var listed = List[String](capacity=len(dtypes))
    for dtype in dtypes:
        listed.append(dtype)
    return by_dtype(listed)


def by_dtype(dtypes: List[DataType]) -> Expr:
    """Columns of exactly one of the listed dtypes (`dtypes.Int32`,
    `dtypes.Datetime("ms")`). A categorical without a dictionary matches
    every categorical; select a whole family by its name instead
    (`by_dtype("datetime")`)."""
    var names = List[String](capacity=len(dtypes))
    for dtype in dtypes:
        names.append(dtype.name())
    return by_dtype(names)


def by_dtype(*dtypes: DataType) -> Expr:
    """`by_dtype` with the dtypes as separate arguments."""
    var listed = List[DataType](capacity=len(dtypes))
    for dtype in dtypes:
        listed.append(dtype)
    return by_dtype(listed)


def matches(pattern: String) -> Expr:
    """Columns whose names the regular expression `pattern` matches. It
    searches anywhere in the name; anchor it with ^ and $."""
    return selector_set(join_names(["regex", pattern]))


# Beyond Narwhals, under Polars' names.


def integer() -> Expr:
    """Signed and unsigned integer columns."""
    return _kind("integer")


def signed_integer() -> Expr:
    """Signed integer columns."""
    return _kind("signed_integer")


def unsigned_integer() -> Expr:
    """Unsigned integer columns."""
    return _kind("unsigned_integer")


def float() -> Expr:
    """Float columns."""
    return _kind("float")


def decimal() -> Expr:
    """Decimal columns of any precision and scale."""
    return _kind("decimal")


def temporal() -> Expr:
    """Date, datetime, duration and time columns."""
    return _kind("temporal")


def date() -> Expr:
    """Date columns."""
    return _kind("date")


def time() -> Expr:
    """Time-of-day columns."""
    return _kind("time")


def duration(time_unit: Optional[String] = None) -> Expr:
    """Duration columns in `time_unit` ("ns", "us" or "ms"; any when
    None)."""
    return selector_set(_with_count("duration", _units(time_unit)))


def duration(time_unit: List[String]) -> Expr:
    """Duration columns in any of the listed time units."""
    return selector_set(_with_count("duration", time_unit))


def nested() -> Expr:
    """List, array and struct columns."""
    return _kind("nested")


def binary() -> Expr:
    """Binary columns."""
    return _kind("binary")


def starts_with(prefixes: List[String]) -> Expr:
    """Columns whose names start with any of the prefixes."""
    return selector_set(_with_count("starts_with", prefixes))


def starts_with(*prefixes: String) -> Expr:
    """`starts_with` with the prefixes as separate arguments."""
    var listed = List[String](capacity=len(prefixes))
    for prefix in prefixes:
        listed.append(prefix)
    return starts_with(listed)


def ends_with(suffixes: List[String]) -> Expr:
    """Columns whose names end with any of the suffixes."""
    return selector_set(_with_count("ends_with", suffixes))


def ends_with(*suffixes: String) -> Expr:
    """`ends_with` with the suffixes as separate arguments."""
    var listed = List[String](capacity=len(suffixes))
    for suffix in suffixes:
        listed.append(suffix)
    return ends_with(listed)


def contains(substrings: List[String]) -> Expr:
    """Columns whose names contain any of the substrings (plain text; see
    `matches` for a regex)."""
    return selector_set(_with_count("contains", substrings))


def contains(*substrings: String) -> Expr:
    """`contains` with the substrings as separate arguments."""
    var listed = List[String](capacity=len(substrings))
    for substring in substrings:
        listed.append(substring)
    return contains(listed)


def by_name(names: List[String], *, require_all: Bool = True) -> Expr:
    """The named columns, in the order listed. A name the schema lacks
    raises, or with `require_all=False` is skipped. Inside a set
    operation, the result is in schema order like every other."""
    var items: List[String] = ["names", "1" if require_all else "0"]
    items.append(String(len(names)))
    items.extend(names.copy())
    return selector_set(join_names(items))


def by_name(*names: String, require_all: Bool = True) -> Expr:
    """`by_name` with the names as separate arguments."""
    var listed = List[String](capacity=len(names))
    for name in names:
        listed.append(name)
    return by_name(listed, require_all=require_all)


def by_index(indices: List[Int], *, require_all: Bool = True) -> Expr:
    """The columns at the listed positions, in the order listed; negative
    positions count from the end. A position out of range raises, or with
    `require_all=False` is skipped."""
    var items: List[String] = ["index", "1" if require_all else "0"]
    items.append(String(len(indices)))
    for index in indices:
        items.append(String(index))
    return selector_set(join_names(items))


def by_index(*indices: Int, require_all: Bool = True) -> Expr:
    """`by_index` with the positions as separate arguments."""
    var listed = List[Int](capacity=len(indices))
    for index in indices:
        listed.append(index)
    return by_index(listed, require_all=require_all)
