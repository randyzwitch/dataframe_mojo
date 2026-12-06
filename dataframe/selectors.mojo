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


def enum() -> Expr:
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


def matches(pattern: String) -> Expr:
    """Columns whose names the regular expression `pattern` matches. It
    searches anywhere in the name; anchor it with ^ and $."""
    return selector_set(join_names(["regex", pattern]))
