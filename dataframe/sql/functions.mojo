"""SQL functions and type names, as expressions of this library."""
from dataframe.dtype import DataType
from dataframe.expr import (
    Expr,
    lit,
    when,
)

comptime AGGREGATES = (
    " any_value approx_count_distinct arg_max arg_min avg bool_and bool_or"
    " count first grouping grouping_id last max max_by mean median min"
    " min_by product quantile"
    " quantile_cont quantile_disc stddev stddev_pop stddev_samp sum var_pop var_samp"
    " variance "
)


def is_aggregate(name: String) -> Bool:
    return (" " + name + " ") in AGGREGATES


def type_named(name: String, args: List[Int]) raises -> DataType:
    """The type a SQL name stands for; `args` are its numbers, as in
    DECIMAL(10, 2)."""
    if name == "decimal" or name == "numeric":
        if len(args) == 0:
            return DataType.decimal(18, 3)
        return DataType.decimal(args[0], args[1] if len(args) > 1 else 0)
    if name == "varchar" or name == "char" or name == "character":
        # A length is accepted and, as strings have no declared length, has
        # no effect.
        return DataType.STRING
    if len(args) > 0:
        raise Error("the type " + name.upper() + " takes no arguments")
    if name == "text" or name == "string" or name == "bpchar":
        return DataType.STRING
    if name == "int" or name == "integer" or name == "int4":
        return DataType.INT32
    if name == "bigint" or name == "int8" or name == "long":
        return DataType.INT64
    if name == "smallint" or name == "int2" or name == "short":
        return DataType.INT16
    if name == "tinyint" or name == "int1":
        return DataType.INT8
    if name == "hugeint" or name == "int128":
        return DataType.INT128
    if name == "uinteger":
        return DataType.UINT32
    if name == "ubigint":
        return DataType.UINT64
    if name == "usmallint":
        return DataType.UINT16
    if name == "utinyint":
        return DataType.UINT8
    if name == "uhugeint":
        return DataType.UINT128
    if name == "double" or name == "float8":
        return DataType.FLOAT64
    if name == "real" or name == "float" or name == "float4":
        return DataType.FLOAT32
    if name == "bool" or name == "boolean" or name == "logical":
        return DataType.BOOL
    if name == "date":
        return DataType.DATE
    if name == "time":
        return DataType.TIME
    if name == "timestamp" or name == "datetime":
        return DataType.datetime("us")
    if name == "timestamptz":
        return DataType.datetime("us", "UTC")
    if name == "timestamp_ms":
        return DataType.datetime("ms")
    if name == "timestamp_ns":
        return DataType.datetime("ns")
    if name == "blob" or name == "bytea" or name == "binary":
        return DataType.BINARY
    raise Error("the type " + name.upper() + " is not supported")


def cast_to(
    value: Expr, source: DataType, target: DataType, attempt: Bool
) raises -> Expr:
    """CAST, or TRY_CAST when `attempt`, which gives null where a value does
    not convert. Fractions round to the nearest integer: decimals away from
    zero on a tie, floats to the even neighbour."""
    var input = value.copy()
    if target.is_integer() and source.is_float():
        var rounded = value.round(0)
        input = (
            when((value - value.truncate()).abs() == 0.5)
            .then((value / Expr(2.0)).round(0) * Expr(2.0))
            .otherwise(rounded)
        )
    elif target.is_integer() and source.is_decimal():
        input = value.round(0)
    return input.cast(target, strict=not attempt)


def like_expression(
    value: Expr, pattern: String, escape: String, ignore_case: Bool
) raises -> Expr:
    """LIKE or ILIKE: `%` is any run of characters and `_` any one. Patterns
    that only anchor a fixed text become plain substring searches."""
    # Split the pattern into literal text and wildcards.
    var texts = List[String]()
    var wildcards = List[String]()
    var text = String("")
    var escaped = False
    for c in pattern.codepoint_slices():
        var letter = String(c)
        if escaped:
            text += letter
            escaped = False
        elif escape != "" and letter == escape:
            escaped = True
        elif letter == "%" or letter == "_":
            texts.append(text)
            wildcards.append(letter)
            text = ""
        else:
            text += letter
    if escaped:
        raise Error("the LIKE pattern ends with its escape character")
    texts.append(text)
    var single = "_" in wildcards
    if not ignore_case and not single:
        if len(wildcards) == 0:
            return value == lit(texts[0])
        if len(wildcards) == 1:
            if texts[1] == "":
                return value.str().starts_with(texts[0])
            if texts[0] == "":
                return value.str().ends_with(texts[1])
        if len(wildcards) == 2 and texts[0] == "" and texts[2] == "":
            return value.str().contains(texts[1], literal=True)
    if not ignore_case and escape == "":
        return value.str().like(pattern)
    var regex = String("(?is)" if ignore_case else "(?s)") + "\\A"
    for i in range(len(texts)):
        regex += escape_regex(texts[i])
        if i < len(wildcards):
            regex += ".*" if wildcards[i] == "%" else "."
    return value.str().contains(regex + "\\z")


def escape_regex(text: String) -> String:
    """`text` as a regular expression that matches only itself."""
    var out = String("")
    for c in text.codepoint_slices():
        if String(c) in "\\.+*?()|[]{}^$#&-~":
            out += "\\"
        out += String(c)
    return out^


def replacement_text(text: String) -> String:
    """A SQL regular expression replacement, where `\\1` is the first group,
    in this library's form, where it is `${1}`."""
    var out = String("")
    var after_slash = False
    for c in text.codepoint_slices():
        var letter = String(c)
        if after_slash:
            if letter >= "0" and letter <= "9":
                out += "${" + letter + "}"
            elif letter == "\\":
                out += letter
            else:
                out += "\\" + letter
            after_slash = False
        elif letter == "\\":
            after_slash = True
        else:
            out += "$$" if letter == "$" else letter
    if after_slash:
        out += "\\"
    return out^


def date_part(part: String, value: Expr) raises -> Expr:
    """EXTRACT(part FROM value). Sunday is day 0 of `dow`."""
    if part == "year" or part == "years":
        return value.dt().year()
    if part == "quarter" or part == "quarters":
        return value.dt().quarter()
    if part == "month" or part == "months":
        return value.dt().month()
    if part == "week" or part == "weeks" or part == "weekofyear":
        return value.dt().week()
    if part == "isoyear":
        return value.dt().iso_year()
    if part == "day" or part == "days" or part == "dayofmonth":
        return value.dt().day()
    if part == "hour" or part == "hours":
        return value.dt().hour()
    if part == "minute" or part == "minutes":
        return value.dt().minute()
    if part == "second" or part == "seconds":
        return value.dt().second()
    if part == "doy" or part == "dayofyear":
        return value.dt().ordinal_day()
    if part == "isodow":
        return value.dt().weekday()
    if part == "dow" or part == "dayofweek" or part == "weekday":
        return value.dt().weekday() % Expr(7)
    raise Error("the date part " + part.upper() + " is not supported")


def is_date_part(name: String) -> Bool:
    return (" " + name + " ") in (
        " year years quarter quarters month months week weeks weekofyear"
        " isoyear day days dayofmonth hour hours minute minutes second"
        " seconds doy dayofyear isodow dow dayofweek weekday "
    )


def truncation(part: String) raises -> String:
    """The interval DATE_TRUNC(part, ...) rounds down to."""
    var units: List[Tuple[String, String]] = [
        ("second", "1s"),
        ("minute", "1m"),
        ("hour", "1h"),
        ("day", "1d"),
        ("week", "1w"),
        ("month", "1mo"),
        ("quarter", "3mo"),
        ("year", "1y"),
    ]
    for unit in units:
        if part == unit[0] or part == unit[0] + "s":
            return unit[1].copy()
    raise Error("DATE_TRUNC does not support '" + part + "'")


def unary_function(name: String, value: Expr) raises -> Optional[Expr]:
    """The functions of one value that need nothing more than it."""
    if (
        name == "length"
        or name == "len"
        or name == "char_length"
        or name == "character_length"
    ):
        return value.str().len_chars()
    if name == "strlen" or name == "octet_length":
        return value.str().len_bytes()
    if name == "lower" or name == "lcase":
        return value.str().to_lowercase()
    if name == "upper" or name == "ucase":
        return value.str().to_uppercase()
    if name == "reverse":
        return value.str().reverse()
    if name == "abs":
        return value.abs()
    if name == "sign":
        return value.sign()
    if name == "floor":
        return value.floor()
    if name == "ceil" or name == "ceiling":
        return value.ceil()
    if name == "trunc":
        return value.truncate()
    if name == "sqrt":
        return value.sqrt()
    if name == "cbrt":
        return value.cbrt()
    if name == "exp":
        return value.exp()
    if name == "ln":
        return value.log()
    if name == "log" or name == "log10":
        return value.log10()
    if name == "log2":
        return value.log(2.0)
    if name == "sin":
        return value.sin()
    if name == "cos":
        return value.cos()
    if name == "tan":
        return value.tan()
    if name == "asin":
        return value.arcsin()
    if name == "acos":
        return value.arccos()
    if name == "atan":
        return value.arctan()
    if name == "degrees":
        return value.degrees()
    if name == "radians":
        return value.radians()
    if name == "isnan":
        return value.is_nan()
    if name == "isinf":
        return value.is_infinite()
    if name == "isfinite":
        return value.is_finite()
    if is_date_part(name):
        return date_part(name, value)
    return None


def interval_text(unit: String, count: Int) -> String:
    """An INTERVAL as `dt.offset_by` takes it, or "" for an unknown unit."""
    var length = unit.byte_length() - Int(unit.endswith("s"))
    var name = String(unit[byte=0:length])
    var amount = count
    var short: String
    if name == "year":
        short = "y"
    elif name == "quarter":
        short = "mo"
        amount *= 3
    elif name == "month":
        short = "mo"
    elif name == "week":
        short = "w"
    elif name == "day":
        short = "d"
    elif name == "hour":
        short = "h"
    elif name == "minute":
        short = "m"
    elif name == "second":
        short = "s"
    elif name == "millisecond":
        short = "ms"
    elif name == "microsecond":
        short = "us"
    else:
        return ""
    return String(amount) + short
