"""Small helpers for code that works over any frame: a column name that is
not taken yet, and whether a categorical column's codes carry an order."""
from std.random import random_ui64
from .series import Series


def _hex_digit(value: Int) -> String:
    return chr(value + 48) if value < 10 else chr(value + 87)


def generate_temporary_column_name(
    n_bytes: Int, columns: List[String], prefix: String = "nw"
) raises -> String:
    """A name not in `columns`: `prefix` followed by `n_bytes - 1` random
    bytes written as hex. Raises if 100 tries all collide."""
    for _ in range(101):
        var token = prefix
        for _ in range(n_bytes - 1):
            var byte = Int(random_ui64(0, 255))
            token += _hex_digit(byte >> 4)
            token += _hex_digit(byte & 15)
        if token not in columns:
            return token^
    raise Error(
        "could not generate a column name that is not in the given columns"
        " after 100 tries; pass a larger n_bytes"
    )


def is_ordered_categorical(series: Series) -> Bool:
    """Whether the order of a categorical series' categories means
    something: true for an Enum, whose categories keep their declared order
    in sorts and comparisons; false for a Categorical, which compares by
    label, and for every other dtype."""
    return series.dtype().is_enum()
