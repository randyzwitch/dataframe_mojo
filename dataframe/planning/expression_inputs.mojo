"""Expression input references, independent of schema and strategy policy."""
from dataframe.expr import (
    COL,
    Expr,
    OVER,
    OVER_GLOBAL,
    is_expanding,
    split_names,
)
from std.collections import (
    Optional,
)


def _references(expr: Expr) -> Optional[List[String]]:
    """Columns an expression reads, or None when a selector reads any."""
    for node in expr._nodes:
        if is_expanding(node.op):
            return None
    return read_names(expr)


def read_names(expr: Expr) -> List[String]:
    """The columns an expression names, in node order with repeats: each
    column read and each over() partition and order key. Columns that a
    selector would match are not named and so are not listed."""
    var names = List[String]()
    for node in expr._nodes:
        if node.op == COL:
            names.append(node.text)
        if node.op == OVER and (node.integer & OVER_GLOBAL) == 0:
            # over() partitions read their key columns. Other operators
            # keep other text there (a strptime dtype, cut labels).
            for part in split_names(node.text2):
                names.append(part)
        if node.op == OVER and node.min_count > 0:
            for part in split_names(node.text):
                names.append(part)
    return names^
