"""Aggregate shorthands over named columns: sum("a", "b") is
col("a", "b").sum(). Importing them hides the built-in sum, min and max;
alias them (for example `from dataframe import max as col_max`) when you
also need those."""
from .expr import Expr, col


def _col(columns: List[String]) -> Expr:
    if len(columns) == 1:
        return col(columns[0])
    return col(columns)


def sum(*columns: String) -> Expr:
    """Sum of each named column; see Expr.sum."""
    var names = List[String](capacity=len(columns))
    for name in columns:
        names.append(name)
    return _col(names).sum()


def sum(columns: List[String]) -> Expr:
    """Sum of each named column; see Expr.sum."""
    return _col(columns).sum()


def mean(*columns: String) -> Expr:
    """Mean of each named column; see Expr.mean."""
    var names = List[String](capacity=len(columns))
    for name in columns:
        names.append(name)
    return _col(names).mean()


def mean(columns: List[String]) -> Expr:
    """Mean of each named column; see Expr.mean."""
    return _col(columns).mean()


def min(*columns: String) -> Expr:
    """Minimum of each named column; see Expr.min."""
    var names = List[String](capacity=len(columns))
    for name in columns:
        names.append(name)
    return _col(names).min()


def min(columns: List[String]) -> Expr:
    """Minimum of each named column; see Expr.min."""
    return _col(columns).min()


def max(*columns: String) -> Expr:
    """Maximum of each named column; see Expr.max."""
    var names = List[String](capacity=len(columns))
    for name in columns:
        names.append(name)
    return _col(names).max()


def max(columns: List[String]) -> Expr:
    """Maximum of each named column; see Expr.max."""
    return _col(columns).max()


def median(*columns: String) -> Expr:
    """Median of each named column; see Expr.median."""
    var names = List[String](capacity=len(columns))
    for name in columns:
        names.append(name)
    return _col(names).median()


def median(columns: List[String]) -> Expr:
    """Median of each named column; see Expr.median."""
    return _col(columns).median()
