"""Order enum values by their categories in a lazy plan's expressions.

An eager call rewrites its expressions where it expands their selectors
(`selectors.expand`), with its frame's columns at hand. A plan's expressions
are planned before any frame exists, and its sinks read them as written, so
the same rewrite runs over the plan first, with the types of each node's input.
"""
from dataframe.dtype import DataType
from dataframe.enum_order import orders_values
from dataframe.expr import Expr
from dataframe.optimizer.aggregate_functions import plan_silence_functions
from dataframe.planning.context import QueryContext
from dataframe.planning.graph import plan_remember_schemas
from dataframe.planning.model import (
    AGG,
    FILTER,
    GROUPING_SETS,
    GROUP_BY_DYNAMIC,
    ROLLING,
    SELECT,
    WITH_COLUMNS,
)
from dataframe.selector_expansion import expand_all
from dataframe.series import Series


def plan_order_enums(mut self: QueryContext) raises:
    """Make operations that order an enum's values read its codes. Runs
    first, whether or not the plan is optimized; a plan that can hold no
    enum is left alone before any schema is derived."""
    if not _orders_values(self) or not _mentions_enum(self):
        return
    var typed = self.copy()
    # Only the types are read: no user function is called.
    plan_silence_functions(typed)
    _ = plan_remember_schemas(typed)
    # Children precede their parents, so a node's input is already rewritten.
    for i in range(len(self._nodes)):
        var kind = self._nodes[i].kind
        if not (
            kind == FILTER
            or kind == SELECT
            or kind == WITH_COLUMNS
            or kind == AGG
            or kind == GROUPING_SETS
            or kind == GROUP_BY_DYNAMIC
            or kind == ROLLING
        ) or not _any_orders(self._nodes[i].exprs):
            continue
        var columns: List[Series]
        try:
            columns = (
                typed._execute(self._nodes[i].left, True)
                .clear()
                ._columns.copy()
            )
        except:
            # An input that does not bind is reported when it runs.
            return
        var expanded = expand_all(self._nodes[i].exprs, columns)
        if kind == FILTER and len(expanded) != 1:
            continue
        typed._nodes[i].exprs = expand_all(typed._nodes[i].exprs, columns)
        self._nodes[i].exprs = expanded^


def _any_orders(exprs: List[Expr]) -> Bool:
    for e in exprs:
        if orders_values(e):
            return True
    return False


def _orders_values(self: QueryContext) -> Bool:
    for node in self._nodes:
        if _any_orders(node.exprs):
            return True
    return False


def _holds_enum(dtype: DataType) -> Bool:
    if dtype.is_nested():
        return "enum[" in dtype.name()
    return dtype.is_enum()


def _mentions_enum(self: QueryContext) raises -> Bool:
    """Whether a table, a scan's schema or an expression has an enum type:
    only `DataType.enum` makes one, so a plan without any computes none."""
    for slot in range(len(self._frames)):
        for column in self._frames[slot]._columns:
            if _holds_enum(column.dtype()):
                return True
    for schema in self._schemas:
        if schema:
            for k in range(len(schema.value())):
                if _holds_enum(schema.value().field(k).dtype):
                    return True
    for node in self._nodes:
        if node.json_schema and _holds_enum(node.json_schema.value()):
            return True
        if node.has_dataset():
            for dtype in node.dataset_spec().hive_dtypes:
                if _holds_enum(dtype):
                    return True
        for e in node.exprs:
            for part in e._nodes:
                for dtype in part.dtypes:
                    if dtype and _holds_enum(dtype.value()):
                        return True
    return False
