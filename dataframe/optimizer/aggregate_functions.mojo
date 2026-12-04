"""Compute elementwise user functions as columns below a grouped aggregation.

`col("x").map_elements(f).sum()` reduces values the aggregate table cannot
make itself: a user's function is called on a whole column, one call at a
time, not once per morsel. Its value at a row depends only on that row, so the
call moves into a `with_columns` directly below the `group_by`, where it sees
every row the aggregation reads, and the table reduces a plain column.
"""
from dataframe.aggregation.expressions import (
    _bind_all,
    _row_local,
    count_rows_by,
)
from dataframe.aggregation.state import table_supported
from dataframe.execution import _elementwise_function
from dataframe.expr import (
    COL,
    Expr,
    Node,
    SELECTOR,
    col,
    is_udf,
    node_children,
    subtree,
)
from dataframe.optimizer.expressions import _emit_replaced
from dataframe.planning.context import QueryContext
from dataframe.planning.graph import plan_forget_schema, plan_reorder
from dataframe.planning.model import AGG
from dataframe.planning.node_builders import _select_node, _with_columns_node
from dataframe.selectors import expand_all
from dataframe.trace import trace_path
from dataframe.udf import UDF_SCHEMA_ONLY
from std.collections import Dict, Optional

comptime _CALL_PREFIX = "__elementwise_call_"
comptime _FIRST_PREFIX = "__elementwise_key_"


def plan_compute_elementwise_calls(mut self: QueryContext) raises:
    """Move the elementwise user functions a grouped aggregation calls into
    a `with_columns` below it, when the aggregate table then takes every
    expression of the aggregation; otherwise it stays as written.

    Run after filters have moved, so that the functions are called on the
    same rows as before, and whether or not the plan is optimized."""
    var changed = False
    for i in range(len(self._nodes)):
        ref node = self._nodes[i]
        if (
            node.kind != AGG
            or node.left < 0
            or len(node.names) == 0
            or not _calls_elementwise(node.exprs)
        ):
            continue
        var split = _split_calls(self, i)
        if not split:
            continue
        self._nodes.append(
            _with_columns_node(
                left=self._nodes[i].left, exprs=split.value()[0].copy()
            )
        )
        self._nodes[i].exprs = split.value()[1].copy()
        self._nodes[i].left = len(self._nodes) - 1
        ref shown = split.value()[2]
        if len(shown) > 0:
            self._nodes.append(self._nodes[i].copy())
            self._nodes[i] = _select_node(
                left=len(self._nodes) - 1, exprs=shown.copy()
            )
        plan_forget_schema(self, i)
        changed = True
    if changed:
        trace_path("lazy.elementwise_calls_below_aggregate")
        plan_reorder(self)


def plan_silence_functions(mut self: QueryContext):
    """Make every user function in the plan's expressions return empty
    values of its declared type, for a run that only derives schemas."""
    for i in range(len(self._nodes)):
        for j in range(len(self._nodes[i].exprs)):
            for k in range(len(self._nodes[i].exprs[j]._nodes)):
                ref node = self._nodes[i].exprs[j]._nodes[k]
                if is_udf(node.op):
                    node.min_count |= UDF_SCHEMA_ONLY


def _calls_elementwise(exprs: List[Expr]) -> Bool:
    for e in exprs:
        for node in e._nodes:
            if _elementwise_function(node):
                return True
    return False


def _split_calls(
    self: QueryContext, index: Int
) raises -> Optional[Tuple[List[Expr], List[Expr], List[Expr]]]:
    """The calls of aggregation `index` as columns of its input, its
    expressions reading those columns, and, with a float key, the projection
    that then makes its output. None when the aggregate table would not take
    the result, or when the aggregation does not bind, which its own run then
    reports."""
    var keys = self._nodes[index].names.copy()
    try:
        # A schema run can hold a row (a select of reductions gives one),
        # on which no function may be called.
        var probe = self.copy()
        plan_silence_functions(probe)
        var input = probe._execute(self._nodes[index].left, True).clear()
        var taken = input.columns()
        var calls = List[Expr]()
        var rewritten = List[Expr]()
        var exprs = expand_all(self._nodes[index].exprs, input._columns)
        # An aggregation that does not bind raises before any call.
        _ = _bind_all(exprs, input._columns)
        for e in exprs:
            var replaced = Dict[Int, Node]()
            for j in _outer_calls(e):
                var name = _CALL_PREFIX + String(len(calls))
                while name in taken:
                    name = "_" + name
                var call = subtree(e, j)
                for k in range(len(call._nodes)):
                    # A function under a selector sees its input named as
                    # the aggregation's output, not as the column here.
                    if is_udf(call._nodes[k].op) and (
                        call._nodes[k].text.byte_length() == 0
                    ):
                        call._nodes[k].text = e._name
                calls.append(call.alias(name))
                replaced[j] = col(name)._nodes[0].copy()
            var out = List[Node]()
            _ = _emit_replaced(e._nodes, replaced, len(e._nodes) - 1, out)
            rewritten.append(count_rows_by(Expr(out^, e._name), keys[0]))
        if len(calls) == 0 or not table_supported(
            input._with_columns(calls), keys, rewritten
        ):
            return None
        # The table's float keys are canonical (-0.0 and 0.0 are one group):
        # the output shows the value of the group's first row.
        var shown = List[Expr]()
        var firsts = List[Expr]()
        for key in keys:
            if not input.column(key).dtype().is_float():
                shown.append(col(key))
                continue
            var name = _FIRST_PREFIX + String(len(firsts))
            while name in taken or _names(rewritten, name):
                name = "_" + name
            firsts.append(col(key).first().alias(name))
            shown.append(col(name).alias(key))
        if len(firsts) == 0:
            return (calls^, rewritten^, List[Expr]())
        for e in rewritten:
            shown.append(col(e._name))
        rewritten.extend(firsts^)
        return (calls^, rewritten^, shown^)
    except:
        return None


def _names(exprs: List[Expr], name: String) -> Bool:
    for e in exprs:
        if e._name == name:
            return True
    return False


def _outer_calls(expr: Expr) -> List[Int]:
    """The elementwise user functions of `expr` reached through no other
    one, whose input is made row by row from columns. A call on anything
    else (the rows a filter keeps, a window, a reduction) depends on its
    group and stays."""
    var found = List[Int]()
    var root = len(expr._nodes) - 1
    var reached = List[Bool](length=root + 1, fill=False)
    reached[root] = True
    for i in range(root, -1, -1):
        if not reached[i]:
            continue
        if _elementwise_function(expr._nodes[i]) and _computes_rows(
            subtree(expr, i)
        ):
            found.append(i)
            continue
        for child in node_children(expr._nodes[i]):
            reached[child] = True
    found.reverse()
    return found^


def _computes_rows(call: Expr) -> Bool:
    """Whether `call` is row-local apart from elementwise user functions
    and reads a column."""
    var reads = False
    for i in range(len(call._nodes)):
        ref node = call._nodes[i]
        if node.op == SELECTOR:
            return False
        reads = reads or node.op == COL
        if not _elementwise_function(node) and not _row_local(
            [Expr([node.copy()], "")]
        ):
            return False
    return reads
