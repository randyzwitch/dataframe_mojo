"""Order enum values by their declared categories inside expressions.

An expression reads an enum column as its labels, which order alphabetically.
An enum's codes follow the declared order, so operations that order values are
rewritten to read the codes: `s < "L"` compares codes with the code of "L",
`s.rank()` ranks codes, and `s.max()` takes the largest code, which
CAT_LABELS turns back into the enum. The rewrite needs the columns' types, so
it runs where selectors expand (`selectors.expand`), and over a lazy plan's
expressions before they are planned (`plan_order_enums`).
"""
from std.collections import Optional

from dataframe.binding import bind
from dataframe.dtype import DataType
from dataframe.expr import (
    ARG_MAX,
    ARG_MIN,
    BACKWARD_FILL,
    CAST,
    CAT_LABELS,
    CAT_PHYSICAL,
    COL,
    CUM_MAX,
    CUM_MIN,
    DROP_NULLS,
    EXPR_ARG_SORT,
    EXPR_BOTTOM_K,
    EXPR_BOTTOM_K_BY,
    EXPR_FILTER,
    EXPR_GATHER,
    EXPR_GET,
    EXPR_MAX_BY,
    EXPR_MIN_BY,
    EXPR_REVERSE,
    EXPR_SLICE,
    EXPR_SORT,
    EXPR_SORT_BY,
    EXPR_TOP_K,
    EXPR_TOP_K_BY,
    EXPR_UNIQUE,
    FILL_NULL,
    FIRST,
    FORWARD_FILL,
    GE,
    GT,
    HORIZONTAL,
    HORIZONTAL_ARGS,
    H_MAX,
    H_MIN,
    IMPLODE,
    LAST,
    LE,
    LIST_GET,
    LIST_MAX,
    LIST_MIN,
    LIT_NULL,
    LIT_STRING,
    LT,
    MAX,
    MIN,
    OVER,
    OVER_JOIN,
    RANK,
    SHIFT,
    STRUCT_PACK,
    WHEN,
    Expr,
    Node,
    _node,
    _set_node_children,
    is_udf,
    lit,
    node_children,
    null,
    subtree,
)
from dataframe.series import Series


def _compares(op: Int) -> Bool:
    return op == LT or op == LE or op == GT or op == GE


def _ranks_input(op: Int) -> Bool:
    """Operations whose left input is only a sort key."""
    return op == ARG_MIN or op == ARG_MAX or op == RANK or op == EXPR_ARG_SORT


def _has_sort_key(op: Int) -> Bool:
    """Operations whose right input is a sort key for the left one."""
    return (
        op == EXPR_SORT_BY
        or op == EXPR_TOP_K_BY
        or op == EXPR_BOTTOM_K_BY
        or op == EXPR_MAX_BY
        or op == EXPR_MIN_BY
    )


def _list_extreme(op: Int) -> Bool:
    return op == LIST_MIN or op == LIST_MAX


def _horizontal_extreme(node: Node) -> Bool:
    return (node.op == HORIZONTAL or node.op == HORIZONTAL_ARGS) and (
        node.integer == H_MIN or node.integer == H_MAX
    )


def _picks_by_order(node: Node) -> Bool:
    """Operations that return input values chosen or placed by their order."""
    return (
        node.op == MIN
        or node.op == MAX
        or node.op == CUM_MIN
        or node.op == CUM_MAX
        or node.op == EXPR_SORT
        or node.op == EXPR_TOP_K
        or node.op == EXPR_BOTTOM_K
        or _horizontal_extreme(node)
    )


def orders_values(expr: Expr) -> Bool:
    """Whether some operation of `expr` depends on how values order."""
    for node in expr._nodes:
        if (
            _compares(node.op)
            or _ranks_input(node.op)
            or _has_sort_key(node.op)
            or _picks_by_order(node)
            or _list_extreme(node.op)
        ):
            return True
    return False


def _value_inputs(node: Node) -> List[Int]:
    """The inputs whose values are the node's values, for an operation that
    only picks or moves them; empty for any other."""
    var op = node.op
    if op == WHEN:
        if node.extra >= 0:
            return [node.right, node.extra]
        return [node.right]
    if op == FILL_NULL:
        return [node.left, node.right]
    if _horizontal_extreme(node):
        if node.right >= 0:
            return [node.left, node.right]
        return [node.left]
    if op == OVER and (node.integer & OVER_JOIN) != 0:
        # Each row holds its partition's values as a list.
        return List[Int]()
    if (
        _picks_by_order(node)
        or op == FIRST
        or op == LAST
        or op == SHIFT
        or op == FORWARD_FILL
        or op == BACKWARD_FILL
        or op == OVER
        or op == DROP_NULLS
        or op == EXPR_FILTER
        or op == EXPR_SLICE
        or op == EXPR_GATHER
        or op == EXPR_GET
        or op == EXPR_UNIQUE
        or op == EXPR_REVERSE
        or _has_sort_key(op)
    ):
        return [node.left]
    return List[Int]()


def order_enums(expr: Expr, columns: List[Series]) raises -> Expr:
    """`expr`, its selectors expanded, with each operation that orders the
    values of an enum reading their codes. Unchanged when it has none."""
    if not orders_values(expr):
        return expr.copy()
    var rewrite = _Rewrite(expr, columns)
    if not rewrite.reads_enum:
        return expr.copy()
    _ = rewrite.labels(len(expr._nodes) - 1)
    return Expr(rewrite.out.copy(), expr._name)


struct _Rewrite:
    var expr: Expr
    var columns: List[Series]
    # Per node: the enum its values belong to, if any.
    var enums: List[Optional[DataType]]
    # Per node: a String or null literal, or a choice among them, which
    # joins the enum it meets.
    var literal: List[Bool]
    # Per node: whether its values were chosen by their order, so that it
    # must be computed from codes.
    var ordered: List[Bool]
    var reads_enum: Bool
    var out: List[Node]

    def __init__(out self, expr: Expr, columns: List[Series]) raises:
        self.expr = expr.copy()
        self.columns = columns.copy()
        self.enums = List[Optional[DataType]]()
        self.literal = List[Bool]()
        self.ordered = List[Bool]()
        self.reads_enum = False
        self.out = List[Node]()
        for i in range(len(expr._nodes)):
            var node = expr._nodes[i].copy()
            if (
                _list_extreme(node.op)
                and expr._nodes[node.left].op == IMPLODE
                and self.enums[expr._nodes[node.left].left]
            ):
                # The extreme of an imploded enum is that of its values.
                node = _node(
                    MIN if node.op == LIST_MIN else MAX,
                    expr._nodes[node.left].left,
                )
                self.expr._nodes[i] = node.copy()
            var found = Optional[DataType]()
            var literal = node.op == LIT_STRING or node.op == LIT_NULL
            var ordered = False
            if node.op == COL:
                for column in columns:
                    if column.name() == node.text:
                        if column.dtype().is_enum():
                            found = column.dtype()
                        break
            elif (
                _list_extreme(node.op) or node.op == LIST_GET
            ) and expr._nodes[node.left].op == COL:
                # An element of a list column of enums.
                for column in columns:
                    if column.name() == expr._nodes[node.left].text:
                        if column.dtype().is_list():
                            if column.dtype().inner().is_enum():
                                found = column.dtype().inner()
                        break
            elif node.op == CAST or node.op == CAT_LABELS or is_udf(node.op):
                if len(node.dtypes) > 0 and node.dtypes[0]:
                    if node.dtypes[0].value().is_enum():
                        found = node.dtypes[0].value()
            else:
                var inputs = _value_inputs(node)
                literal = literal or len(inputs) > 0
                var mixed = False
                for v in inputs:
                    ordered = ordered or self.ordered[v]
                    if self.literal[v]:
                        continue
                    literal = False
                    if not self.enums[v]:
                        mixed = True
                    elif found and found.value() != self.enums[v].value():
                        if _horizontal_extreme(node):
                            raise _different(
                                found.value(), self.enums[v].value()
                            )
                        mixed = True
                    else:
                        found = self.enums[v].copy()
                if mixed:
                    found = None
                ordered = Bool(found) and (ordered or _picks_by_order(node))
            self.reads_enum = self.reads_enum or Bool(found)
            self.enums.append(found^)
            self.literal.append(literal)
            self.ordered.append(ordered)

    def labels(mut self, at: Int) raises -> Int:
        """Copy the subtree at `at`, its values as the expression reads them.
        Returns the copy's root."""
        if self.ordered[at]:
            var dtype = self.enums[at].value().copy()
            var codes = self.codes(at, dtype)
            self.out.append(_node(CAT_LABELS, codes, dtypes=[Optional(dtype^)]))
            return len(self.out) - 1
        var node = self.expr._nodes[at].copy()
        if _compares(node.op) and (
            self.enums[node.left] or self.enums[node.right]
        ):
            var dtype = (
                self.enums[node.left] if self.enums[node.left] else self.enums[
                    node.right
                ]
            ).value()
            node.left = self.codes(node.left, dtype)
            node.right = self.codes(node.right, dtype)
        else:
            var children = node_children(node)
            for k in range(len(children)):
                if (_ranks_input(node.op) and k == 0) or (
                    _has_sort_key(node.op) and k == 1
                ):
                    children[k] = self.sort_key(children[k])
                else:
                    children[k] = self.labels(children[k])
            _set_node_children(node, children)
        self.out.append(node^)
        return len(self.out) - 1

    def sort_key(mut self, at: Int) raises -> Int:
        """The subtree at `at`, read only for its order: an enum's codes,
        also as the fields of a struct of several keys."""
        if self.enums[at]:
            var dtype = self.enums[at].value().copy()
            return self.codes(at, dtype)
        if self.expr._nodes[at].op != STRUCT_PACK:
            return self.labels(at)
        var node = self.expr._nodes[at].copy()
        var children = node_children(node)
        for k in range(len(children)):
            children[k] = self.sort_key(children[k])
        _set_node_children(node, children)
        self.out.append(node^)
        return len(self.out) - 1

    def codes(mut self, at: Int, dtype: DataType) raises -> Int:
        """The subtree at `at` as codes of the enum `dtype`."""
        var node = self.expr._nodes[at].copy()
        if node.op == LIT_STRING:
            self.out.append(_code_literal(node.text, dtype))
            return len(self.out) - 1
        if node.op == LIT_NULL:
            self.out.append(null(dtype.code_type())._nodes[0].copy())
            return len(self.out) - 1
        if self.enums[at] and self.enums[at].value() != dtype:
            raise _different(dtype, self.enums[at].value())
        if not self.enums[at] and not self.literal[at]:
            # Strings take the enum's order, so each must be a category.
            var strings = self.labels(at)
            var bound = bind(
                subtree(Expr(self.out.copy(), ""), strings), self.columns
            )
            var other = bound.dtypes[len(bound.dtypes) - 1]
            if other != DataType.STRING or (
                node.op == COL and self._categorical(node.text)
            ):
                raise Error(
                    "cannot order "
                    + dtype.name()
                    + " values against "
                    + (
                        "categorical" if other
                        == DataType.STRING else other.name()
                    )
                )
            self.out.append(
                _node(
                    CAST,
                    strings,
                    text=dtype.name(),
                    integer=1,
                    dtypes=[Optional(dtype)],
                )
            )
            self.out.append(_node(CAT_PHYSICAL, len(self.out) - 1))
            return len(self.out) - 1
        if node.op == CAT_LABELS:
            return self.labels(node.left)
        var values = _value_inputs(node)
        if len(values) == 0:
            _ = self.labels(at)
            self.out.append(_node(CAT_PHYSICAL, len(self.out) - 1))
            return len(self.out) - 1
        # The values move the same way as codes.
        var children = node_children(node)
        for k in range(len(children)):
            if children[k] in values:
                children[k] = self.codes(children[k], dtype)
            elif _has_sort_key(node.op):
                children[k] = self.sort_key(children[k])
            else:
                children[k] = self.labels(children[k])
        _set_node_children(node, children)
        self.out.append(node^)
        return len(self.out) - 1

    def _categorical(self, name: String) -> Bool:
        for column in self.columns:
            if column.name() == name:
                return column.dtype().is_categorical()
        return False


def _different(first: DataType, second: DataType) -> Error:
    return Error(
        "cannot order enums with different categories: "
        + first.name()
        + " and "
        + second.name()
    )


def _code_literal(label: String, dtype: DataType) raises -> Node:
    """The code of `label`, typed as the enum's codes read."""
    var dictionary = dtype.dictionary()
    for code in range(len(dictionary[])):
        if dictionary[].get(code) == label:
            var type = dtype.code_type()
            if type == DataType.UINT8:
                return lit(UInt8(code))._nodes[0].copy()
            if type == DataType.UINT16:
                return lit(UInt16(code))._nodes[0].copy()
            return lit(UInt32(code))._nodes[0].copy()
    raise Error(
        "'" + label + "' is not one of the categories of " + dtype.name()
    )
