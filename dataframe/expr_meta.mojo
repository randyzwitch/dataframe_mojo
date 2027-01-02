"""Questions about an expression answered from its nodes alone: no schema,
no data. `Expr.meta()` returns the namespace."""
from std.collections import Optional
from .expr import (
    CAST,
    COL,
    Expr,
    LIT_BOOL,
    LIT_FLOAT,
    LIT_INT,
    LIT_NULL,
    LIT_STRING,
    Node,
    OVER,
    OVER_GLOBAL,
    SELECTOR,
    SELECT_ALL,
    SELECT_COLS,
    SELECT_DTYPE,
    SELECT_EXCLUDE,
    SELECT_NTH,
    SELECT_REGEX,
    UNTYPED,
    WHEN,
    changes_length,
    encode_nodes,
    group_sequence_rows,
    is_expanding,
    node_children,
    row_local_nodes,
    split_names,
)
from .binding import op_name
from .planning.expression_inputs import read_names
from .optimizer.expressions import has_window


def _is_literal_op(op: Int) -> Bool:
    return (
        op == LIT_INT
        or op == LIT_FLOAT
        or op == LIT_BOOL
        or op == LIT_STRING
        or op == LIT_NULL
    )


def _listed(text: String) -> String:
    var out = String()
    var first = True
    for item in split_names(text):
        if not first:
            out += ", "
        out += item
        first = False
    return out^


def _label(node: Node) -> String:
    """One node as a line of `tree_format`."""
    var op = node.op
    if op == COL:
        return "col(" + node.text + ")"
    if op == LIT_INT:
        if node.text == UNTYPED:
            return "lit(" + String(node.integer) + ")"
        return "lit(" + String(node.integer) + ", " + node.text + ")"
    if op == LIT_FLOAT:
        if node.text == UNTYPED:
            return "lit(" + String(node.floating) + ")"
        return "lit(" + String(node.floating) + ", " + node.text + ")"
    if op == LIT_BOOL:
        return "lit(true)" if node.integer != 0 else "lit(false)"
    if op == LIT_STRING:
        return 'lit("' + node.text + '")'
    if op == LIT_NULL:
        return "lit(null, " + node.text + ")"
    if op == SELECTOR:
        var kind = node.min_count
        if kind == SELECT_ALL:
            return "all()"
        if kind == SELECT_COLS:
            return "cols(" + _listed(node.text2) + ")"
        if kind == SELECT_EXCLUDE:
            return "exclude(" + _listed(node.text2) + ")"
        if kind == SELECT_DTYPE:
            return "by_dtype(" + _listed(node.text2) + ")"
        if kind == SELECT_NTH:
            return "nth(" + String(node.integer) + ")"
        if kind == SELECT_REGEX:
            return "regex(" + node.text2 + ")"
        return "selector"
    if op == OVER:
        var label = String("over(")
        if (node.integer & OVER_GLOBAL) == 0:
            label += "partition_by=[" + _listed(node.text2) + "]"
        if node.min_count > 0:
            if (node.integer & OVER_GLOBAL) == 0:
                label += ", "
            label += "order_by=[" + _listed(node.text) + "]"
        return label + ")"
    if op == WHEN:
        return "when"
    if op == CAST:
        return "cast(" + node.text + ")"
    return op_name(op)


def _draw(expr: Expr, at: Int, depth: Int, mut out: String):
    out += String("  ") * depth + _label(expr._nodes[at]) + "\n"
    for child in node_children(expr._nodes[at]):
        _draw(expr, child, depth + 1, out)


@fieldwise_init
struct ExprMeta(Copyable):
    """Questions about an expression's structure, answered without a schema
    or data: `col("a").sum().over("g").meta().root_names()`.

    Shape questions (`is_scalar`, `is_length_preserving`,
    `is_row_separable`) raise for an expression with several outputs (a
    selector), whose outputs may differ."""

    var _expr: Expr

    def _single(self, what: String) raises:
        if self.has_multiple_outputs():
            raise Error(
                what + " is not defined for an expression with several outputs"
            )

    def eq(self, other: Expr) -> Bool:
        """Whether both expressions are the same tree with the same name."""
        return self._expr._name == other._name and encode_nodes(
            self._expr._nodes
        ) == encode_nodes(other._nodes)

    def ne(self, other: Expr) -> Bool:
        return not self.eq(other)

    def output_name(self) raises -> String:
        """The name of the column the expression produces. Raises when that
        depends on the schema: a selector names each output after the
        column it matches."""
        if self._expr._name.byte_length() == 0:
            raise Error(
                "the output name of this expression depends on the columns"
                " its selector matches"
            )
        return self._expr._name

    def root_names(self) -> List[String]:
        """The columns the expression names, in the order they appear and
        with repeats: column reads and over() partition and order keys.
        A selector's columns are known only with a schema and are not
        listed."""
        return read_names(self._expr)

    def has_multiple_outputs(self) -> Bool:
        """Whether the expression expands into one expression per matched
        column (a selector, or a struct unnest)."""
        for node in self._expr._nodes:
            if is_expanding(node.op):
                return True
        return False

    def is_column(self) -> Bool:
        """Whether the expression is a bare `col(name)`, not renamed."""
        return (
            len(self._expr._nodes) == 1
            and self._expr._nodes[0].op == COL
            and not self._expr._unaliased
        )

    def is_regex_projection(self) -> Bool:
        """Whether the expression selects the columns matching a regex."""
        for node in self._expr._nodes:
            if node.op == SELECTOR and node.min_count == SELECT_REGEX:
                return True
        return False

    def is_column_selection(self, *, allow_aliasing: Bool = False) -> Bool:
        """Whether the expression only selects columns: a column, several,
        or a selector. With `allow_aliasing`, renamed selections count."""
        if len(self._expr._nodes) != 1:
            return False
        ref node = self._expr._nodes[0]
        if node.op != COL and node.op != SELECTOR:
            return False
        if allow_aliasing:
            return True
        return not self._expr._unaliased and (
            node.op == COL or node.text.byte_length() == 0
        )

    def is_literal(self, *, allow_aliasing: Bool = False) -> Bool:
        """Whether the expression is a single literal value. With
        `allow_aliasing`, a renamed literal counts."""
        return (
            len(self._expr._nodes) == 1
            and _is_literal_op(self._expr._nodes[0].op)
            and (allow_aliasing or not self._expr._unaliased)
        )

    def is_scalar(self) raises -> Bool:
        """Whether the expression gives one value: a literal, a reduction,
        or steps over those."""
        self._single("is_scalar")
        return not group_sequence_rows(self._expr)

    def is_length_preserving(self) raises -> Bool:
        """Whether the expression gives one value per input row (a window
        does; a reduction, a literal or a filter does not)."""
        self._single("is_length_preserving")
        return group_sequence_rows(self._expr) and not changes_length(
            self._expr
        )

    def is_row_separable(self) raises -> Bool:
        """Whether each output row depends only on the same input row, so
        the expression gives the same answer evaluated over any split of
        the rows: no reduction, window, over(), row count or step that
        works on the whole column (a filter or a user's function
        included)."""
        self._single("is_row_separable")
        var local = row_local_nodes(self._expr)
        return len(local) > 0 and local[len(local) - 1]

    def has_window(self) -> Bool:
        """Whether the expression holds an over() window."""
        return has_window(self._expr)

    def undo_aliases(self) -> Expr:
        """The expression with its renames undone (`alias` and the `name()`
        operations), named as it was before the first of them. A rename
        inside an operand is undone when the operand gives the
        expression its name, as in `(col("a").alias("b") * 2)`."""
        var result = self._expr.copy()
        if result._unaliased:
            result._name = result._unaliased.value()
            result._unaliased = None
        for ref node in result._nodes:
            if node.op == SELECTOR:
                node.text = ""
        return result^

    def tree_format(self) -> String:
        """The expression as an indented tree, one node per line with its
        inputs below it; a rename shows as an `alias` line on top."""
        var out = String()
        var n = len(self._expr._nodes)
        var depth = 0
        if self._expr._unaliased:
            out += "alias(" + self._expr._name + ")\n"
            depth = 1
        if n > 0:
            _draw(self._expr, n - 1, depth, out)
        return out^
