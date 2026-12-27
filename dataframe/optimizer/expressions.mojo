"""Expression folding and common-subexpression helpers."""
from dataframe.aggregation.function import TOP_ROWS_INLINE
from dataframe.binding import (
    BoundExpr,
    bind,
)
from dataframe.storage.column import (
    Column,
)
from dataframe.dtype import (
    DataType,
    NUMERIC_DTYPES,
)
from dataframe.execution import _row_wise, _total_cast, evaluate
from dataframe.expr import (
    ADD,
    AND,
    CAST,
    CAT_PHYSICAL,
    COL,
    DIV,
    MEAN,
    MUL,
    STD,
    VAR,
    NEG,
    SUB,
    SUM,
    EQ,
    GE,
    GT,
    LE,
    LT,
    IS_NULL,
    IS_NOT_NULL,
    IS_NAN,
    IS_NOT_NAN,
    IS_FINITE,
    IS_INFINITE,
    COUNT,
    LEN,
    ROW_LEN,
    NULL_COUNT,
    MIN,
    MAX,
    FIRST,
    LAST,
    Expr,
    EXPR_GET,
    HORIZONTAL_ARGS,
    IMPLODE,
    LIT_BOOL,
    LIT_FLOAT,
    LIT_INT,
    LIT_NULL,
    LIT_STRING,
    NE,
    NOT,
    Node,
    OR,
    OVER,
    OVER_GLOBAL,
    OVER_MAPPING_MASK,
    RANK,
    SELECTOR,
    is_expanding,
    UNTYPED,
    VALUE_COUNTS,
    WHEN,
    _SCALAR_SOURCE,
    _set_node_children,
    changes_length,
    col,
    is_reduction,
    reduces_no_rows,
    is_sequence,
    is_udf,
    is_window,
    node_children,
    split_names,
    subtree,
)
from dataframe.planning.properties import (
    _expr_signature,
)
from dataframe.series import (
    Series,
)
from std.collections import (
    Dict,
    Optional,
)


def _cannot_raise(expr: Expr) -> Bool:
    """Whether evaluation is total after schema binding.

    Row locality alone does not permit removing input rows: checked arithmetic,
    casts, parsing and other partial operations can fail on a discarded row.
    Keep unknown operations behind the same evaluation boundary. Add an opcode
    here only when all of its bound implementations are total.
    """
    for node in expr._nodes:
        if not _total_op(node.op) and not _reads_codes(expr, node):
            return False
    return True


def _reads_codes(expr: Expr, node: Node) -> Bool:
    """Whether `node` reads a categorical column's codes, which every value
    has."""
    return (
        node.op == CAT_PHYSICAL
        and node.left >= 0
        and expr._nodes[node.left].op == COL
    )


def _total_op(op: Int) -> Bool:
    """Whether every bound implementation of `op` is total."""
    return op in [
        COL,
        SELECTOR,
        LIT_BOOL,
        LIT_INT,
        LIT_FLOAT,
        LIT_STRING,
        LIT_NULL,
        EQ,
        NE,
        LT,
        LE,
        GT,
        GE,
        AND,
        OR,
        NOT,
        IS_NULL,
        IS_NOT_NULL,
        IS_NAN,
        IS_NOT_NAN,
        IS_FINITE,
        IS_INFINITE,
        COUNT,
        LEN,
        ROW_LEN,
        NULL_COUNT,
        MIN,
        MAX,
        FIRST,
        LAST,
    ]


def _cannot_raise(exprs: List[Expr]) -> Bool:
    for expr in exprs:
        if not _cannot_raise(expr):
            return False
    return True


def _cannot_raise(exprs: List[Expr], input: List[Series]) -> Bool:
    """Whether evaluating `exprs` over columns typed as `input` is total.

    Some operations raise for one input type and never for another: integer
    and decimal arithmetic and sums are checked for overflow, while float
    arithmetic follows IEEE 754 and yields an infinity or NaN instead; a
    cast raises only when some source value has no target value. So an
    expression the untyped check rejects can still be total once its
    operand types are known. An expression that does not bind keeps the
    untyped answer."""
    if _cannot_raise(exprs):
        return True
    for expr in exprs:
        try:
            if not _cannot_raise(bind(expr, input, fuse=False)):
                return False
        except:
            return False
    return True


def _cannot_raise(bound: BoundExpr) -> Bool:
    """Whether every operation of a bound expression is total for the
    types it was bound to: the untyped total operations; float addition,
    subtraction, multiplication, division and negation; sums and means of
    floats; standard deviations and variances of integers or floats; and
    casts that are defined for every value (to the same type,
    between numeric types when not strict, or strict into a type that
    holds every source value). Decimal targets are excluded: a decimal
    cast can overflow its precision."""
    ref nodes = bound.expr._nodes
    for i in range(len(nodes)):
        ref node = nodes[i]
        if _total_op(node.op) or _reads_codes(bound.expr, node):
            continue
        var op = node.op
        if op == ADD or op == SUB or op == MUL or op == DIV or op == NEG:
            if not bound.dtypes[i].is_float():
                return False
            for child in [node.left, node.right]:
                if child >= 0 and not bound.dtypes[child].is_float():
                    return False
            continue
        if op == SUM or op == MEAN:
            if node.left < 0 or not bound.dtypes[node.left].is_float():
                return False
            continue
        if op == STD or op == VAR:
            # Running moments are kept in floats whatever the integer
            # or float input, and a group with too few values is null.
            if node.left < 0:
                return False
            var source = bound.dtypes[node.left]
            if not (source.is_float() or source.is_integer()):
                return False
            continue
        if op == CAST and node.left >= 0:
            var source = bound.dtypes[node.left]
            var target = bound.dtypes[i]
            if source == target:
                continue
            if (
                target.is_numeric()
                and not target.is_decimal()
                and source.is_numeric()
                and (not source.is_decimal() or target.is_float())
                and (node.integer != 1 or _total_cast(source, target))
            ):
                continue
        return False
    return True


def _same_literal(a: Node, b: Node) -> Int:
    """1 when two literal nodes hold equal values, 0 when unequal, -1
    when that is unknown (not both literals of one type, or a null)."""
    if a.op != b.op:
        return -1
    if a.op == LIT_STRING:
        return 1 if a.text == b.text else 0
    if a.op == LIT_BOOL:
        return 1 if a.integer == b.integer else 0
    if (
        a.op == LIT_INT
        and a.text != UNTYPED
        and a.text == b.text
        and a.text2 == b.text2
    ):
        return 1 if a.integer == b.integer else 0
    return -1


def _fold_constants(expr: Expr) -> Expr:
    """`expr` with its constant boolean parts evaluated: an equality of
    two literals (a projection's constant substituted into a filter,
    `_through_projection`), and AND, OR and NOT over known values, under
    SQL's three-valued logic (false AND null is false, true OR null is
    true). This allows filters to be simplified before they move."""
    ref nodes = expr._nodes
    var n = len(nodes)
    # -1 unknown, 0 false, 1 true.
    var value = List[Int](length=n, fill=-1)
    var folded = False
    for i in range(n):
        ref node = nodes[i]
        var a = value[node.left] if node.left >= 0 else -1
        var b = value[node.right] if node.right >= 0 else -1
        if node.op == LIT_BOOL:
            value[i] = 1 if node.integer != 0 else 0
            continue
        if (node.op == EQ or node.op == NE) and node.left >= 0:
            var same = _same_literal(nodes[node.left], nodes[node.right])
            if same >= 0:
                value[i] = same if node.op == EQ else 1 - same
        elif node.op == AND:
            if a == 0 or b == 0:
                value[i] = 0
            elif a == 1 and b == 1:
                value[i] = 1
            elif a == 1 or b == 1:
                folded = True
        elif node.op == OR:
            if a == 1 or b == 1:
                value[i] = 1
            elif a == 0 and b == 0:
                value[i] = 0
            elif a == 0 or b == 0:
                folded = True
        elif node.op == NOT and a >= 0:
            value[i] = 1 - a
        folded = folded or value[i] >= 0
    if not folded:
        return expr.copy()
    var out = List[Node]()
    _ = _emit_folded(nodes, value, n - 1, out)
    return Expr(out^, expr._name)


def _fold_casts(expr: Expr) raises -> Optional[Expr]:
    """`expr` with each cast of a column-free subexpression replaced by the
    literal it evaluates to, or None when there is none to fold. A cast
    that raises is left in place, so its error is raised where it was."""
    ref nodes = expr._nodes
    var replaced = Dict[Int, Node]()
    for i in range(len(nodes)):
        ref node = nodes[i]
        if node.op != CAST or node.left < 0:
            continue
        if not _column_free(expr, i):
            continue
        try:
            var no_columns = List[Series]()
            var value = evaluate(
                bind(subtree(expr, i), no_columns), no_columns, 1
            )
            var literal = _literal_node(value)
            if literal:
                replaced[i] = literal.take()
        except:
            continue
    if len(replaced) == 0:
        return None
    var out = List[Node]()
    _ = _emit_replaced(nodes, replaced, len(nodes) - 1, out)
    return Optional(Expr(out^, expr._name))


def _column_free(expr: Expr, root: Int) -> Bool:
    """Whether the subexpression at `root` reads no column, selector,
    aggregate or window: one value whatever the rows."""
    var stack: List[Int] = [root]
    while len(stack) > 0:
        var i = stack.pop()
        ref node = expr._nodes[i]
        if (
            node.op == COL
            or is_expanding(node.op)
            or is_reduction(node.op)
            or is_window(node.op)
        ):
            return False
        for child in node_children(node):
            stack.append(child)
    return True


def _literal_node(value: Series) raises -> Optional[Node]:
    """A one-row result as a typed literal node: integers, temporal values
    and decimals as `LIT_INT` (a 128-bit value's high word in `text2`),
    floats as `LIT_FLOAT`, Booleans, strings and nulls as theirs. None for
    anything else (a list, a struct, a categorical)."""
    if len(value) != 1:
        return None
    var dtype = value.dtype()
    var dtypes: List[Optional[DataType]] = [Optional(dtype)]
    if value.null_count() == 1:
        return Optional(
            Node(LIT_NULL, -1, -1, dtype.name(), 0, 0, 0, -1, "", dtypes^)
        )
    if dtype == DataType.BOOL:
        return Optional(
            Node(
                LIT_BOOL,
                -1,
                -1,
                "",
                Int64(1) if value.get(0).bool() else Int64(0),
                0,
                0,
                -1,
                "",
                List[Optional[DataType]](),
            )
        )
    if dtype == DataType.STRING:
        return Optional(
            Node(
                LIT_STRING,
                -1,
                -1,
                value.get(0).string(),
                0,
                0,
                0,
                -1,
                "",
                List[Optional[DataType]](),
            )
        )
    if dtype.is_categorical() or dtype.is_nested():
        return None
    if value._data.isa[Column[Int128]]() or value._data.isa[Column[UInt128]]():
        var raw: Int128
        if dtype == DataType.UINT128:
            raw = value._data[Column[UInt128]]._get(0).cast[DType.int128]()
        else:
            raw = value._data[Column[Int128]]._get(0)
        var low = Int64(UInt64(UInt128(raw) & UInt128(0xFFFFFFFFFFFFFFFF)))
        var high = Int64(raw >> 64)
        return Optional(
            Node(LIT_INT, -1, -1, "", low, 0, 0, -1, String(high), dtypes^)
        )
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if value._data.isa[Column[Scalar[D]]]():
            var x = value._data[Column[Scalar[D]]]._get(0)
            comptime if D.is_floating_point():
                return Optional(
                    Node(
                        LIT_FLOAT,
                        -1,
                        -1,
                        "",
                        0,
                        x.cast[DType.float64](),
                        0,
                        -1,
                        "",
                        dtypes^,
                    )
                )
            else:
                return Optional(
                    Node(
                        LIT_INT,
                        -1,
                        -1,
                        "",
                        x.cast[DType.int64](),
                        0,
                        0,
                        -1,
                        "",
                        dtypes^,
                    )
                )
    return None


def _shared_text(expr: Expr, root: Int) -> Optional[String]:
    """The text of the subexpression of `expr` at node `root` when common
    subexpression elimination may compute it once: row-local, reading a
    column, and more than a column or a literal; None otherwise."""
    var op = expr._nodes[root].op
    if (
        op == COL
        or op == LIT_INT
        or op == LIT_FLOAT
        or op == LIT_BOOL
        or op == LIT_STRING
        or op == LIT_NULL
        or is_expanding(op)
        # A horizontal reduction's input list is evaluated by the reduction
        # above it, never as a column of its own.
        or op == HORIZONTAL_ARGS
    ):
        return None
    var part = subtree(expr, root)
    var reads = False
    for node in part._nodes:
        # Row-local only (`_row_local`): no reduction or window.
        if (
            is_expanding(node.op)
            or node.op == OVER
            or is_reduction(node.op)
            or is_window(node.op)
        ):
            return None
        reads = reads or node.op == COL
    if not reads:
        return None
    part._name = String()
    return _expr_signature(part)


def count_shared(
    expr: Expr,
    i: Int,
    short: Bool,
    mut every_row: Dict[String, Int],
    mut seen: Dict[String, Int],
):
    """Count each subexpression of `expr` under node `i` that common
    subexpression elimination may compute once (`_shared_text`): in
    `seen` every occurrence, in `every_row` those evaluated on every row.

    A conditional evaluates its branches only on the rows that take them,
    and a conjunction may skip its later operands, so an occurrence there
    (`short`) may never be evaluated on a row where it would raise. One
    computed once for every row is safe only when some occurrence is
    evaluated on every row anyway. A reduction or window evaluates its
    input on every row whatever conditional holds its result."""
    var text = _shared_text(expr, i)
    if text:
        seen[text.value()] = seen.get(text.value(), 0) + 1
        if not short:
            every_row[text.value()] = every_row.get(text.value(), 0) + 1
    ref node = expr._nodes[i]
    var below = short
    if is_reduction(node.op) or is_window(node.op) or node.op == OVER:
        below = False
    var first = True
    for child in node_children(node):
        var conditional = (
            node.op == WHEN or node.op == AND or node.op == OR
        ) and not first
        count_shared(expr, child, below or conditional, every_row, seen)
        first = False


def _emit_shared(
    expr: Expr,
    i: Int,
    seen: Dict[String, Int],
    mut names: Dict[String, String],
    mut shared: List[Expr],
    taken: List[String],
    mut out: List[Node],
) raises -> Int:
    """Append node `i` of `expr` to `out` after its inputs, a subexpression
    `seen` more than once as a read of the hidden column computing it
    (added to `shared` the first time); its index in `out`."""
    var text = _shared_text(expr, i)
    if text and seen.get(text.value(), 0) > 1:
        if text.value() not in names:
            var name = "__cse_" + String(len(shared))
            while name in taken:
                name = "_" + name.copy()
            names[text.value()] = name
            shared.append(subtree(expr, i).alias(name))
        out.append(col(names[text.value()])._nodes[0].copy())
        return len(out) - 1
    var copy = expr._nodes[i].copy()
    var children = node_children(copy)
    for k in range(len(children)):
        children[k] = _emit_shared(
            expr, children[k], seen, names, shared, taken, out
        )
    _set_node_children(copy, children)
    out.append(copy^)
    return len(out) - 1


def _emit_replaced(
    nodes: List[Node], replaced: Dict[Int, Node], i: Int, mut out: List[Node]
) raises -> Int:
    """Append node `i` to `out` after its inputs, a folded subexpression as
    its literal; its index in `out`."""
    if i in replaced:
        out.append(replaced[i].copy())
        return len(out) - 1
    var copy = nodes[i].copy()
    var children = node_children(copy)
    for k in range(len(children)):
        children[k] = _emit_replaced(nodes, replaced, children[k], out)
    _set_node_children(copy, children)
    out.append(copy^)
    return len(out) - 1


def _emit_folded(
    nodes: List[Node], value: List[Int], i: Int, mut out: List[Node]
) -> Int:
    """Append node `i` of a folded expression to `out` after its inputs,
    a known value as a literal and an AND (OR) with a true (false) input
    as its other input; its index in `out`."""
    if value[i] >= 0:
        out.append(
            Node(
                LIT_BOOL,
                -1,
                -1,
                "",
                Int64(value[i]),
                0,
                0,
                -1,
                "",
                List[Optional[DataType]](),
            )
        )
        return len(out) - 1
    ref node = nodes[i]
    if node.op == AND or node.op == OR:
        var identity = 1 if node.op == AND else 0
        if value[node.left] == identity:
            return _emit_folded(nodes, value, node.right, out)
        if value[node.right] == identity:
            return _emit_folded(nodes, value, node.left, out)
    var copy = node.copy()
    var children = node_children(copy)
    for k in range(len(children)):
        children[k] = _emit_folded(nodes, value, children[k], out)
    _set_node_children(copy, children)
    out.append(copy^)
    return len(out) - 1


def top_rows_filter(expr: Expr) -> Bool:
    """Whether `expr` keeps each partition's first k rows by ordinal rank:
    `col(v).rank("ordinal").over(keys) <= k` (or `< k`), its partitions
    named keys, k small enough for a partition's state to hold its k best
    rows. A filter of that shape needs only those rows, not every row's
    rank."""
    var n = len(expr._nodes)
    if n == 0:
        return False
    ref compare = expr._nodes[n - 1]
    if (compare.op != LE and compare.op != LT) or compare.left < 0:
        return False
    if compare.right < 0 or expr._nodes[compare.right].op != LIT_INT:
        return False
    # At most `TOP_ROWS_INLINE` rows a partition: the k best are held in
    # the partition's own state.
    var k = Int(expr._nodes[compare.right].integer)
    if k - Int(compare.op == LT) > TOP_ROWS_INLINE:
        return False
    ref over = expr._nodes[compare.left]
    if over.op != OVER or over.left < 0:
        return False
    if (over.integer & OVER_GLOBAL) != 0 or (
        over.integer & OVER_MAPPING_MASK
    ) != 0:
        return False
    var keys = 0
    for name in split_names(over.text2):
        if name.byte_length() == 0:
            return False
        keys += 1
    if keys == 0:
        return False
    ref rank = expr._nodes[over.left]
    return (
        rank.op == RANK
        and rank.text == "ordinal"
        and rank.left >= 0
        and expr._nodes[rank.left].op == COL
    )


def shared_partition_keys(exprs: List[Expr]) -> List[String]:
    """The partition keys every window of `exprs` partitions by, in the
    order the first window names them; empty unless every expression is
    row-local outside its over() windows and every window partitions by
    named keys (none over all rows, none mapping results back by join or
    explode). Rows that differ on these keys are in different partitions
    of every window."""
    var shared = List[String]()
    var found = False
    for expr in exprs:
        var n = len(expr._nodes)
        if n == 0:
            continue
        # Nodes reached from the root without passing an over(): their
        # value at a row may depend only on that row.
        var outside = List[Bool](length=n, fill=False)
        outside[n - 1] = True
        for i in range(n - 1, -1, -1):
            ref node = expr._nodes[i]
            if node.op == OVER:
                if (node.integer & OVER_GLOBAL) != 0 or (
                    node.integer & OVER_MAPPING_MASK
                ) != 0:
                    return List[String]()
                var keys = List[String]()
                for name in split_names(node.text2):
                    if name.byte_length() == 0:
                        # A column named by the empty string reads like
                        # no key at all to the partitioned sink.
                        return List[String]()
                    keys.append(name)
                if not found:
                    shared = keys^
                    found = True
                else:
                    var kept = List[String]()
                    for name in shared:
                        if name in keys:
                            kept.append(name)
                    shared = kept^
                if len(shared) == 0:
                    return List[String]()
            elif outside[i]:
                if (
                    is_reduction(node.op)
                    or is_sequence(node.op)
                    or is_window(node.op)
                    or node.op == IMPLODE
                    or node.op == _SCALAR_SOURCE
                ):
                    return List[String]()
            for child in node_children(node):
                if child >= i:
                    # Not a tree in evaluation order: not split.
                    return List[String]()
                if node.op != OVER and outside[i]:
                    outside[child] = True
    return shared^ if found else List[String]()


def has_window(expr: Expr) -> Bool:
    """Whether `expr` holds an over() window."""
    for node in expr._nodes:
        if node.op == OVER:
            return True
    return False


def outer_windows(expr: Expr) -> Optional[List[Int]]:
    """The over() nodes of `expr` reached from its root through no other
    over(), in node order. None when a node reached that way is not
    row-local (a reduction, a sequence, a window function without an
    over()), when a selector names columns not yet known, or when the
    nodes are not a tree in evaluation order: then the expression's
    windows cannot be computed apart from the rest of it."""
    var found = List[Int]()
    var n = len(expr._nodes)
    if n == 0:
        return found^
    var outside = List[Bool](length=n, fill=False)
    outside[n - 1] = True
    for i in range(n - 1, -1, -1):
        ref node = expr._nodes[i]
        if is_expanding(node.op):
            return None
        if not outside[i]:
            continue
        if node.op == OVER:
            found.append(i)
            continue
        if (
            is_reduction(node.op)
            or is_sequence(node.op)
            or is_window(node.op)
            or node.op == IMPLODE
            or node.op == _SCALAR_SOURCE
        ):
            return None
        for child in node_children(node):
            if child >= i:
                return None
            outside[child] = True
    found.reverse()
    return found^


def row_steps_over_windows(expr: Expr) -> Optional[Tuple[List[Int], Bool]]:
    """The over()s, window functions and sequence steps of `expr` reached
    from its root through no other of them, in node order, and whether one
    that is not an over() has a row-wise step above it. None when some step
    may return another number of rows than it reads or one value, calls a
    user's function, or names columns not yet known, or the nodes are not
    a tree in evaluation order: these steps cannot then be columns of their
    own."""
    var found = List[Int]()
    var above = False
    var n = len(expr._nodes)
    if n == 0:
        return None
    # By node, whether it has a value per row.
    var rows = List[Bool](capacity=n)
    for i in range(n):
        ref node = expr._nodes[i]
        if (
            is_expanding(node.op)
            or node.op == _SCALAR_SOURCE
            or is_udf(node.op)
        ):
            return None
        var per_row = node.op == COL or node.op == OVER
        for child in node_children(node):
            if child < 0 or child >= i:
                return None
            per_row = per_row or rows[child]
        rows.append(per_row and not is_reduction(node.op))
    var outside = List[Bool](length=n, fill=False)
    outside[n - 1] = True
    # Reached through a reduction: its steps make no row of the result.
    var reduced = List[Bool](length=n, fill=False)
    for i in range(n - 1, -1, -1):
        ref node = expr._nodes[i]
        if not outside[i]:
            continue
        if node.op == OVER or is_window(node.op):
            if (
                is_reduction(node.op)
                or not rows[i]
                or changes_length(subtree(expr, i))
            ):
                return None
            found.append(i)
            if node.op != OVER:
                above = above or (i < n - 1 and not reduced[i])
            continue
        for child in node_children(node):
            outside[child] = True
            reduced[child] = (
                reduced[child] or reduced[i] or is_reduction(node.op)
            )
    found.reverse()
    return Tuple(found^, above)


def computed_window_inputs(expr: Expr) -> List[Int]:
    """The inputs of the window function at the root of `expr` that are
    row-wise steps on columns, rather than columns or literals."""
    var found = List[Int]()
    ref root = expr._nodes[len(expr._nodes) - 1]
    if root.op == OVER or is_sequence(root.op):
        return found^
    for child in node_children(root):
        var input = subtree(expr, child)
        if len(input._nodes) == 1:
            continue
        var reads = False
        var local = True
        for node in input._nodes:
            reads = reads or node.op == COL
            local = local and (node.op == COL or _row_wise(node.op))
        if reads and local:
            found.append(child)
    return found^


def outer_reductions(expr: Expr) -> Optional[Tuple[List[Int], Bool]]:
    """The reductions of `expr` over all of its input's rows: the reduction
    nodes reached from its root through no over() and no other reduction,
    in node order, and whether the expression has a value per row outside
    them (it reads a column or a window there). None when a node reached
    that way is a sequence, a window function without an over(), or a
    selector, or the nodes are not a tree in evaluation order."""
    var found = List[Int]()
    var rows = False
    var n = len(expr._nodes)
    if n == 0:
        return Tuple(found^, rows)
    if reduces_no_rows(expr):
        # A reduction of a literal reads no row of the input.
        return None
    var outside = List[Bool](length=n, fill=False)
    outside[n - 1] = True
    for i in range(n - 1, -1, -1):
        ref node = expr._nodes[i]
        if is_expanding(node.op):
            return None
        if not outside[i]:
            continue
        if node.op == OVER:
            rows = True
            continue
        if node.op == COL:
            rows = True
        if is_reduction(node.op):
            if (
                node.op == VALUE_COUNTS
                or node.op == EXPR_GET
                or node.op == IMPLODE
            ):
                # Not one value per input: a list, or a value per row.
                return None
            found.append(i)
            continue
        if (
            is_sequence(node.op)
            or is_window(node.op)
            or node.op == _SCALAR_SOURCE
        ):
            return None
        for child in node_children(node):
            if child >= i:
                return None
            outside[child] = True
    found.reverse()
    return Tuple(found^, rows)
