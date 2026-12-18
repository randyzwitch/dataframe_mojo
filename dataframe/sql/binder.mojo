"""Turn a parsed SQL query into a LazyFrame.

Names resolve against the query's tables, without regard to case, and each
clause becomes the lazy operation a hand-written query would use. Running the
query is then no different from running that one.

An aggregating query is built in two steps. The grouping keys and every
aggregate, wherever it appears, are computed first. SELECT, HAVING and ORDER
BY are then bound over those results: a subexpression equal to a key or an
aggregate reads its column.
"""
from std.collections import Dict

from dataframe.binding import bind as bind_types
from dataframe.dtype import DataType
from dataframe.expr import (
    Expr,
    QUOTIENT,
    REMAINDER,
    coalesce,
    col,
    concat_str,
    lit,
    max_horizontal,
    min_horizontal,
    null,
    when,
)
from dataframe.frame import DataFrame
from dataframe.lazy_api import (
    LazyFrame,
    scan_csv,
    scan_ipc,
    scan_ndjson,
    scan_parquet,
)
from dataframe.row_expressions import len as row_count
from dataframe.series import Series
from dataframe.sql.ast import (
    BETWEEN,
    BINARY,
    BOOL_LITERAL,
    CALL,
    CASE,
    CAST,
    COLUMN,
    DATE_LITERAL,
    EXISTS,
    INTERVAL_LITERAL,
    IN_LIST,
    IN_QUERY,
    IS_BOOL,
    IS_NULL,
    LIKE,
    LIST_LITERAL,
    NAMED_TABLE,
    NULL_LITERAL,
    NUMBER_LITERAL,
    OrderKey,
    SCALAR_QUERY,
    SELECT_QUERY,
    STAR,
    STRING_LITERAL,
    SUBSCRIPT,
    SqlExpr,
    SqlTree,
    TABLE_JOIN,
    TABLE_QUERY,
    TIMESTAMP_LITERAL,
    TUPLE,
    UNARY,
    VALUES_QUERY,
    COMPARE_QUERY,
)
from dataframe.sql.functions import (
    cast_to,
    date_part,
    is_aggregate,
    like_expression,
    replacement_text,
    truncation,
    type_named,
    unary_function,
)
from dataframe.sql.parser import parse_query
from dataframe.sql.tokens import sql_error
from dataframe.storage.column import Column

# What a bound expression is. Literals take the type of what they meet, so
# they stay recognizable until then.
comptime _VALUE = 0
comptime _NULL = 1
comptime _TEXT = 2
comptime _INTEGER = 3
comptime _DECIMAL = 4

comptime _ROW = "__sql_row"
"""The column of the one row a query without FROM selects from."""


def sql(query: String, frames: Dict[String, LazyFrame]) raises -> LazyFrame:
    """Plan a SQL query over named frames. Nothing runs until `collect`.

    The query is a SELECT whose FROM names one of `frames`, a file (as
    `'events.parquet'` or `read_csv('events.csv')`), a subquery, or a WITH
    query. Names match without regard to case.

    Values follow SQL rather than this library's methods: the sum of no rows
    is null, ORDER BY puts nulls last unless told NULLS FIRST, and a float
    cast to an integer is rounded. Integer arithmetic keeps the types of its
    inputs and raises on overflow; cast an input to a wider type to avoid it,
    as in `sum(x::HUGEINT)`.

    Errors in the query name their line and column. Forms the library does
    not run yet, such as joins and window functions, raise an error naming
    the form.
    """
    var binder = _Binder(parse_query(query), frames)
    return binder.query(binder.tree.root)


def sql(query: String, frames: Dict[String, DataFrame]) raises -> LazyFrame:
    """Plan a SQL query over named DataFrames; see the LazyFrame overload."""
    var lazy = Dict[String, LazyFrame]()
    for entry in frames.items():
        lazy[entry.key] = entry.value.lazy()
    return sql(query, lazy)


def sql(query: String) raises -> LazyFrame:
    """Plan a SQL query that reads only files or literals, such as
    `SELECT count(*) FROM 'events.parquet'`."""
    return sql(query, Dict[String, LazyFrame]())


@fieldwise_init
struct _Bound(Copyable):
    """An expression, and for a literal its kind and text."""

    var expr: Expr
    var kind: Int
    var text: String

    def __init__(out self, var expr: Expr):
        self.expr = expr^
        self.kind = _VALUE
        self.text = ""


@fieldwise_init
struct _Output(Copyable):
    """A result column: its label and its expression in the tree."""

    var label: String
    var expr: Int


struct _Scope(Copyable):
    """What names mean in one clause."""

    var table: String
    """The name that may qualify a column."""
    var names: List[String]
    """The table's columns."""
    var empty: DataFrame
    """The rows expressions read, without any rows: their types come from
    evaluating them over it."""
    var outputs: List[_Output]
    """The SELECT list, whose aliases other clauses may use."""
    var clause: String
    """Where aggregates are refused, for the error; empty where they are
    read from `computed`."""
    var computed: Dict[String, String]
    """Columns holding grouping keys and aggregates, by signature."""

    def __init__(out self, var table: String, var empty: DataFrame):
        self.table = table^
        self.names = empty.columns()
        self.empty = empty^
        self.outputs = List[_Output]()
        self.clause = "SELECT"
        self.computed = Dict[String, String]()

    def within(self, clause: String) -> Self:
        var out = self.copy()
        out.clause = clause
        return out^


struct _Binder(Movable):
    var tree: SqlTree
    var frames: Dict[String, LazyFrame]
    var common_names: List[String]
    """WITH queries in scope, the innermost last."""
    var common: List[LazyFrame]
    var expanding: List[String]
    """Aliases being replaced by their expressions, to stop one that refers
    to itself."""

    def __init__(out self, var tree: SqlTree, frames: Dict[String, LazyFrame]):
        self.tree = tree^
        self.frames = frames.copy()
        self.common_names = List[String]()
        self.common = List[LazyFrame]()
        self.expanding = List[String]()

    def error(self, at: Int, message: String) -> Error:
        return sql_error(self.tree.sql, at, message)

    def unsupported(self, at: Int, what: String) -> Error:
        return self.error(at, what + " not supported yet")

    def start(self, expr: Int) -> Int:
        return self.tree.exprs[expr].start

    # Queries --------------------------------------------------------------

    def query(mut self, index: Int) raises -> LazyFrame:
        var query = self.tree.queries[index].copy()
        var outside = len(self.common)
        for common in query.common_tables:
            var frame = self.query(common.query)
            self.common.append(
                self.renamed(frame, common.column_aliases, common.start)
            )
            self.common_names.append(common.name)
        if query.kind == VALUES_QUERY:
            raise self.unsupported(query.start, "VALUES is")
        if query.kind != SELECT_QUERY:
            raise self.unsupported(query.start, query.operator.upper() + " is")
        var out = self.select(index)
        while len(self.common) > outside:
            _ = self.common.pop()
            _ = self.common_names.pop()
        return out^

    def renamed(
        self, frame: LazyFrame, names: List[String], at: Int
    ) raises -> LazyFrame:
        """`frame` with its first columns renamed, as `t(a, b)` does."""
        if len(names) == 0:
            return frame.copy()
        var columns = frame.columns()
        if len(names) > len(columns):
            raise self.error(
                at,
                "there are "
                + String(len(names))
                + " column names for "
                + String(len(columns))
                + " columns",
            )
        var exprs = List[Expr]()
        for i in range(len(columns)):
            exprs.append(
                col(columns[i]).alias(
                    names[i] if i < len(names) else columns[i]
                )
            )
        return frame.select_exprs(exprs)

    def table(mut self, index: Int) raises -> Tuple[LazyFrame, String]:
        """The frame a FROM clause reads, and the name that qualifies its
        columns."""
        var table = self.tree.tables[index].copy()
        var alias = table.alias.copy()
        var frame: LazyFrame
        if table.kind == TABLE_JOIN:
            raise self.unsupported(table.start, "joins are")
        if table.kind == TABLE_QUERY:
            frame = self.query(table.query)
        elif table.kind == NAMED_TABLE:
            frame = self.named_table(table.name, table.start)
            if alias == "":
                alias = table.name
        else:
            frame = self.file(table.name, table.args, table.start)
        return (self.renamed(frame, table.column_aliases, table.start), alias^)

    def named_table(self, name: String, at: Int) raises -> LazyFrame:
        var folded = name.lower()
        for i in range(len(self.common) - 1, -1, -1):
            if self.common_names[i].lower() == folded:
                return self.common[i].copy()
        if name in self.frames:
            return self.frames[name].copy()
        var known = String("")
        for entry in self.frames.items():
            if entry.key.lower() == folded:
                return entry.value.copy()
            known += (", " if known else "") + entry.key
        raise self.error(
            at,
            "there is no table named '"
            + name
            + "'"
            + ("; the tables are " + known if known else ""),
        )

    def file(
        self, function: String, args: List[Int], at: Int
    ) raises -> LazyFrame:
        """A table function that reads a file or a glob of files."""
        if len(args) != 1:
            raise self.error(
                at, function + " takes one file name; options are not supported"
            )
        ref arg = self.tree.exprs[args[0]]
        if arg.kind != STRING_LITERAL:
            raise self.error(
                arg.start, function + " takes a file name in single quotes"
            )
        var path = arg.text.copy()
        var format = function.copy()
        if format == "read_file":
            var lower = path.lower()
            if lower.endswith(".parquet"):
                format = "read_parquet"
            elif lower.endswith(".csv") or lower.endswith(".tsv"):
                format = "read_csv"
            elif lower.endswith(".ndjson") or lower.endswith(".jsonl"):
                format = "read_ndjson"
            elif lower.endswith(".arrow") or lower.endswith(".ipc"):
                format = "read_ipc"
            else:
                raise self.error(
                    at,
                    "the file's extension does not say how to read it; use"
                    " read_csv, read_parquet, read_ndjson or read_ipc",
                )
        try:
            if format == "read_parquet" or format == "parquet_scan":
                return scan_parquet(path)
            if format == "read_csv" or format == "read_csv_auto":
                return scan_csv(
                    path,
                    separator="\t" if path.lower().endswith(".tsv") else ",",
                    try_parse_dates=True,
                )
            if format == "read_ndjson":
                return scan_ndjson(path)
            if format == "read_ipc":
                return scan_ipc(path)
        except error:
            raise self.error(at, String(error))
        raise self.error(at, "there is no table function named " + function)

    def select(mut self, index: Int) raises -> LazyFrame:
        var query = self.tree.queries[index].copy()
        if len(query.distinct_on) > 0:
            raise self.unsupported(query.start, "DISTINCT ON is")
        if query.grouping_sets:
            raise self.unsupported(
                query.start, "ROLLUP, CUBE and GROUPING SETS are"
            )
        if query.qualify >= 0:
            raise self.unsupported(self.start(query.qualify), "QUALIFY is")
        if len(query.windows) > 0:
            raise self.unsupported(
                self.tree.windows[query.windows[0]].start, "WINDOW is"
            )

        var frame: LazyFrame
        var scope: _Scope
        if query.table < 0:
            var row = DataFrame([Series(_ROW, Column[Bool]([True]))])
            frame = row.lazy()
            scope = _Scope("", row.clear())
            scope.names = List[String]()
        else:
            var source = self.table(query.table)
            frame = source[0].copy()
            var empty = self.schema_of(
                frame, self.tree.tables[query.table].start
            )
            scope = _Scope(source[1].copy(), empty^)
        scope.outputs = self.outputs(index, scope)

        if query.where_ >= 0:
            var condition = self.condition(query.where_, scope.within("WHERE"))
            frame = frame.filter(condition)

        var order = self.order_keys(query.order_by, scope)
        var keys = self.group_keys(index, scope)
        var aggregates = List[Int]()
        for output in scope.outputs:
            self.find_aggregates(output.expr, scope, aggregates)
        if query.having >= 0:
            self.find_aggregates(query.having, scope, aggregates)
        for key in order:
            self.find_aggregates(key.expr, scope, aggregates)
        var grouped = (
            len(keys) > 0
            or len(aggregates) > 0
            or query.having >= 0
            or query.group_by_all
        )
        if grouped:
            frame = self.aggregate(frame, scope, keys, aggregates)
            if query.having >= 0:
                frame = frame.filter(self.condition(query.having, scope))

        if query.distinct:
            frame = self.project(frame, scope).unique()
            frame = self.sort_distinct(frame, scope, order)
        else:
            frame = self.sort(frame, scope, order)
        if query.limit >= 0 or query.offset > 0:
            frame = frame.slice(query.offset, query.limit)
        return frame^ if query.distinct else self.project(frame, scope)

    def schema_of(self, frame: LazyFrame, at: Int) raises -> DataFrame:
        try:
            return frame._input_schema()
        except error:
            raise self.error(at, String(error))

    def outputs(mut self, index: Int, scope: _Scope) raises -> List[_Output]:
        """The SELECT list with `*` expanded. Labels are made distinct, since
        a frame's column names are: a second `a` is `a_1`."""
        var found = List[_Output]()
        for item in self.tree.queries[index].items.copy():
            var node = self.tree.exprs[item.expr].copy()
            if node.kind == STAR:
                if len(scope.names) == 0:
                    raise self.error(node.start, "* needs a FROM clause")
                self.check_qualifier(node, scope)
                for name in scope.names:
                    var column = SqlExpr(COLUMN, node.start, node.end, name)
                    self.tree.exprs.append(column^)
                    found.append(_Output(name, len(self.tree.exprs) - 1))
                continue
            var label = item.alias.copy()
            if label == "":
                label = self.tree.source(item.expr)
                if node.kind == COLUMN:
                    var at = self.find_column(node, scope)
                    label = scope.names[at] if at >= 0 else node.text
            found.append(_Output(label^, item.expr))
        var used = Dict[String, Bool]()
        for output in found:
            used[output.label] = False
        for ref output in found:
            if used[output.label]:
                var count = 1
                while (output.label + "_" + String(count)) in used:
                    count += 1
                output.label += "_" + String(count)
            used[output.label] = True
        return found^

    def project(mut self, frame: LazyFrame, scope: _Scope) raises -> LazyFrame:
        """The SELECT list over `frame`."""
        var exprs = List[Expr]()
        var labels = List[String]()
        var reads = False
        for output in scope.outputs:
            var value = self.checked(output.expr, scope)
            exprs.append(value.alias(output.label))
            labels.append(output.label)
            reads = reads or self.reads_rows(output.expr, scope)
        if reads:
            return frame.select_exprs(exprs)
        # Literals alone would select one row; each input row gives one.
        return frame.with_columns(exprs).select(labels)

    # Grouping -------------------------------------------------------------

    def group_keys(mut self, index: Int, scope: _Scope) raises -> List[Int]:
        """The GROUP BY expressions, with positions and aliases replaced by
        the SELECT expressions they stand for."""
        var keys = List[Int]()
        ref query = self.tree.queries[index]
        if query.group_by_all:
            for output in scope.outputs:
                var aggregates = List[Int]()
                self.find_aggregates(output.expr, scope, aggregates)
                if len(aggregates) == 0:
                    keys.append(output.expr)
            return keys^
        if len(query.group_by) == 0:
            return keys^
        for key in query.group_by[0]:
            var at = self.position(key, "GROUP BY", scope)
            keys.append(scope.outputs[at].expr if at >= 0 else key)
        return keys^

    def position(self, expr: Int, clause: String, scope: _Scope) raises -> Int:
        """The SELECT item a whole number refers to, as in ORDER BY 2; -1 for
        any other expression."""
        ref node = self.tree.exprs[expr]
        if node.kind != NUMBER_LITERAL:
            return -1
        var at = -1
        try:
            at = Int(node.text) - 1
        except:
            return -1
        if at < 0 or at >= len(scope.outputs):
            raise self.error(
                node.start,
                clause
                + " "
                + node.text
                + " is out of range; SELECT has "
                + String(len(scope.outputs))
                + " columns",
            )
        return at

    def aggregate(
        mut self,
        frame: LazyFrame,
        mut scope: _Scope,
        keys: List[Int],
        aggregates: List[Int],
    ) raises -> LazyFrame:
        """Compute the keys and aggregates, and point `scope` at them."""
        var inside = scope.within("GROUP BY")
        var groups = List[Expr]()
        var computed = Dict[String, String]()
        # Columns whose groups each hold a single value, exactly. Equal
        # floats may still differ (0.0 and -0.0), so they are left out.
        var fixed = Dict[String, Bool]()
        for key in keys:
            var node = self.tree.exprs[key].copy()
            if node.kind != COLUMN or self.find_column(node, scope) < 0:
                continue
            var name = scope.names[self.find_column(node, scope)]
            var signature = self.signature(key, scope)
            if signature in computed:
                continue
            computed[signature] = name
            groups.append(col(name))
            if not scope.empty.column(name).dtype().is_float():
                fixed[name] = True
        for key in keys:
            var signature = self.signature(key, scope)
            if signature in computed:
                continue
            # A key that only reads other keys cannot split their groups, and
            # a constant cannot split any: both are computed afterwards.
            var columns = List[String]()
            self.find_columns(key, scope, columns)
            var value = self.checked(key, inside)
            var splits = False
            for column in columns:
                splits = splits or column not in fixed
            if not splits:
                continue
            var name = "__sql_key_" + String(len(groups))
            computed[signature] = name
            groups.append(value.alias(name))
        var values = List[Expr]()
        var rows = scope.within("another aggregate")
        for aggregate in aggregates:
            var signature = self.signature(aggregate, scope)
            if signature in computed:
                continue
            var name = "__sql_value_" + String(len(values))
            computed[signature] = name
            var value = self.aggregate_call(aggregate, rows)
            self.check(value, aggregate, scope)
            values.append(value.alias(name))
        var out: LazyFrame
        if len(groups) > 0:
            if len(values) == 0:
                values.append(row_count().alias("__sql_count"))
            out = frame.group_by(groups).agg(values)
        else:
            # One group holding every row. Grouping by a constant has no
            # group when there are no rows; without GROUP BY there is one.
            if len(keys) > 0 or len(values) == 0:
                values.append(row_count().alias("__sql_count"))
            out = frame.select_exprs(values)
            if len(keys) > 0:
                out = out.filter(col("__sql_count") > Expr(0))
        scope.computed = computed^
        scope.clause = ""
        scope.empty = out._input_schema()
        return out^

    def find_aggregates(self, expr: Int, scope: _Scope, mut found: List[Int]):
        """Append the outermost aggregate calls within `expr`."""
        ref node = self.tree.exprs[expr]
        if node.kind == CALL and node.window < 0 and is_aggregate(node.text):
            found.append(expr)
            return
        for arg in node.args:
            self.find_aggregates(arg, scope, found)

    def find_columns(
        self, expr: Int, scope: _Scope, mut found: List[String]
    ) raises:
        """Append the table columns `expr` reads, also through aliases."""
        ref node = self.tree.exprs[expr]
        if node.kind == COLUMN:
            var at = self.find_column(node, scope)
            if at >= 0:
                found.append(scope.names[at])
                return
            var alias = self.find_alias(node, scope)
            if alias >= 0 and scope.outputs[alias].expr != expr:
                self.find_columns(scope.outputs[alias].expr, scope, found)
            return
        for arg in node.args:
            self.find_columns(arg, scope, found)

    def reads_rows(self, expr: Int, scope: _Scope) raises -> Bool:
        """Whether the value comes from the rows, not only from literals."""
        var columns = List[String]()
        self.find_columns(expr, scope, columns)
        var aggregates = List[Int]()
        self.find_aggregates(expr, scope, aggregates)
        return len(columns) > 0 or len(aggregates) > 0

    def signature(self, expr: Int, scope: _Scope) raises -> String:
        """Text that is equal for two expressions that compute the same
        thing: spacing, letter case, qualifiers and aliases do not count."""
        ref node = self.tree.exprs[expr]
        if node.kind == COLUMN:
            var at = self.find_column(node, scope)
            if at >= 0:
                return "(c " + String(at) + ")"
            var alias = self.find_alias(node, scope)
            if alias >= 0 and scope.outputs[alias].expr != expr:
                return self.signature(scope.outputs[alias].expr, scope)
        var out = "(" + String(node.kind)
        for part in [node.text.copy(), node.extra.copy()]:
            out += " " + String(part.byte_length()) + ":" + part
        out += (" n" if node.negated else "") + (" f" if node.flag else "")
        for arg in node.args:
            out += self.signature(arg, scope)
        if node.filter >= 0:
            out += " where" + self.signature(node.filter, scope)
        if node.query >= 0 or node.window >= 0:
            # Never equal to another one.
            out += " at " + String(expr)
        return out + ")"

    # Order ----------------------------------------------------------------

    def order_keys(
        self, keys: List[OrderKey], scope: _Scope
    ) raises -> List[OrderKey]:
        """The ORDER BY keys, with positions and aliases replaced by their
        SELECT expressions. An alias comes before a column of that name."""
        var out = List[OrderKey]()
        for key in keys:
            var at = self.position(key.expr, "ORDER BY", scope)
            ref node = self.tree.exprs[key.expr]
            if at < 0 and node.kind == COLUMN and node.qualifier == "":
                at = self.find_alias(node, scope)
            out.append(
                OrderKey(
                    scope.outputs[at].expr if at >= 0 else key.expr,
                    key.descending,
                    key.nulls_first,
                )
            )
        return out^

    def sort(
        mut self, frame: LazyFrame, scope: _Scope, keys: List[OrderKey]
    ) raises -> LazyFrame:
        var names = List[String]()
        var descending = List[Bool]()
        var nulls_last = List[Bool]()
        var added = List[Expr]()
        for key in keys:
            if not self.reads_rows(key.expr, scope):
                continue
            var value = self.checked(key.expr, scope)
            var name = self.column_read(key.expr, scope)
            if name == "":
                name = "__sql_order_" + String(len(added))
                added.append(value.alias(name))
            elif name in names:
                continue
            names.append(name)
            descending.append(key.descending)
            nulls_last.append(not key.nulls_first)
        if len(names) == 0:
            return frame.copy()
        var input = frame.copy()
        if len(added) > 0:
            input = frame.with_columns(added)
        return input.sort(names, descending=descending, nulls_last=nulls_last)

    def sort_distinct(
        self, frame: LazyFrame, scope: _Scope, keys: List[OrderKey]
    ) raises -> LazyFrame:
        """Sort the distinct rows. Other columns of the rows that became one
        may differ, so only selected values can order them."""
        var names = List[String]()
        var descending = List[Bool]()
        var nulls_last = List[Bool]()
        for key in keys:
            var signature = self.signature(key.expr, scope)
            var label = String("")
            for output in scope.outputs:
                if self.signature(output.expr, scope) == signature:
                    label = output.label.copy()
                    break
            if label == "":
                raise self.error(
                    self.start(key.expr),
                    "with SELECT DISTINCT, ORDER BY can only use selected"
                    " expressions",
                )
            if label in names:
                continue
            names.append(label)
            descending.append(key.descending)
            nulls_last.append(not key.nulls_first)
        if len(names) == 0:
            return frame.copy()
        return frame.sort(names, descending=descending, nulls_last=nulls_last)

    def column_read(self, expr: Int, scope: _Scope) raises -> String:
        """The column of the current rows that already holds `expr`, or an
        empty string."""
        if scope.clause == "":
            var signature = self.signature(expr, scope)
            if signature in scope.computed:
                return scope.computed[signature].copy()
            return ""
        ref node = self.tree.exprs[expr]
        if node.kind == COLUMN:
            var at = self.find_column(node, scope)
            if at >= 0:
                return scope.names[at].copy()
        return ""

    # Names ----------------------------------------------------------------

    def check_qualifier(self, node: SqlExpr, scope: _Scope) raises:
        if (
            node.qualifier != ""
            and node.qualifier.lower() != scope.table.lower()
        ):
            raise self.error(
                node.start,
                "there is no table named '" + node.qualifier + "' in FROM",
            )

    def find_column(self, node: SqlExpr, scope: _Scope) raises -> Int:
        """The table column a name refers to, or -1. A column spelled exactly
        so comes first; otherwise letter case must leave only one."""
        self.check_qualifier(node, scope)
        for i in range(len(scope.names)):
            if scope.names[i] == node.text:
                return i
        var found = -1
        var folded = node.text.lower()
        for i in range(len(scope.names)):
            if scope.names[i].lower() == folded:
                if found >= 0:
                    raise self.error(
                        node.start,
                        "the name '"
                        + node.text
                        + "' matches both '"
                        + scope.names[found]
                        + "' and '"
                        + scope.names[i]
                        + "'",
                    )
                found = i
        return found

    def find_alias(self, node: SqlExpr, scope: _Scope) -> Int:
        """The SELECT item with this alias or label, or -1."""
        if node.qualifier != "":
            return -1
        var folded = node.text.lower()
        for i in range(len(scope.outputs)):
            if scope.outputs[i].label.lower() == folded:
                return i
        return -1

    def column(mut self, expr: Int, scope: _Scope) raises -> _Bound:
        var node = self.tree.exprs[expr].copy()
        var at = self.find_column(node, scope)
        if at >= 0:
            if scope.clause == "":
                raise self.error(
                    node.start,
                    "the column '"
                    + node.text
                    + "' must be in GROUP BY or inside an aggregate",
                )
            return _Bound(col(scope.names[at]))
        var alias = self.find_alias(node, scope)
        var folded = node.text.lower()
        if (
            alias >= 0
            and scope.outputs[alias].expr != expr
            and folded not in self.expanding
        ):
            self.expanding.append(folded)
            var out = self.bind(scope.outputs[alias].expr, scope)
            _ = self.expanding.pop()
            return out^
        var known = String("")
        for i in range(min(len(scope.names), 10)):
            known += (", " if i else "") + scope.names[i]
        if len(scope.names) > 10:
            known += ", ..."
        raise self.error(
            node.start,
            "there is no column named '"
            + node.text
            + "'"
            + ("; the columns are " + known if known else ""),
        )

    # Expressions ----------------------------------------------------------

    def check(self, value: Expr, expr: Int, scope: _Scope) raises:
        """Report an expression the library refuses, such as one with
        mismatched types, at its place in the query."""
        try:
            _ = bind_types(value, scope.empty._columns)
        except error:
            # The library's advice is about its own methods.
            var message = String(error)
            for advice in ["; use typed literals", "; write lit(...)"]:
                var at = message.find(advice).or_else(-1)
                if at >= 0:
                    message = (
                        String(message[byte=0:at])
                        + "; CAST one of them to the other's type"
                    )
            raise self.error(self.start(expr), message)

    def checked(mut self, expr: Int, scope: _Scope) raises -> Expr:
        var value = self.bind(expr, scope).expr.copy()
        self.check(value, expr, scope)
        return value^

    def condition(mut self, expr: Int, scope: _Scope) raises -> Expr:
        """A true or false expression to filter by."""
        var value = self.truth(expr, scope)
        self.check(value, expr, scope)
        return value^

    def truth(mut self, expr: Int, scope: _Scope) raises -> Expr:
        """`expr` as an operand that must be true or false."""
        var value = self.bind(expr, scope)
        if value.kind == _NULL:
            return null(DataType.BOOL)
        if not self.is_condition(expr, scope):
            self.check(value.expr, expr, scope)
            var dtype = self.dtype(value, scope)
            if dtype != DataType.BOOL:
                raise self.error(
                    self.start(expr),
                    "expected a true or false condition, got " + String(dtype),
                )
        return value.expr.copy()

    def dtype(self, value: _Bound, scope: _Scope) raises -> DataType:
        var bound = bind_types(value.expr, scope.empty._columns)
        return bound.dtypes[len(bound.dtypes) - 1].default()

    def typed(
        self, value: _Bound, dtype: DataType, at: Int, scope: _Scope
    ) raises -> Expr:
        """A literal as the type of the value it is used with."""
        if value.kind == _NULL:
            return null(dtype)
        if value.kind == _TEXT and dtype != DataType.STRING:
            if dtype.is_categorical():
                return value.expr.copy()
            var typed = value.expr.cast(dtype)
            try:
                if dtype.is_temporal():
                    return lit(scope.empty.select(typed.alias("v")).item())
                _ = scope.empty.select(typed.alias("v"))
            except:
                raise self.error(
                    at,
                    "'" + value.text + "' is not a valid " + String(dtype),
                )
            return typed^
        if value.kind == _DECIMAL and dtype.is_float():
            return lit(Float64(value.text))
        return value.expr.copy()

    def matched(
        self, values: List[_Bound], args: List[Int], scope: _Scope
    ) raises -> List[Expr]:
        """Operands of one comparison or choice, with literals as the type of
        the others, and dates as timestamps when compared with them."""
        var exprs = List[Expr]()
        var target = Optional[DataType]()
        var mixed = False
        for value in values:
            if value.kind != _VALUE:
                continue
            var dtype = self.dtype(value, scope)
            if not target:
                target = dtype
            elif target.value().is_date() and dtype.is_datetime():
                target = dtype
                mixed = True
            elif target.value().is_datetime() and dtype.is_date():
                mixed = True
        if not target:
            # Only literals: the first that is not NULL sets the type.
            for value in values:
                if value.kind != _NULL:
                    target = self.dtype(value, scope)
                    break
        for i in range(len(values)):
            ref value = values[i]
            if not target:
                exprs.append(value.expr.copy())
            elif value.kind != _VALUE:
                exprs.append(
                    self.typed(
                        value, target.value(), self.start(args[i]), scope
                    )
                )
            elif mixed and self.dtype(value, scope).is_date():
                exprs.append(value.expr.cast(target.value()))
            else:
                exprs.append(value.expr.copy())
        return exprs^

    def bind_all(
        mut self, args: List[Int], scope: _Scope
    ) raises -> List[_Bound]:
        var out = List[_Bound]()
        for arg in args:
            out.append(self.bind(arg, scope))
        return out^

    def number(self, text: String) raises -> _Bound:
        """A numeric literal. One with a decimal point is an exact decimal;
        one with an exponent is a float."""
        if "e" in text or "E" in text:
            return _Bound(lit(Float64(text)))
        if "." not in text:
            try:
                return _Bound(Expr(Int(text)), _INTEGER, text)
            except:
                return _Bound(lit(text).cast(DataType.INT128), _VALUE, text)
        var digits = 0
        for c in text.as_bytes():
            digits += Int(c >= 48 and c <= 57)
        if digits > 38:
            return _Bound(lit(Float64(text)))
        var scale = text.byte_length() - text.find(".").value() - 1
        return _Bound(
            lit(text).cast(DataType.decimal(digits, scale)), _DECIMAL, text
        )

    def bind(mut self, expr: Int, scope: _Scope) raises -> _Bound:
        if scope.clause == "":
            var signature = self.signature(expr, scope)
            if signature in scope.computed:
                return _Bound(col(scope.computed[signature]))
        var node = self.tree.exprs[expr].copy()
        var kind = node.kind
        if kind == COLUMN:
            return self.column(expr, scope)
        if kind == NUMBER_LITERAL:
            return self.number(node.text)
        if kind == STRING_LITERAL:
            return _Bound(lit(node.text), _TEXT, node.text)
        if kind == BOOL_LITERAL:
            return _Bound(lit(node.flag))
        if kind == NULL_LITERAL:
            return _Bound(null(DataType.NULL), _NULL, "")
        if kind == DATE_LITERAL or kind == TIMESTAMP_LITERAL:
            var dtype = DataType.DATE
            if kind == TIMESTAMP_LITERAL:
                dtype = DataType.datetime("us", "UTC" if node.flag else "")
            var text = _Bound(lit(node.text), _TEXT, node.text)
            return _Bound(self.typed(text, dtype, node.start, scope))
        if kind == UNARY:
            return self.unary(node, scope)
        if kind == BINARY:
            return self.binary(node, scope)
        if kind == IS_NULL:
            var value = self.bind(node.args[0], scope)
            if node.negated:
                return _Bound(value.expr.is_not_null())
            return _Bound(value.expr.is_null())
        if kind == IS_BOOL:
            var value = self.truth(node.args[0], scope)
            if not node.flag:
                value = ~value
            value = value.fill_null(lit(False))
            return _Bound(~value if node.negated else value^)
        if kind == BETWEEN:
            return self.between(node, scope)
        if kind == LIKE:
            return self.like(node, scope)
        if kind == IN_LIST:
            return self.in_list(node, scope)
        if kind == CASE:
            return self.case_expr(node, scope)
        if kind == CAST:
            return self.cast(node, scope)
        if kind == CALL:
            return self.call(expr, scope)
        if kind == STAR:
            raise self.error(node.start, "* is only allowed in SELECT")
        if kind == INTERVAL_LITERAL:
            raise self.unsupported(node.start, "INTERVAL is")
        if kind == SUBSCRIPT or kind == LIST_LITERAL or kind == TUPLE:
            raise self.unsupported(node.start, "lists and tuples are")
        raise self.unsupported(node.start, "subqueries in expressions are")

    def unary(mut self, node: SqlExpr, scope: _Scope) raises -> _Bound:
        if node.text == "not":
            return _Bound(~self.truth(node.args[0], scope))
        var value = self.bind(node.args[0], scope)
        if node.text == "+" or value.kind == _NULL:
            return value^
        if value.kind == _INTEGER or value.kind == _DECIMAL:
            if value.text.startswith("-"):
                return self.number(String(value.text[byte=1:]))
            return self.number("-" + value.text)
        return _Bound(-value.expr)

    def binary(mut self, node: SqlExpr, scope: _Scope) raises -> _Bound:
        var op = node.text.copy()
        if op == "and" or op == "or":
            var left = self.truth(node.args[0], scope)
            var right = self.truth(node.args[1], scope)
            return _Bound(left & right if op == "and" else left | right)
        var values = self.bind_all(node.args, scope)
        if op == "||":
            return self.concatenated(values, scope, False)
        if op == "+" or op == "-" or op == "*":
            return self.arithmetic(node, op, values, scope)
        if op == "/" or op == "//" or op == "%":
            return self.arithmetic(node, op, values, scope)
        if op == "similar to" or op == "not similar to" or "~" in op:
            return self.regex_match(node, op, values)
        var sides = self.matched(values, node.args, scope)
        ref left = sides[0]
        ref right = sides[1]
        if op == "is distinct from":
            return _Bound(left.ne_missing(right))
        if op == "is not distinct from":
            return _Bound(left.eq_missing(right))
        if values[0].kind == _NULL or values[1].kind == _NULL:
            return _Bound(null(DataType.BOOL))
        return _Bound(_compare(op, left, right))

    def arithmetic(
        mut self,
        node: SqlExpr,
        op: String,
        values: List[_Bound],
        scope: _Scope,
    ) raises -> _Bound:
        var left = values[0].expr.copy()
        var right = values[1].expr.copy()
        # Only literals need to know the other operand's type.
        for i in range(2):
            ref value = values[i]
            ref other = values[1 - i]
            if value.kind == _VALUE or value.kind == _INTEGER:
                continue
            if other.kind == _VALUE or value.kind == _NULL:
                var side = self.typed(
                    value,
                    self.dtype(other, scope),
                    self.start(node.args[i]),
                    scope,
                )
                if i == 0:
                    left = side^
                else:
                    right = side^
        for i in range(2):
            if self.may_be_temporal(node.args[i], scope):
                if self.dtype(values[i], scope).is_temporal():
                    raise self.unsupported(
                        node.start, "arithmetic on dates and times is"
                    )
        if op == "+":
            return _Bound(left + right)
        if op == "-":
            return _Bound(left - right)
        if op == "*":
            return _Bound(left * right)
        if op == "%":
            return _Bound(left._binary(right, REMAINDER))
        var types = [self.dtype(values[0], scope), self.dtype(values[1], scope)]
        if op == "//":
            for i in range(2):
                if not types[i].is_integer() and values[i].kind != _NULL:
                    raise self.error(
                        node.start,
                        "// divides integers, not "
                        + String(types[i])
                        + "; use / or cast",
                    )
            return _Bound(left._binary(right, QUOTIENT))
        # A quotient is a float, and x / 0 is infinite or NaN.
        if types[0].is_decimal():
            left = left.cast(DataType.FLOAT64)
        if types[1].is_decimal():
            right = right.cast(DataType.FLOAT64)
        return _Bound(left / right)

    def may_be_temporal(self, expr: Int, scope: _Scope) raises -> Bool:
        """Whether `expr` reads a date or time anywhere, which is cheaper to
        rule out than its type is to compute."""
        ref node = self.tree.exprs[expr]
        if node.kind == DATE_LITERAL or node.kind == TIMESTAMP_LITERAL:
            return True
        if node.kind == CAST or node.kind == CALL:
            return True
        if node.kind == COLUMN:
            var at = self.find_column(node, scope)
            if at < 0 or scope.clause == "":
                return True
            return scope.empty.column(scope.names[at]).dtype().is_temporal()
        for arg in node.args:
            if self.may_be_temporal(arg, scope):
                return True
        return False

    def between(mut self, node: SqlExpr, scope: _Scope) raises -> _Bound:
        var values = self.bind_all(node.args, scope)
        var parts = self.matched(values, node.args, scope)
        var inside = (parts[0] >= parts[1]) & (parts[0] <= parts[2])
        if node.flag:
            inside = inside | ((parts[0] >= parts[2]) & (parts[0] <= parts[1]))
        return _Bound(~inside if node.negated else inside^)

    def text_of(self, expr: Int, what: String) raises -> String:
        ref node = self.tree.exprs[expr]
        if node.kind != STRING_LITERAL:
            raise self.error(
                node.start, what + " must be a string in single quotes"
            )
        return node.text.copy()

    def integer_of(self, expr: Int, what: String) raises -> Int:
        ref node = self.tree.exprs[expr]
        if node.kind == UNARY and node.text == "-":
            return -self.integer_of(node.args[0], what)
        if node.kind == NUMBER_LITERAL:
            try:
                return Int(node.text)
            except:
                pass
        raise self.error(node.start, what + " must be a whole number")

    def like(mut self, node: SqlExpr, scope: _Scope) raises -> _Bound:
        var value = self.bind(node.args[0], scope)
        var pattern = self.text_of(node.args[1], "a LIKE pattern")
        var found: Expr
        try:
            found = like_expression(value.expr, pattern, node.extra, node.flag)
        except error:
            raise self.error(self.start(node.args[1]), String(error))
        return _Bound(~found if node.negated else found^)

    def regex_match(
        self, node: SqlExpr, op: String, values: List[_Bound]
    ) raises -> _Bound:
        """SIMILAR TO and `~` match the whole string."""
        var pattern = self.text_of(node.args[1], "a regular expression")
        var whole = String("(?i)" if "*" in op else "")
        whole += "\\A(?:" + pattern + ")\\z"
        var found = values[0].expr.str().contains(whole)
        if "!" in op or op.startswith("not"):
            found = ~found
        return _Bound(found^)

    def in_list(mut self, node: SqlExpr, scope: _Scope) raises -> _Bound:
        var values = self.bind_all(node.args, scope)
        if values[0].kind == _NULL:
            return _Bound(null(DataType.BOOL))
        var sides = self.matched(values, node.args, scope)
        var has_null = False
        var literals = List[Expr]()
        var found = Optional[Expr]()
        var integers = self.dtype(values[0], scope).is_integer()
        for i in range(1, len(values)):
            ref value = values[i]
            if value.kind == _NULL:
                has_null = True
            elif value.kind == _VALUE:
                var equal = sides[0] == sides[i]
                found = found.value() | equal if found else equal^
            elif value.kind == _INTEGER and integers:
                literals.append(lit(Int64(Int(value.text))))
            else:
                literals.append(sides[i].copy())
        if len(literals) > 0:
            var listed = sides[0].is_in(literals)
            found = listed | found.value() if found else listed^
        if has_null:
            # x IN (1, NULL) is unknown unless x is 1.
            var unknown = null(DataType.BOOL)
            found = found.value() | unknown if found else unknown^
        var listed = found.take()
        return _Bound(~listed if node.negated else listed^)

    def case_expr(mut self, node: SqlExpr, scope: _Scope) raises -> _Bound:
        var conditions = List[Expr]()
        var results = List[Int]()
        var first = Int(node.flag)
        for i in range(first, len(node.args) - 1, 2):
            if node.flag:
                var pair: List[Int] = [node.args[0], node.args[i]]
                var bound = self.bind_all(pair, scope)
                if bound[0].kind == _NULL or bound[1].kind == _NULL:
                    conditions.append(lit(False))
                else:
                    var sides = self.matched(bound, pair, scope)
                    conditions.append(sides[0] == sides[1])
            else:
                conditions.append(self.truth(node.args[i], scope))
            results.append(node.args[i + 1])
        results.append(node.args[len(node.args) - 1])
        var bound = self.bind_all(results, scope)
        var branches = self.matched(bound, results, scope)
        var last = len(conditions)
        var out = branches[last].copy()
        for i in range(last - 1, -1, -1):
            out = when(conditions[i]).then(branches[i]).otherwise(out)
        return _Bound(out^)

    def cast(mut self, node: SqlExpr, scope: _Scope) raises -> _Bound:
        var sizes = List[Int]()
        for i in range(1, len(node.args)):
            sizes.append(self.integer_of(node.args[i], "a type's argument"))
        var target: DataType
        try:
            target = type_named(node.text, sizes)
        except error:
            raise self.error(node.start, String(error))
        var value = self.bind(node.args[0], scope)
        if value.kind == _NULL:
            return _Bound(null(target))
        return _Bound(
            cast_to(value.expr, self.dtype(value, scope), target, node.flag)
        )

    def concatenated(
        self, values: List[_Bound], scope: _Scope, skip_nulls: Bool
    ) raises -> _Bound:
        """Join values as text. `||` gives null for a null operand; concat()
        skips it."""
        var parts = List[Expr]()
        for value in values:
            if value.kind == _NULL:
                if skip_nulls:
                    continue
                return _Bound(null(DataType.STRING))
            if value.kind != _TEXT and (
                self.dtype(value, scope) != DataType.STRING
            ):
                parts.append(value.expr.cast(DataType.STRING))
            else:
                parts.append(value.expr.copy())
        if len(parts) == 0:
            return _Bound(lit(""))
        return _Bound(concat_str(parts, ignore_nulls=skip_nulls))

    # Functions ------------------------------------------------------------

    def argument_count(self, node: SqlExpr, least: Int, most: Int = -1) raises:
        var count = len(node.args)
        if count >= least and (count <= most or (most < 0 and count == least)):
            return
        var wanted = String(least)
        if most > least:
            wanted += " to " + String(most)
        raise self.error(
            node.start,
            node.text.upper()
            + " takes "
            + wanted
            + (" argument" if wanted == "1" else " arguments")
            + ", got "
            + String(count),
        )

    def call(mut self, expr: Int, scope: _Scope) raises -> _Bound:
        var node = self.tree.exprs[expr].copy()
        ref name = node.text
        if node.window >= 0:
            raise self.unsupported(node.start, "window functions are")
        if is_aggregate(name):
            raise self.error(
                node.start,
                name.upper()
                + " is an aggregate, which is not allowed in "
                + (scope.clause if scope.clause else "another aggregate")
                + (
                    "; filter groups with HAVING" if scope.clause
                    == "WHERE" else ""
                ),
            )
        if node.flag or node.filter >= 0:
            raise self.error(
                node.start,
                "DISTINCT and FILTER need an aggregate; "
                + name.upper()
                + " is not one",
            )
        var values = self.bind_all(node.args, scope)
        if len(values) == 1 and name != "concat" and name != "coalesce":
            var found: Optional[Expr]
            try:
                found = unary_function(name, values[0].expr)
            except error:
                raise self.error(node.start, String(error))
            if found:
                return _Bound(found.take())
        if name == "coalesce" or name == "ifnull":
            var parts = self.matched(values, node.args, scope)
            if len(parts) == 0:
                raise self.error(node.start, "COALESCE needs an argument")
            return _Bound(coalesce(parts))
        if name == "nullif":
            self.argument_count(node, 2)
            var sides = self.matched(values, node.args, scope)
            return _Bound(
                when(sides[0] == sides[1])
                .then(null(self.dtype(_Bound(sides[0].copy()), scope)))
                .otherwise(sides[0])
            )
        if name == "greatest" or name == "least":
            var parts = self.matched(values, node.args, scope)
            if name == "greatest":
                return _Bound(max_horizontal(parts))
            return _Bound(min_horizontal(parts))
        if name == "concat":
            return self.concatenated(values, scope, True)
        if name == "round":
            self.argument_count(node, 1, 2)
            var digits = 0
            if len(values) == 2:
                digits = self.integer_of(node.args[1], "ROUND's second value")
            if digits < 0:
                raise self.unsupported(
                    self.start(node.args[1]), "negative digits in ROUND are"
                )
            return _Bound(values[0].expr.round(digits))
        if name == "mod":
            self.argument_count(node, 2)
            return self.arithmetic(node, "%", values, scope)
        if name == "power" or name == "pow":
            self.argument_count(node, 2)
            return _Bound(
                values[0].expr.cast(DataType.FLOAT64)
                ** values[1].expr.cast(DataType.FLOAT64)
            )
        if name == "date_trunc" or name == "datetrunc":
            self.argument_count(node, 2)
            var part = self.text_of(node.args[0], "DATE_TRUNC's first value")
            try:
                return _Bound(
                    values[1].expr.dt().truncate(truncation(part.lower()))
                )
            except error:
                raise self.error(self.start(node.args[0]), String(error))
        if name == "date_part" or name == "datepart":
            self.argument_count(node, 2)
            var part = self.text_of(node.args[0], "DATE_PART's first value")
            try:
                return _Bound(date_part(part.lower(), values[1].expr))
            except error:
                raise self.error(self.start(node.args[0]), String(error))
        if name == "strftime":
            self.argument_count(node, 2)
            return _Bound(
                values[0]
                .expr.dt()
                .strftime(self.text_of(node.args[1], "a date format"))
            )
        return self.text_function(node, values)

    def text_function(
        self, node: SqlExpr, values: List[_Bound]
    ) raises -> _Bound:
        ref name = node.text
        if name == "trim" or name == "ltrim" or name == "rtrim":
            self.argument_count(node, 1, 2)
            var characters = String(" ")
            if len(values) == 2:
                characters = self.text_of(node.args[1], "the characters")
                if characters == "":
                    return values[0].copy()
            var text = values[0].expr.str()
            if name == "ltrim":
                return _Bound(text.strip_chars_start(characters))
            if name == "rtrim":
                return _Bound(text.strip_chars_end(characters))
            return _Bound(text.strip_chars(characters))
        if name == "substring":
            self.argument_count(node, 2, 3)
            return _Bound(self.substring(node, values[0].expr))
        if name == "left" or name == "right":
            self.argument_count(node, 2)
            var count = self.integer_of(node.args[1], "the length")
            if count < 0:
                raise self.unsupported(
                    self.start(node.args[1]), "a negative length is"
                )
            var text = values[0].expr.str()
            return _Bound(
                text.head(count) if name == "left" else text.tail(count)
            )
        if name == "replace":
            self.argument_count(node, 3)
            return _Bound(
                values[0]
                .expr.str()
                .replace_all(
                    self.text_of(node.args[1], "the text to replace"),
                    self.text_of(node.args[2], "the replacement"),
                    literal=True,
                )
            )
        if name == "regexp_replace":
            self.argument_count(node, 3, 4)
            var pattern = self.text_of(node.args[1], "a regular expression")
            var value = replacement_text(
                self.text_of(node.args[2], "the replacement")
            )
            var options = String("")
            if len(values) == 4:
                options = self.text_of(node.args[3], "the options")
            for option in options.codepoint_slices():
                if option == "i":
                    pattern = "(?i)" + pattern
                elif option != "g":
                    raise self.unsupported(
                        self.start(node.args[3]),
                        "the option '" + String(option) + "' is",
                    )
            var text = values[0].expr.str()
            if "g" in options:
                return _Bound(text.replace_all(pattern, value))
            return _Bound(text.replace(pattern, value))
        if name == "regexp_matches":
            self.argument_count(node, 2)
            return _Bound(
                values[0]
                .expr.str()
                .contains(self.text_of(node.args[1], "a regular expression"))
            )
        if name == "contains":
            self.argument_count(node, 2)
            return _Bound(
                values[0]
                .expr.str()
                .contains(self.text_of(node.args[1], "the text"), literal=True)
            )
        if name == "starts_with" or name == "prefix":
            self.argument_count(node, 2)
            var text = self.text_of(node.args[1], "the prefix")
            return _Bound(values[0].expr.str().starts_with(text))
        if name == "ends_with" or name == "suffix":
            self.argument_count(node, 2)
            var text = self.text_of(node.args[1], "the suffix")
            return _Bound(values[0].expr.str().ends_with(text))
        raise self.error(
            node.start, "the function " + name.upper() + " is not supported"
        )

    def substring(self, node: SqlExpr, value: Expr) raises -> Expr:
        """SUBSTRING counts from 1, and a negative start from the end."""
        var start = self.integer_of(node.args[1], "SUBSTRING's start")
        var count = -1
        if len(node.args) == 3:
            count = self.integer_of(node.args[2], "SUBSTRING's length")
            if count < 0:
                raise self.unsupported(
                    self.start(node.args[2]), "a negative length is"
                )
        if start > 0:
            return value.str().slice(start - 1, count)
        if start < 0:
            return value.str().slice(start, count)
        # Position 0 is before the first character and takes up one of them.
        return value.str().slice(0, max(count - 1, 0) if count >= 0 else -1)

    def aggregate_call(mut self, expr: Int, rows: _Scope) raises -> Expr:
        """An aggregate over `rows`, the table's. Nulls are skipped, and an
        aggregate of no values is null, except COUNT."""
        var node = self.tree.exprs[expr].copy()
        ref name = node.text
        var keep = Optional[Expr]()
        if node.filter >= 0:
            keep = self.condition(node.filter, rows)
        if name == "count":
            var all_rows = len(node.args) == 0
            if len(node.args) == 1:
                ref arg = self.tree.exprs[node.args[0]]
                # count(1) counts rows too.
                all_rows = arg.kind == STAR or arg.kind == NUMBER_LITERAL
            if all_rows and not node.flag:
                if keep:
                    return (
                        when(keep.value())
                        .then(lit(True))
                        .otherwise(null(DataType.BOOL))
                        .count()
                    )
                return row_count()
        var two = name == "arg_max" or name == "arg_min"
        two = two or name == "max_by" or name == "min_by"
        two = two or name == "quantile" or name == "quantile_cont"
        self.argument_count(node, 2 if two else 1)
        var bound = self.bind(node.args[0], rows)
        var value = bound.expr.copy()
        var by = value.copy()
        if name.startswith("arg_") or name.endswith("_by"):
            # A row whose value is null is not a candidate.
            by = self.bind(node.args[1], rows).expr.copy()
            var present = value.is_not_null()
            keep = keep.value() & present if keep else present^
            by = by.filter(keep.value())
        if keep:
            value = value.filter(keep.value())
        if node.flag and name != "count" and name != "min" and name != "max":
            raise self.unsupported(
                node.start, name.upper() + "(DISTINCT ...) is"
            )
        if name == "count":
            if node.flag:
                return value.n_unique(ignore_nulls=True)
            return value.count()
        if name == "sum":
            # Narrower integers already add up as Int64.
            var dtype = self.dtype(bound, rows)
            if dtype.is_integer() and dtype.bit_width() == 32:
                value = value.cast(DataType.INT64)
            var total = value.sum(min_count=1)
            if self.is_condition(node.args[0], rows):
                return total.cast(DataType.INT64)
            return total^
        if name == "avg" or name == "mean":
            return value.mean()
        if name == "min":
            return value.min()
        if name == "max":
            return value.max()
        if name == "median":
            return value.median()
        if name == "quantile" or name == "quantile_cont":
            var at = self.bind(node.args[1], rows)
            if at.kind != _INTEGER and at.kind != _DECIMAL:
                raise self.error(
                    self.start(node.args[1]),
                    "the quantile must be a number from 0 to 1",
                )
            return value.quantile(
                Float64(at.text),
                "linear" if name == "quantile_cont" else "nearest",
            )
        if name == "stddev" or name == "stddev_samp":
            return value.std()
        if name == "stddev_pop":
            return value.std(0)
        if name == "variance" or name == "var_samp":
            return value.var()
        if name == "var_pop":
            return value.var(0)
        if name == "product":
            return value.product()
        if name == "first":
            return value.first()
        if name == "last":
            return value.last()
        if name == "any_value":
            return value.first(ignore_nulls=True)
        if name == "approx_count_distinct":
            return value.drop_nulls().approx_n_unique()
        if name == "bool_and" or name == "bool_or":
            # As numbers, whose least and greatest say the same and are null
            # when there are no values.
            var number = value.cast(DataType.UINT8)
            var edge = number.min() if name == "bool_and" else number.max()
            return edge.cast(DataType.BOOL)
        if name == "arg_max" or name == "max_by":
            return value.max_by(by)
        return value.min_by(by)

    def is_condition(self, expr: Int, scope: _Scope) raises -> Bool:
        """Whether a value is true or false, judged from its form."""
        ref node = self.tree.exprs[expr]
        if node.kind == COLUMN:
            if scope.clause == "":
                return False
            var at = self.find_column(node, scope)
            return at >= 0 and (
                scope.empty.column(scope.names[at]).dtype() == DataType.BOOL
            )
        if node.kind == BINARY:
            return not (
                node.text == "+"
                or node.text == "-"
                or node.text == "*"
                or node.text == "/"
                or node.text == "//"
                or node.text == "%"
                or node.text == "||"
            )
        return (
            node.kind == BOOL_LITERAL
            or node.kind == IS_NULL
            or node.kind == IS_BOOL
            or node.kind == BETWEEN
            or node.kind == LIKE
            or node.kind == IN_LIST
            or (node.kind == UNARY and node.text == "not")
        )


def _compare(op: String, left: Expr, right: Expr) -> Expr:
    if op == "=":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    return left >= right
