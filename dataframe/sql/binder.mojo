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
from std.math import floor
from std.memory import bitcast

from dataframe.binding import bind as bind_types
from dataframe.dtype import DataType
from dataframe.expr import (
    Expr,
    reads_no_rows,
    concat_list,
    duration,
    QUOTIENT,
    REMAINDER,
    coalesce,
    col,
    concat_str,
    grouping_id,
    lit,
    max_horizontal,
    min_horizontal,
    null,
    when,
)
from dataframe.frame import DataFrame, concat
from dataframe.lazy_api import (
    LazyFrame,
    scan_csv,
    scan_ipc,
    scan_ndjson,
    scan_parquet,
)
from dataframe.row_expressions import int_range, len as row_count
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
    FLOAT_LITERAL,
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
    SelectItem,
    STAR,
    STRING_LITERAL,
    SUBSCRIPT,
    SqlExpr,
    SqlParameter,
    SqlQuery,
    SqlTable,
    SqlTree,
    SqlWindow,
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
    interval_text,
    is_aggregate,
    like_expression,
    replacement_text,
    truncation,
    type_named,
    unary_function,
)
from dataframe.sql.joins import conditional_join
from dataframe.sql.parser import parse_query
from dataframe.sql.tokens import sql_error
from dataframe.sql.windows import (
    KeyedFrame,
    PEER_EDGE,
    ROW_EDGE,
    WindowColumns,
    WindowFrame,
    WindowSteps,
    is_ranking,
    keyed_count,
    keyed_extreme,
    keyed_from,
    keyed_mean,
    keyed_moment,
    keyed_quantile,
    keyed_sum,
    keyed_value,
    no_rows,
    no_rows_count,
    peer_groups,
    window_count,
    window_extreme,
    window_first,
    window_first_valid,
    window_frame,
    window_last,
    window_last_valid,
    window_mean,
    window_nth,
    window_ranking,
    window_shift,
    window_sum,
)
from dataframe.storage.column import Column
from dataframe.time.temporal import format as format_temporal
from dataframe.value import AnyValue

# What a bound expression is. Literals take the type of what they meet, so
# they stay recognizable until then.
comptime _VALUE = 0
comptime _NULL = 1
comptime _TEXT = 2
comptime _INTEGER = 3
comptime _DECIMAL = 4
comptime _MIDNIGHT = 5
"""A constant timestamp that is the start of a day, as DATE '2024-01-31' +
INTERVAL 1 MONTH is. Compared with dates it is that day."""

comptime _NULL_IF_EITHER = " + - * / // % = != < <= > >= "
"""The operators whose result is null whenever either operand is."""

comptime _FRAME_STATISTICS = (
    " median quantile quantile_cont quantile_disc stddev stddev_samp"
    " stddev_pop variance var_samp var_pop "
)


def _is_frame_statistic(name: String) -> Bool:
    """Whether `name` is a quantile or a moment, which a window computes
    over each row's frame as a run of rows."""
    return (" " + name + " ") in _FRAME_STATISTICS


comptime _USING = "USING"
"""The clause of a condition whose columns are positions, not names."""

comptime _FROM_LEFT = "__sql_from_left"
comptime _FROM_RIGHT = "__sql_from_right"
comptime _COPIES = "__sql_copies"
comptime _ROW = "__sql_row"
"""The column of the one row a query without FROM selects from."""

# What decides EXISTS of a subquery, once it is reduced to what matters for
# that: whether it has a row, nothing (always true or never), or the truth of
# its one value.
comptime _HAS_ROWS = 0
comptime _ALWAYS = 1
comptime _NEVER = 2
comptime _VALUE_HOLDS = 3


def sql(
    query: String,
    frames: Dict[String, LazyFrame],
    params: List[AnyValue] = List[AnyValue](),
) raises -> LazyFrame:
    """Plan a SQL query over named frames. Nothing runs until `collect`.

    The query is a SELECT, a VALUES list, or several joined by UNION,
    INTERSECT or EXCEPT, optionally after WITH. FROM names one of `frames`,
    a file (as `'events.parquet'` or `read_csv('events.csv')`), a subquery,
    or a WITH query. Joins, subqueries, window functions and grouping sets
    run. Names match without regard to case.

    Values follow SQL rather than this library's methods: the sum of no rows
    is null, ORDER BY puts nulls last unless told NULLS FIRST, `//` and `%`
    round toward zero and raise for a zero divisor, and a float cast to an
    integer is rounded. Integer arithmetic keeps the types of its inputs,
    the sum of integers up to 32 bits is Int64, and overflow raises an
    error; cast an input to a wider type to avoid it, as in
    `sum(x::HUGEINT)`.

    `params` holds the values of the query's parameters, so a value never
    has to be pasted into the text. The query writes them as `?`, which
    takes the values in order, or as `$1`, `$2`, which name a value by its
    position and may repeat:

        sql(
            "SELECT * FROM sales WHERE region = ? AND amount > ?",
            frames,
            [AnyValue(String("east")), AnyValue(Int64(100))],
        )

    A parameter stands where a literal can, and the query is planned as if
    the value were written there: a number, text, a boolean, a date, a
    timestamp or null. Every parameter needs a value and every value a
    parameter.

    Errors in the query name their line and column. Forms the library does
    not run yet, such as a RANGE frame with an offset, raise an error
    naming the form; docs/dev/sql.md lists them.
    """
    var binder = _Binder(parse_query(query, _parameters(params)), frames)
    return binder.query(binder.tree.root)


def sql(
    query: String,
    frames: Dict[String, DataFrame],
    params: List[AnyValue] = List[AnyValue](),
) raises -> LazyFrame:
    """Plan a SQL query over named DataFrames; see the LazyFrame overload."""
    var lazy = Dict[String, LazyFrame]()
    for entry in frames.items():
        lazy[entry.key] = entry.value.lazy()
    return sql(query, lazy, params)


def sql(
    query: String, params: List[AnyValue] = List[AnyValue]()
) raises -> LazyFrame:
    """Plan a SQL query that reads only files or literals, such as
    `SELECT count(*) FROM 'events.parquet'`. `params` holds the values of
    its parameters; see the LazyFrame overload."""
    return sql(query, Dict[String, LazyFrame](), params)


def _parameters(values: List[AnyValue]) raises -> List[SqlParameter]:
    """Each value as the literal that writes it. The parser puts that
    literal where the parameter is, so every rule for a written literal
    holds for a parameter without being stated twice: a whole number takes
    the type of the column it meets, text compared with a date is read as a
    date, and a constant filter is pushed into the scan."""
    var out = List[SqlParameter]()
    for i in range(len(values)):
        ref value = values[i]
        var dtype = value.dtype()
        if value.is_null():
            out.append(SqlParameter(NULL_LITERAL, "", False, False))
        elif dtype == DataType.BOOL:
            var truth = value.bool()
            out.append(
                SqlParameter(
                    BOOL_LITERAL, "true" if truth else "false", truth, False
                )
            )
        elif dtype == DataType.STRING:
            out.append(
                SqlParameter(STRING_LITERAL, value.string(), False, False)
            )
        elif dtype.is_integer() or dtype.is_decimal():
            # A decimal's text has a point when its scale is above zero,
            # which is how a written number says it is a decimal.
            var written = String(value)
            var negative = written.startswith("-")
            var digits = String(written[byte = Int(negative) :])
            out.append(SqlParameter(NUMBER_LITERAL, digits^, False, negative))
        elif dtype.is_float():
            var number = Float64(0)
            if dtype == DataType.FLOAT64:
                number = value.float64()
            elif dtype == DataType.FLOAT32:
                number = Float64(value.float32())
            else:
                number = Float64(value.float16())
            out.append(
                SqlParameter(
                    FLOAT_LITERAL,
                    String(bitcast[DType.int64](number)),
                    False,
                    False,
                )
            )
        elif dtype.is_date():
            out.append(SqlParameter(DATE_LITERAL, String(value), False, False))
        elif dtype.is_datetime():
            # A TIMESTAMP holds microseconds. Finer ticks are kept only when
            # they lose nothing; dropping digits would change which rows an
            # equality matches.
            var ticks = value.to_physical()
            var per_second = dtype.per_second()
            if per_second > 1000000:
                var finer = per_second // 1000000
                if ticks % finer != 0:
                    raise Error(
                        "sql(): parameter "
                        + String(i + 1)
                        + " is a timestamp with a fraction finer than a"
                        + " microsecond, which a SQL TIMESTAMP cannot hold"
                    )
                ticks = ticks // finer
            else:
                ticks = ticks * (1000000 // per_second)
            # The stored value counts from 1970 in UTC, so a value with a
            # time zone is written as its UTC time and marked WITH TIME ZONE.
            out.append(
                SqlParameter(
                    TIMESTAMP_LITERAL,
                    format_temporal(ticks, DataType.datetime("us", "")),
                    dtype.time_zone().byte_length() > 0,
                    False,
                )
            )
        else:
            raise Error(
                "sql(): parameter "
                + String(i + 1)
                + " is a "
                + String(dtype)
                + " value; a parameter is a number, text, a boolean, a date,"
                + " a timestamp or null"
            )
    return out^


def _float_value(bits: String) raises -> Float64:
    """The float a FLOAT_LITERAL's text holds: its 64 bits as a signed whole
    number."""
    return bitcast[DType.float64](Int64(Int(bits)))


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

    var tables: List[String]
    """The names that may qualify a column, in lower case."""
    var names: List[String]
    """The tables' columns, as the frame being built names them."""
    var labels: List[String]
    """Each column's name in the query. `names` differ where two tables have
    a column of one name, and where a join keeps one of two equal keys."""
    var owners: List[Int]
    """Each column's position in `tables`."""
    var hidden: List[Bool]
    """Columns that need a qualifier, as USING keeps one of two."""
    var first: Int
    """The first column in view: ON sees only the tables it joins."""
    var last: Int
    var levels: List[Int]
    """Where the columns of each subquery begin, after those of the queries
    around it, the innermost last. A name means a column of the innermost
    query that has one."""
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

    def __init__(out self, table: String, var empty: DataFrame):
        self.tables = [table.lower()]
        self.names = empty.columns()
        self.labels = self.names.copy()
        self.owners = List[Int](length=len(self.names), fill=0)
        self.hidden = List[Bool](length=len(self.names), fill=False)
        self.first = 0
        self.last = len(self.names)
        self.levels = List[Int]()
        self.empty = empty^
        self.outputs = List[_Output]()
        self.clause = "SELECT"
        self.computed = Dict[String, String]()

    def within(self, clause: String) -> Self:
        var out = self.copy()
        out.clause = clause
        return out^

    def append(mut self, other: Self) raises:
        """Add the columns of another table or join."""
        for owner in other.owners:
            self.owners.append(owner + len(self.tables))
        self.tables.extend(other.tables.copy())
        self.names.extend(other.names.copy())
        self.labels.extend(other.labels.copy())
        self.hidden.extend(other.hidden.copy())
        self.last = len(self.names)
        self.empty = self.empty.hstack(other.empty._columns)

    def add_computed(mut self, name: String, value: Series) raises:
        """Add a subquery's result, which no name in the query means."""
        self.names.append(name)
        self.labels.append("")
        self.owners.append(0)
        self.hidden.append(True)
        self.last = len(self.names)
        self.empty = self.empty.hstack([value.alias(name)])

    def add_shown(mut self, at: Int, name: String):
        """Put a new column before `at` and hide that one. It belongs to no
        table, so a qualified name never means it."""
        self.tables.append("")
        self.names.insert(at, name)
        self.labels.insert(at, self.labels[at].copy())
        self.owners.insert(at, len(self.tables) - 1)
        self.hidden.insert(at, False)
        self.hidden[at + 1] = True
        self.last = len(self.names)


@fieldwise_init
struct _Key(Copyable):
    """One side of a join's equality: an expression, and its column if it is
    only a column."""

    var name: String
    var expr: Expr
    var dtype: DataType


struct _Keys(Copyable):
    """The key columns of one side of a join, and those still to compute."""

    var names: List[String]
    var computed: List[Expr]

    def __init__(out self):
        self.names = List[String]()
        self.computed = List[Expr]()

    def add(
        mut self, key: _Key, mut used: Dict[String, Bool], copied: Bool = False
    ):
        """Add a key, under a name of its own if `copied`, if it is not a
        column or if that column is a key already."""
        var name = key.name.copy()
        if name == "" or copied or name in self.names:
            name = "__sql_on_" + String(len(used))
            used[name] = True
            self.computed.append(key.expr.alias(name))
        self.names.append(name^)

    def added_to(self, frame: LazyFrame) raises -> LazyFrame:
        if len(self.computed) == 0:
            return frame.copy()
        return frame.with_columns(self.computed)

    def only_where(
        mut self,
        frame: LazyFrame,
        condition: Expr,
        mut used: Dict[String, Bool],
    ) raises -> LazyFrame:
        """Make the first key null in rows where `condition` is not true."""
        var name = "__sql_on_" + String(len(used))
        used[name] = True
        var key = when(condition).then(col(self.names[0])).end()
        self.names[0] = name
        return frame.with_columns(key.alias(name))


@fieldwise_init
struct _Condition(Copyable):
    """A part of an ON or WHERE that must hold, seeing columns `first` to
    `last`. For an equality between two sets of tables, `left` and `right`
    are its sides and `left_inputs` and `right_inputs` what they read."""

    var expr: Int
    var clause: String
    var first: Int
    var last: Int
    var left: Int
    var right: Int
    var left_inputs: List[Int]
    var right_inputs: List[Int]
    var inputs: List[Int]

    def is_key(self) -> Bool:
        return len(self.left_inputs) > 0


struct _From(Movable):
    """The tables of a FROM clause that inner joins combine in any order, and
    the conditions that combine them."""

    var scope: _Scope
    var frames: List[LazyFrame]
    var input_of: List[Int]
    """Each column's position in `frames`."""
    var conditions: List[_Condition]

    def __init__(out self, var scope: _Scope, var frame: LazyFrame):
        self.input_of = List[Int](length=len(scope.names), fill=0)
        self.scope = scope^
        self.frames = [frame^]
        self.conditions = List[_Condition]()

    def append(mut self, var other: Self) raises:
        var columns = len(self.scope.names)
        for input in other.input_of:
            self.input_of.append(input + len(self.frames))
        for condition in other.conditions:
            var moved = condition.copy()
            moved.first += columns
            moved.last += columns
            for ref input in moved.inputs:
                input += len(self.frames)
            for ref input in moved.left_inputs:
                input += len(self.frames)
            for ref input in moved.right_inputs:
                input += len(self.frames)
            self.conditions.append(moved^)
        self.frames.extend(other.frames.copy())
        self.scope.append(other.scope)


def _only_value(name: String) -> Expr:
    """The value of the one row there is, or null if there is none."""
    return col(name).implode().list().item(allow_empty=True).alias(name)


def _distinct(names: List[String]) -> List[String]:
    var out = List[String]()
    for name in names:
        if name not in out:
            out.append(name)
    return out^


struct _Binder(Movable):
    var tree: SqlTree
    var frames: Dict[String, LazyFrame]
    var common_names: List[String]
    """WITH queries in scope, the innermost last."""
    var common: List[LazyFrame]
    var used: Dict[String, Bool]
    """Column names the tables of the current FROM have taken."""
    var expanding: List[String]
    """Aliases being replaced by their expressions, to stop one that refers
    to itself."""
    var windows: List[Int]
    """The current query's WINDOW clause."""
    var enclosing: List[_Scope]
    """The FROM of each query being planned, the innermost last: what a name
    that no plan reaches may have meant, for the error."""

    def __init__(out self, var tree: SqlTree, frames: Dict[String, LazyFrame]):
        self.tree = tree^
        self.frames = frames.copy()
        self.common_names = List[String]()
        self.common = List[LazyFrame]()
        self.used = Dict[String, Bool]()
        self.expanding = List[String]()
        self.windows = List[Int]()
        self.enclosing = List[_Scope]()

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
        var out: LazyFrame
        if query.kind == SELECT_QUERY:
            out = self.select(index)
        else:
            if query.kind == VALUES_QUERY:
                out = self.values(query)
            else:
                out = self.combined(query)
            out = self.ordered(query, out)
        while len(self.common) > outside:
            _ = self.common.pop()
            _ = self.common_names.pop()
        return out^

    def values(mut self, query: SqlQuery) raises -> LazyFrame:
        """The rows of VALUES, with columns `col0`, `col1` and so on."""
        var row = DataFrame([Series(_ROW, Column[Bool]([True]))])
        var scope = _Scope("", row.clear())
        scope.last = 0
        scope.clause = "VALUES"
        var columns = List[Expr]()
        var names = List[String]()
        for i in range(len(query.rows[0])):
            var args = List[Int]()
            for values in query.rows:
                args.append(values[i])
            var bound = self.bind_all(args, scope)
            var items = List[Expr]()
            var dtype = DataType.NULL
            for item in self.matched(bound, args, scope):
                items.append(item.copy())
                var next = self.dtype(_Bound(item.copy()), scope)
                if next != dtype:
                    dtype = self.common_type(dtype, next)
            for ref item in items:
                item = item.cast(dtype)
            names.append("col" + String(i))
            var list = concat_list(items)
            self.check(list, args[0], scope)
            columns.append(list.alias(names[i]))
        return row.select_exprs(columns).explode(names).lazy()

    def combined(mut self, query: SqlQuery) raises -> LazyFrame:
        """UNION, INTERSECT or EXCEPT: columns pair by position and take the
        left names. Nulls count as equal."""
        var name = query.operator.upper()
        var left = self.query(query.left)
        var right = self.query(query.right)
        var at = self.tree.queries[query.right].start
        var left_empty = self.schema_of(left, query.start)
        var right_empty = self.schema_of(right, at)
        if left_empty.width() != right_empty.width():
            raise self.error(
                at,
                name
                + " needs as many columns on both sides, got "
                + String(left_empty.width())
                + " and "
                + String(right_empty.width()),
            )
        var left_exprs = List[Expr]()
        var right_exprs = List[Expr]()
        var names = left_empty.columns()
        var right_names = right_empty.columns()
        for i in range(len(names)):
            var a = left_empty.column(names[i]).dtype()
            var b = right_empty.column(right_names[i]).dtype()
            var dtype = a
            if a != b:
                try:
                    dtype = self.common_type(a, b)
                except:
                    raise self.error(
                        at,
                        "column "
                        + String(i + 1)
                        + " is "
                        + String(a)
                        + " on the left of "
                        + name
                        + " and "
                        + String(b)
                        + " on the right; CAST one of them",
                    )
            left_exprs.append(col(names[i]).cast(dtype).alias(names[i]))
            right_exprs.append(col(right_names[i]).cast(dtype).alias(names[i]))
        if query.operator != "union":
            left_exprs.append(lit(True).alias(_FROM_LEFT))
            right_exprs.append(lit(False).alias(_FROM_LEFT))
        var both = concat(
            [left.select_exprs(left_exprs), right.select_exprs(right_exprs)]
        )
        if query.operator == "union":
            return both^ if query.keep_duplicates else both.unique()
        if query.keep_duplicates:
            return self.combined_copies(both, names, query.operator)
        # One row for each distinct row, with which sides it came from.
        var found = both.group_by(names).agg(
            [
                col(_FROM_LEFT).any().alias(_FROM_LEFT),
                (~col(_FROM_LEFT)).any().alias(_FROM_RIGHT),
            ]
        )
        var kept = col(_FROM_LEFT) & (
            col(_FROM_RIGHT) if query.operator
            == "intersect" else ~col(_FROM_RIGHT)
        )
        return found.filter(kept).select(names)

    def combined_copies(
        self, both: LazyFrame, names: List[String], operator: String
    ) raises -> LazyFrame:
        """INTERSECT ALL or EXCEPT ALL over the rows of both sides: a row the
        left side holds m times and the right side n times stays min(m, n)
        times, or m - n times."""
        var left = col(_FROM_LEFT).cast(DataType.INT64).sum()
        var right = (~col(_FROM_LEFT)).cast(DataType.INT64).sum()
        var copies = col(_FROM_LEFT) - col(_FROM_RIGHT)
        if operator == "intersect":
            copies = min_horizontal([col(_FROM_LEFT), col(_FROM_RIGHT)])
        return (
            both.group_by(names)
            .agg([left.alias(_FROM_LEFT), right.alias(_FROM_RIGHT)])
            .with_columns([copies.alias(_COPIES)])
            .filter(col(_COPIES) > Expr(0))
            .with_columns([col(_COPIES).repeat_by(col(_COPIES)).alias(_COPIES)])
            .explode(_COPIES)
            .select(names)
        )

    def ordered(
        mut self, query: SqlQuery, frame: LazyFrame
    ) raises -> LazyFrame:
        """ORDER BY and LIMIT after VALUES or a set operation, whose keys may
        read only the result's columns."""
        var out = frame.copy()
        if len(query.order_by) > 0:
            var scope = _Scope("", self.schema_of(frame, query.start))
            scope.clause = "ORDER BY"
            for i in range(len(scope.names)):
                var column = self.column_at(i, query.start)
                scope.outputs.append(_Output(scope.names[i], column))
            var keys = self.order_keys(query.order_by, scope)
            out = self.sort(out, scope, keys).select(scope.names)
        if query.limit >= 0 or query.offset > 0:
            out = out.slice(query.offset, query.limit)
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
        var windows_around = self.windows.copy()
        self.windows = query.windows.copy()
        self.refuse_windows(query)

        var around = self.used.copy()
        self.used = Dict[String, Bool]()
        var frame: LazyFrame
        var scope: _Scope
        if query.table < 0:
            var row = DataFrame([Series(_ROW, Column[Bool]([True]))])
            frame = row.lazy()
            scope = _Scope("", row.clear())
            scope.last = 0
            scope.names = List[String]()
        else:
            # The parts of WHERE that read only the kept side of an outer
            # join filter that side before the join.
            var parts = List[Int]()
            if query.where_ >= 0:
                self.split(query.where_, "and", parts)
            var count = len(parts)
            var tables = self.from_tables(query.table, parts)
            self.enclosing.append(tables.scope.copy())
            if len(parts) < count:
                var written = List[Int]()
                self.split(query.where_, "and", written)
                query.where_ = -1
                for part in written:
                    if part in parts:
                        query.where_ = part if query.where_ < 0 else self.both(
                            "and", query.where_, part
                        )
                    else:
                        # A name must still mean one column of all of FROM.
                        var read = List[Int]()
                        self.find_columns(
                            part, tables.scope.within("WHERE"), read
                        )
            tables.scope.outputs = self.outputs(index, tables.scope)
            if query.where_ >= 0 and (
                len(tables.frames) > 1 or self.has_subquery(query.where_)
            ):
                self.add_conditions(tables, query.where_, "WHERE", 0)
                query.where_ = -1
            frame = self.joined(tables)
            scope = tables.scope.copy()
        if query.table < 0:
            self.enclosing.append(scope.copy())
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
        if query.qualify >= 0:
            self.find_aggregates(query.qualify, scope, aggregates)
        for key in order:
            self.find_aggregates(key.expr, scope, aggregates)
        var grouped = (
            len(keys) > 0
            or len(aggregates) > 0
            or query.having >= 0
            or query.group_by_all
            or query.grouping_sets
        )
        if grouped:
            var sets = self.grouping_sets(index, scope, aggregates)
            if len(sets) > 0:
                frame = self.aggregate_sets(frame, scope, sets, aggregates)
            else:
                frame = self.aggregate(frame, scope, keys, aggregates)
            if query.having >= 0 and self.has_subquery(query.having):
                frame = self.filtered(
                    frame, scope, _distinct(scope.names), query.having
                )
            elif query.having >= 0:
                frame = frame.filter(self.condition(query.having, scope))
        for i in range(len(scope.outputs)):
            var expr = scope.outputs[i].expr
            var lowered = self.without_subqueries(expr, frame, scope)
            if lowered != expr:
                scope.outputs[i].expr = lowered
                for ref key in order:
                    if key.expr == expr:
                        key.expr = lowered
        for ref key in order:
            key.expr = self.without_subqueries(key.expr, frame, scope)
        var qualify = self.with_windows(query, frame, scope, order)
        if qualify >= 0:
            frame = frame.filter(self.condition(qualify, scope))

        var distinct = query.distinct and len(query.distinct_on) == 0
        if distinct:
            frame = self.project(frame, scope).unique()
            frame = self.sort_distinct(frame, scope, order)
        else:
            frame = self.sort(frame, scope, order)
        if len(query.distinct_on) > 0:
            frame = self.first_of_each(
                frame, scope, query.distinct_on, len(order) > 0
            )
        if query.limit >= 0 or query.offset > 0:
            frame = frame.slice(query.offset, query.limit)
        self.used = around^
        self.windows = windows_around^
        var out = frame^ if distinct else self.project(frame, scope)
        _ = self.enclosing.pop()
        return out^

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
                for at in range(len(scope.names)):
                    if node.qualifier != "":
                        ref owner = scope.tables[scope.owners[at]]
                        if owner != node.qualifier.lower():
                            continue
                    elif scope.hidden[at]:
                        continue
                    ref label = scope.labels[at]
                    var column = SqlExpr(COLUMN, node.start, node.end, label)
                    column.column = at
                    self.tree.exprs.append(column^)
                    found.append(_Output(label, len(self.tree.exprs) - 1))
                continue
            var label = item.alias.copy()
            if label == "":
                label = self.tree.source(item.expr)
                if node.kind == COLUMN:
                    var at = self.find_column(node, scope)
                    label = scope.labels[at] if at >= 0 else node.text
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

    # Joins ----------------------------------------------------------------

    def from_tables(
        mut self,
        index: Int,
        mut where_: List[Int],
        required: List[Int] = List[Int](),
    ) raises -> _From:
        """The tables of a FROM clause or of one side of a join. The parts of
        `where_` an outer join applies to the side it keeps leave the list.
        `required` holds the ON parts of the inner joins around this one:
        like WHERE, they must be true of every row that leaves those joins.
        """
        var table = self.tree.tables[index].copy()
        if table.kind != TABLE_JOIN:
            return self.one_table(index)
        var below = required.copy()
        if table.join == "inner" and table.on >= 0:
            self.split(table.on, "and", below)
        # A side the join may fill with nulls must not take WHERE parts:
        # one moved there removes that side's rows before the join, which
        # then null-extends the other side's rows they matched, and those
        # rows no longer meet the part that should have removed them. Each
        # part still holds for every row that leaves this join, so it goes
        # down as a required condition, which only lets an outer join below
        # become inner. That is sound there too: the rows it drops are
        # untrue of the part, and so is every row made from them, matched
        # or null-extended, as their columns stay null.
        var filled = below.copy()
        for part in where_:
            filled.append(part)
        var none = List[Int]()
        var left: _From
        if table.join == "right" or table.join == "full":
            left = self.from_tables(table.left, none, filled)
        else:
            left = self.from_tables(table.left, where_, below)
        var right: _From
        if table.join == "semi" or table.join == "anti":
            # These joins show only their left side. A name in WHERE or in
            # an ON above never means a column of the right side, even one
            # spelled the same, so no condition from outside reaches it.
            right = self.from_tables(table.right, none)
        elif table.join == "left" or table.join == "full":
            right = self.from_tables(table.right, none, filled)
        else:
            right = self.from_tables(table.right, where_, below)
        for name in right.scope.tables:
            if name != "" and name in left.scope.tables:
                raise self.error(
                    table.start,
                    "two tables are named '" + name + "'; give one an alias",
                )
        var columns = len(left.scope.names)
        # A RIGHT join with USING shows that column in the type both sides
        # share, and an inner join in the left side's, so it stays as it is.
        if table.join == "left" and self.drops_unmatched_rows(
            where_, required, right.scope, left.scope
        ):
            table.join = "inner"
        elif (
            table.join == "right"
            and len(table.using) == 0
            and self.drops_unmatched_rows(
                where_, required, left.scope, right.scope
            )
        ):
            table.join = "inner"
        if table.join == "inner" or table.join == "cross":
            for condition in right.conditions:
                if condition.clause == _USING:
                    for arg in self.tree.exprs[condition.expr].args.copy():
                        self.tree.exprs[arg].column += columns
            left.append(right^)
            if table.on >= 0:
                self.add_conditions(left, table.on, "ON", 0)
            self.add_using(left, table, columns)
            return left^
        if table.join == "right":
            self.filter_kept_side(right, where_)
        elif table.join != "full":
            self.filter_kept_side(left, where_)
        return self.outer_join(table, left^, right^)

    def drops_unmatched_rows(
        self,
        where_: List[Int],
        required: List[Int],
        filled: _Scope,
        kept: _Scope,
    ) -> Bool:
        """Whether a LEFT or RIGHT join gives the rows an inner join does.

        For a row of the `kept` side with no match, the join adds one row
        whose `filled` columns are all null. If some condition every result
        row must meet cannot be true of such a row, none of them is in the
        result, and what is left is the inner join. The inner join's tables
        can then be joined in any order with the rest of FROM, where the
        outer join had to be computed whole before anything used its right
        side.
        """
        for part in where_:
            if self.untrue_without(part, filled, kept):
                return True
        for part in required:
            if self.untrue_without(part, filled, kept):
                return True
        return False

    def untrue_without(self, expr: Int, filled: _Scope, kept: _Scope) -> Bool:
        """Whether `expr` is false or null in every row whose `filled`
        columns are all null. False when that is not certain."""
        if self.null_without(expr, filled, kept):
            return True
        ref node = self.tree.exprs[expr]
        if node.kind == BINARY and (node.text == "and" or node.text == "or"):
            # One untrue operand settles an AND; an OR needs both.
            var first = self.untrue_without(node.args[0], filled, kept)
            var second = self.untrue_without(node.args[1], filled, kept)
            return (first and second) if node.text == "or" else (
                first or second
            )
        if node.kind == IS_NULL:
            # `x IS NOT NULL` is false of a null x; `x IS NULL` is true.
            return node.negated and self.null_without(
                node.args[0], filled, kept
            )
        if node.kind == IS_BOOL and not node.negated:
            # `x IS TRUE` and `x IS FALSE` are false of a null x, and
            # `x IS TRUE` of any x that is not true. Their negations are
            # true of a null.
            if node.flag:
                return self.untrue_without(node.args[0], filled, kept)
            return self.null_without(node.args[0], filled, kept)
        return False

    def null_without(self, expr: Int, filled: _Scope, kept: _Scope) -> Bool:
        """Whether `expr` is null in every row whose `filled` columns are
        all null: it is one of those columns, or an operation that is null
        whenever a given operand is, over such an operand. Anything that can
        turn a null into a value (IS NULL, COALESCE, CASE, OR, a function, a
        subquery) is not, and neither is a name both sides have."""
        ref node = self.tree.exprs[expr]
        if node.query >= 0 or node.window >= 0 or node.filter >= 0:
            return False
        if node.kind == COLUMN:
            if node.column >= 0:
                return False
            try:
                if node.qualifier != "":
                    return (
                        node.qualifier.lower() in filled.tables
                        and self.find_column(node, filled) >= 0
                    )
                return (
                    self.find_column(node, filled) >= 0
                    and self.find_column(node, kept) < 0
                )
            except error:
                return False
        if (
            node.kind == UNARY
            or node.kind == CAST
            or node.kind == BETWEEN
            or node.kind == LIKE
            or node.kind == IN_LIST
        ):
            # Null whenever the value tested or converted is.
            return self.null_without(node.args[0], filled, kept)
        if node.kind == BINARY and (" " + node.text + " ") in _NULL_IF_EITHER:
            return self.null_without(
                node.args[0], filled, kept
            ) or self.null_without(node.args[1], filled, kept)
        return False

    def filter_kept_side(
        mut self, mut kept: _From, mut where_: List[Int]
    ) raises:
        """Move the parts of WHERE that read only `kept`, the side of an
        outer join whose rows all come through it, to that side. Such a part
        keeps or drops each of the side's rows whatever the join pairs it
        with, so filtering first gives the same rows from a smaller join."""
        var rest = List[Int]()
        for part in where_:
            var read = List[Int]()
            if self.reads_only(part, kept.scope):
                self.find_columns(part, kept.scope, read)
            if len(read) > 0:
                self.add_conditions(kept, part, "WHERE", 0)
            else:
                rest.append(part)
        where_ = rest^

    def reads_only(self, expr: Int, scope: _Scope) -> Bool:
        """Whether `expr` is a value of each row of `scope`'s tables alone:
        every name in it is one of their columns, and it has no subquery,
        aggregate or window."""
        ref node = self.tree.exprs[expr]
        if node.query >= 0 or node.window >= 0 or node.filter >= 0:
            return False
        if node.kind == CALL and is_aggregate(node.text):
            return False
        if node.kind == COLUMN:
            if node.column >= 0:
                return False
            if node.qualifier != "" and (
                node.qualifier.lower() not in scope.tables
            ):
                return False
            try:
                return self.find_column(node, scope) >= 0
            except error:
                return False
        for arg in node.args:
            if not self.reads_only(arg, scope):
                return False
        return True

    def one_table(mut self, index: Int) raises -> _From:
        var source = self.table(index)
        var at = self.tree.tables[index].start
        var scope = _Scope(source[1], self.schema_of(source[0], at))
        # A frame's column names are distinct, so a name an earlier table
        # has gets another one here.
        var renamed = Dict[String, String]()
        for ref name in scope.names:
            var free = name.copy()
            var count = 0
            while free in self.used:
                count += 1
                free = name + "__sql_" + String(count)
            self.used[free] = True
            if count > 0:
                renamed[name] = free
                name = free^
        if len(renamed) == 0:
            return _From(scope^, source[0].copy())
        scope.empty = scope.empty.rename(renamed)
        return _From(scope^, source[0].rename(renamed))

    def add_using(
        mut self, mut tables: _From, table: SqlTable, columns: Int
    ) raises:
        """Conditions for USING, which names columns both sides have. The
        left side starts at column 0 and the right at `columns`."""
        for name in table.using:
            var sides = List[Int]()
            for side in range(2):
                var node = SqlExpr(COLUMN, table.start, table.start, name)
                tables.scope.first = columns if side else 0
                tables.scope.last = len(tables.scope.names) if side else columns
                node.column = self.find_column(node, tables.scope)
                if node.column < 0:
                    raise self.error(
                        table.start,
                        "USING needs a column '"
                        + name
                        + "' on both sides of the join",
                    )
                self.tree.exprs.append(node^)
                sides.append(len(self.tree.exprs) - 1)
            tables.scope.first = 0
            tables.scope.last = len(tables.scope.names)
            tables.scope.hidden[self.tree.exprs[sides[1]].column] = True
            var equal = SqlExpr(BINARY, table.start, table.start, "=", sides^)
            self.tree.exprs.append(equal^)
            self.add_conditions(tables, len(self.tree.exprs) - 1, _USING, 0)

    def add_conditions(
        mut self, mut tables: _From, expr: Int, clause: String, first: Int
    ) raises:
        """Split a condition on AND, and note what each part reads."""
        var parts = List[Int]()
        self.split(expr, "and", parts)
        for part in parts:
            var node = self.tree.exprs[part].copy()
            if node.kind == BINARY and node.text == "or":
                # (k and a) or (k and b) is k and (a or b). A join's key is
                # often written in every branch.
                var common = self.common_conditions(part, tables.scope)
                if len(common) > 0:
                    for each in common:
                        self.add_conditions(tables, each, clause, first)
                    continue
            var condition = _Condition(
                part,
                clause,
                first,
                len(tables.scope.names),
                -1,
                -1,
                List[Int](),
                List[Int](),
                self.inputs(part, tables),
            )
            if (
                node.kind == BINARY
                and node.text == "="
                and not self.has_subquery(part)
            ):
                var left = self.inputs(node.args[0], tables)
                var right = self.inputs(node.args[1], tables)
                var apart = len(left) > 0 and len(right) > 0
                for input in left:
                    apart = apart and input not in right
                if apart:
                    condition.left = node.args[0]
                    condition.right = node.args[1]
                    condition.left_inputs = left^
                    condition.right_inputs = right^
            tables.conditions.append(condition^)

    def split(self, expr: Int, operator: String, mut parts: List[Int]):
        """Append the operands of nested ANDs or ORs."""
        ref node = self.tree.exprs[expr]
        if node.kind == BINARY and node.text == operator:
            for arg in node.args:
                self.split(arg, operator, parts)
        else:
            parts.append(expr)

    def common_conditions(
        mut self, expr: Int, scope: _Scope
    ) raises -> List[Int]:
        """What every branch of an OR requires, then the OR without it. Empty
        if the branches share nothing."""
        var branches = List[Int]()
        self.split(expr, "or", branches)
        var shared = Dict[String, Int]()
        var out = List[Int]()
        for i in range(len(branches)):
            var parts = List[Int]()
            self.split(branches[i], "and", parts)
            var seen = Dict[String, Int]()
            for part in parts:
                var signature = self.signature(part, scope)
                if i == 0 or signature in shared:
                    seen[signature] = part
            shared = seen^
        if len(shared) == 0:
            return out^
        for entry in shared.items():
            out.append(entry.value)
        var rest = -1
        for branch in branches:
            var parts = List[Int]()
            self.split(branch, "and", parts)
            var left = -1
            for part in parts:
                if self.signature(part, scope) not in shared:
                    left = part if left < 0 else self.both("and", left, part)
            if left < 0:
                # This branch needs nothing more, so the OR does not either.
                return out^
            rest = left if rest < 0 else self.both("or", rest, left)
        out.append(rest)
        return out^

    def both(mut self, operator: String, left: Int, right: Int) -> Int:
        self.tree.exprs.append(
            SqlExpr(
                BINARY,
                self.start(left),
                self.tree.exprs[right].end,
                operator,
                [left, right],
            )
        )
        return len(self.tree.exprs) - 1

    def inputs(mut self, expr: Int, tables: _From) raises -> List[Int]:
        """The tables, as positions in `frames`, that `expr` reads."""
        var columns = List[Int]()
        self.find_columns(expr, tables.scope, columns)
        if self.has_subquery(expr):
            self.find_outer_columns(expr, tables.scope, columns)
        var out = List[Int]()
        for column in columns:
            if tables.input_of[column] not in out:
                out.append(tables.input_of[column])
        return out^

    def view(self, scope: _Scope, condition: _Condition) -> _Scope:
        """`scope` as the condition's clause sees it."""
        var out = scope.within(condition.clause)
        out.first = condition.first
        out.last = condition.last
        return out^

    def joined(mut self, mut tables: _From) raises -> LazyFrame:
        """Join the tables on their conditions. Joins by key come before
        pairing every row, whatever order the query lists the tables in; the
        optimizer then picks the order among them."""
        var count = len(tables.frames)
        var part_of = List[Int](capacity=count)
        for i in range(count):
            part_of.append(i)
        var done = List[Bool](length=len(tables.conditions), fill=False)
        for i in range(count):
            self.filter_part(tables, part_of, i, done)
        for _ in range(count - 1):
            var next = self.next_join(tables, part_of, done)
            var left = next[0]
            var right = next[1]
            self.join_parts(tables, part_of, left, right, done)
            for ref part in part_of:
                if part == right:
                    part = left
            self.filter_part(tables, part_of, left, done)
        for i in range(len(done)):
            # What reads no column, as WHERE false.
            if not done[i] and not self.has_subquery(tables.conditions[i].expr):
                ref condition = tables.conditions[i]
                var scope = self.view(tables.scope, condition)
                tables.frames[0] = tables.frames[0].filter(
                    self.condition(condition.expr, scope)
                )
                done[i] = True
        self.filter_by_subqueries(tables, part_of, 0, done, True)
        return tables.frames[0].copy()

    def part(self, inputs: List[Int], part_of: List[Int]) -> Int:
        """The part all `inputs` are in, or -1."""
        var out = -1
        for input in inputs:
            if out >= 0 and part_of[input] != out:
                return -1
            out = part_of[input]
        return out

    def filter_part(
        mut self,
        mut tables: _From,
        part_of: List[Int],
        part: Int,
        mut done: List[Bool],
    ) raises:
        """Apply the conditions that read only tables already joined."""
        var keep = Optional[Expr]()
        for i in range(len(done)):
            ref condition = tables.conditions[i]
            if done[i] or self.part(condition.inputs, part_of) != part:
                continue
            if self.has_subquery(condition.expr):
                continue
            done[i] = True
            var scope = self.view(tables.scope, condition)
            var value = self.condition(condition.expr, scope)
            keep = keep.value() & value if keep else value^
        if keep:
            tables.frames[part] = tables.frames[part].filter(keep.value())
        self.filter_by_subqueries(tables, part_of, part, done, False)

    def next_join(
        self, tables: _From, part_of: List[Int], done: List[Bool]
    ) -> Tuple[Int, Int]:
        """The two parts to join next: those an equality connects, else those
        any condition does, else the first two."""
        var best = (-1, -1)
        for i in range(len(done)):
            ref condition = tables.conditions[i]
            if done[i] or not condition.is_key():
                continue
            var left = self.part(condition.left_inputs, part_of)
            var right = self.part(condition.right_inputs, part_of)
            if left < 0 or right < 0:
                continue
            var pair = (min(left, right), max(left, right))
            if best[0] < 0 or pair[0] < best[0]:
                best = pair
        if best[0] >= 0:
            return best
        for i in range(len(done)):
            ref condition = tables.conditions[i]
            if done[i] or len(condition.inputs) == 0:
                continue
            var first = part_of[condition.inputs[0]]
            for input in condition.inputs:
                if part_of[input] != first:
                    return (
                        min(first, part_of[input]),
                        max(first, part_of[input]),
                    )
        for part in part_of:
            if part != part_of[0]:
                return (part_of[0], part)
        return best

    def join_parts(
        mut self,
        mut tables: _From,
        part_of: List[Int],
        left: Int,
        right: Int,
        mut done: List[Bool],
    ) raises:
        var keys = List[Tuple[Int, Int]]()
        var views = List[Int]()
        for i in range(len(done)):
            ref condition = tables.conditions[i]
            if done[i] or not condition.is_key():
                continue
            var a = self.part(condition.left_inputs, part_of)
            var b = self.part(condition.right_inputs, part_of)
            if a == left and b == right:
                keys.append((condition.left, condition.right))
            elif a == right and b == left:
                keys.append((condition.right, condition.left))
            else:
                continue
            views.append(i)
            done[i] = True
        if len(keys) == 0:
            tables.frames[left] = tables.frames[left].join(
                tables.frames[right], how="cross"
            )
            return
        var left_keys = _Keys()
        var right_keys = _Keys()
        # The join keeps one column of two equal keys. The right one's name
        # then means the left one, if their values are the same exactly.
        var merged = Dict[String, String]()
        for i in range(len(keys)):
            var scope = self.view(tables.scope, tables.conditions[views[i]])
            var pair = self.key_pair(keys[i][0], keys[i][1], scope)
            ref a = pair[0]
            ref b = pair[1]
            left_keys.add(a, self.used)
            if (
                a.name != ""
                and b.name != ""
                and a.dtype == b.dtype
                and not a.dtype.is_float()
                and b.name not in right_keys.names
            ):
                merged[b.name] = a.name
                right_keys.names.append(b.name)
            else:
                right_keys.add(b, self.used, copied=True)
        tables.frames[left] = left_keys.added_to(tables.frames[left]).join(
            right_keys.added_to(tables.frames[right]),
            left_on=left_keys.names,
            right_on=right_keys.names,
            how="inner",
        )
        for ref name in tables.scope.names:
            if name in merged:
                name = merged[name].copy()

    def key_pair(
        mut self, left: Int, right: Int, scope: _Scope
    ) raises -> Tuple[_Key, _Key]:
        """The two sides of an equality as join keys."""
        var args: List[Int] = [left, right]
        var values = self.bind_all(args, scope)
        var types = [
            self.key_dtype(values[0], left, scope),
            self.key_dtype(values[1], right, scope),
        ]
        var names = [
            self.column_read(left, scope),
            self.column_read(right, scope),
        ]
        if types[0] != types[1] and not (
            types[0].is_numeric() and types[1].is_numeric()
        ):
            var sides = self.matched(values, args, scope)
            self.check(_compare("=", sides[0], sides[1]), left, scope)
            return (
                _Key("", sides[0].copy(), types[0]),
                _Key("", sides[1].copy(), types[1]),
            )
        var keys = (
            _Key(names[0], values[0].expr.copy(), types[0]),
            _Key(names[1], values[1].expr.copy(), types[1]),
        )
        if types[0] != types[1]:
            var common = self.common_type(types[0], types[1])
            if types[0] != common:
                keys[0] = _Key("", values[0].expr.cast(common), common)
            if types[1] != common:
                keys[1] = _Key("", values[1].expr.cast(common), common)
        return keys^

    def common_type(self, a: DataType, b: DataType) raises -> DataType:
        """The type that holds the values of two columns."""
        if a == DataType.NULL or (a.is_date() and b.is_datetime()):
            return b
        if b == DataType.NULL or (a.is_datetime() and b.is_date()):
            return a
        var none = DataFrame([Series(_ROW, Column[Bool]([True]))]).clear()
        return self.dtype(
            _Bound(coalesce([null(a), null(b)])), _Scope("", none^)
        )

    def key_dtype(
        self, value: _Bound, expr: Int, scope: _Scope
    ) raises -> DataType:
        self.check(value.expr, expr, scope)
        return self.dtype(value, scope)

    def outer_join(
        mut self, table: SqlTable, var left: _From, var right: _From
    ) raises -> _From:
        """A join that keeps unmatched rows, or only left rows. Its ON decides
        what matches, so it cannot become a filter of the joined rows."""
        var left_frame = self.joined(left)
        var right_frame = self.joined(right)
        var columns = len(left.scope.names)
        var left_names = _distinct(left.scope.names)
        var right_names = _distinct(right.scope.names)
        var both = _From(left.scope.copy(), left_frame^)
        both.append(_From(right.scope.copy(), right_frame^))
        if table.on >= 0:
            self.add_conditions(both, table.on, "ON", 0)
        self.add_using(both, table, columns)

        # A right join is a left join seen from the other side.
        var swapped = table.join == "right"
        var how = String("left") if swapped else table.join.copy()
        var frame = self.matching(
            both,
            right_names if swapped else left_names,
            left_names if swapped else right_names,
            how,
            1 if swapped else 0,
            table.start,
        )
        if how == "semi" or how == "anti":
            return _From(left.scope.copy(), frame^)
        if len(table.using) == 0 or table.join == "left":
            return _From(both.scope.copy(), frame^)
        # The column USING shows has the value of whichever side has one.
        var merged = List[Expr]()
        for name in table.using:
            var at = -1
            for i in range(columns):
                if not both.scope.hidden[i]:
                    if both.scope.labels[i].lower() == name.lower():
                        at = i
            var other_at = -1
            for i in range(columns, len(both.scope.names)):
                if both.scope.hidden[i]:
                    if both.scope.labels[i].lower() == name.lower():
                        other_at = i
            var shown = "__sql_using_" + String(len(self.used))
            self.used[shown] = True
            merged.append(
                coalesce(
                    [col(both.scope.names[at]), col(both.scope.names[other_at])]
                ).alias(shown)
            )
            var empty = both.scope.empty.column(both.scope.names[at])
            both.scope.empty = both.scope.empty.hstack([empty.alias(shown)])
            both.scope.add_shown(at, shown)
            columns += 1
        return _From(both.scope.copy(), frame.with_columns(merged))

    def matching_bounds(
        mut self,
        both: _From,
        at: Int,
        kept: Int,
        left: LazyFrame,
        right: LazyFrame,
        left_keys: List[String],
        right_keys: List[String],
        negated: Bool,
    ) raises -> Optional[LazyFrame]:
        """A semi or anti join with one comparison of the two sides besides
        its keys, if the smallest and largest right values of each key decide
        it: some value is above x if the largest is, and some value differs
        from x if either of the two does."""
        ref condition = both.conditions[at]
        var node = self.tree.exprs[condition.expr].copy()
        var operator = node.text.copy()
        if node.kind != BINARY or operator not in [
            "!=",
            "<>",
            "<",
            "<=",
            ">",
            ">=",
        ]:
            return None
        var first = self.inputs(node.args[0], both)
        var second = self.inputs(node.args[1], both)
        if len(first) != 1 or len(second) != 1 or first[0] == second[0]:
            return None
        var scope = self.view(both.scope, condition)
        var values = self.bind_all(node.args, scope)
        var sides = self.matched(values, node.args, scope)
        for side in sides:
            # NaN has no place in the order min and max use.
            if self.dtype(_Bound(side.copy()), scope).is_float():
                return None
        var here = 0 if first[0] == kept else 1
        ref value = sides[here]
        ref theirs = sides[1 - here]
        if here == 1 and operator.startswith("<"):
            operator = operator.replace("<", ">")
        elif here == 1 and operator.startswith(">"):
            operator = operator.replace(">", "<")
        var low = self.fresh("low")
        var high = self.fresh("high")
        var found: Expr
        var bounds = List[Expr]()
        if operator.startswith("<"):
            bounds.append(theirs.max().alias(high))
            found = _compare(operator, value, col(high))
        elif operator.startswith(">"):
            bounds.append(theirs.min().alias(low))
            found = _compare(operator, value, col(low))
        else:
            bounds.append(theirs.min().alias(low))
            bounds.append(theirs.max().alias(high))
            found = (value != col(low)) | (value != col(high))
        var keys = List[Expr]()
        for name in right_keys:
            keys.append(col(name))
        var joined = left.join(
            right.group_by(keys).agg(bounds),
            left_on=left_keys,
            right_on=right_keys,
            how="left" if negated else "inner",
        )
        if negated:
            return joined.filter(~found.fill_null(lit(False)))
        return joined.filter(found)

    def matching(
        mut self,
        both: _From,
        kept_names: List[String],
        other_names: List[String],
        how: String,
        kept: Int,
        at: Int,
    ) raises -> LazyFrame:
        """Join the two frames of `both` on its conditions, as `how` says seen
        from frame `kept`. An `inner` join needs an equality."""
        var frames = both.frames.copy()
        var left_keys = _Keys()
        var right_keys = _Keys()
        var own = Optional[Expr]()
        var others = Optional[Expr]()
        var residual = Optional[Expr]()
        var residuals = List[Int]()
        for i in range(len(both.conditions)):
            var condition = both.conditions[i].copy()
            var scope = self.view(both.scope, condition)
            if condition.is_key():
                var first = condition.left_inputs[0] == kept
                var pair = self.key_pair(
                    condition.left if first else condition.right,
                    condition.right if first else condition.left,
                    scope,
                )
                # Copies, since the join drops the right keys.
                left_keys.add(pair[0], self.used, copied=how == "full")
                right_keys.add(
                    pair[1],
                    self.used,
                    copied=how != "semi" and how != "anti",
                )
                continue
            var value = self.condition(condition.expr, scope)
            if len(condition.inputs) == 1 and condition.inputs[0] == kept:
                own = own.value() & value if own else value^
            elif len(condition.inputs) == 1:
                others = others.value() & value if others else value^
            else:
                residual = residual.value() & value if residual else value^
                residuals.append(i)

        var other = 1 - kept
        if others and how != "full":
            # Rows that can match nothing.
            frames[other] = frames[other].filter(others.value())
            others = Optional[Expr]()
        if own and (how == "semi" or how == "inner"):
            frames[kept] = frames[kept].filter(own.value())
            own = Optional[Expr]()
        if how == "full" and (residual or len(left_keys.names) == 0):
            raise self.unsupported(
                at,
                "a FULL JOIN whose ON is not equalities of the two sides is",
            )
        frames[kept] = left_keys.added_to(frames[kept])
        frames[other] = right_keys.added_to(frames[other])
        if len(left_keys.names) > 0:
            # A row failing a condition on its own side matches nothing, as
            # a null key does.
            if own:
                frames[kept] = left_keys.only_where(
                    frames[kept], own.value(), self.used
                )
            if others:
                frames[other] = right_keys.only_where(
                    frames[other], others.value(), self.used
                )
        elif own:
            residual = residual.value() & own.value() if residual else own^
        if not residual and len(left_keys.names) == 0:
            residual = lit(True)
        if (
            len(residuals) == 1
            and len(left_keys.names) > 0
            and (how == "semi" or how == "anti")
        ):
            var bounded = self.matching_bounds(
                both,
                residuals[0],
                kept,
                frames[kept],
                frames[other],
                left_keys.names,
                right_keys.names,
                how == "anti",
            )
            if bounded:
                return bounded.take()
        if residual:
            return conditional_join(
                frames[kept],
                frames[other],
                left_keys.names,
                right_keys.names,
                residual.value(),
                how,
                kept_names,
                other_names,
            )
        return frames[kept].join(
            frames[other],
            left_on=left_keys.names,
            right_on=right_keys.names,
            how=how,
        )

    # Subqueries -----------------------------------------------------------
    #
    # A subquery in an expression becomes a join. EXISTS and IN keep the rows
    # with a match; a subquery used as a value is computed for every key it is
    # compared on and joined to the rows as a column.

    def has_subquery(self, expr: Int) -> Bool:
        ref node = self.tree.exprs[expr]
        if node.query >= 0:
            return True
        for arg in node.args:
            if self.has_subquery(arg):
                return True
        return False

    def fresh(mut self, stem: String) -> String:
        """A column name no table has."""
        var name = "__sql_" + stem + "_" + String(len(self.used))
        self.used[name] = True
        return name^

    def column_at(mut self, at: Int, start: Int) -> Int:
        """An expression for the column at a position of the scope."""
        var node = SqlExpr(COLUMN, start, start, "")
        node.column = at
        self.tree.exprs.append(node^)
        return len(self.tree.exprs) - 1

    def pinned(mut self, expr: Int, scope: _Scope) raises -> Int:
        """`expr` with its names replaced by what they mean in `scope`, which
        they then mean everywhere."""
        var node = self.tree.exprs[expr].copy()
        if node.kind == COLUMN:
            var at = self.find_column(node, scope)
            if at < 0:
                return expr
            node.column = at
        for ref arg in node.args:
            arg = self.pinned(arg, scope)
        self.tree.exprs.append(node^)
        return len(self.tree.exprs) - 1

    def outer_columns(
        mut self, expr: Int, own: _Scope, scope: _Scope, mut found: List[Int]
    ) raises:
        """Append the columns of `scope`, the query around a subquery, that an
        expression in the subquery reads, also from subqueries inside it.
        `own` are the subquery's columns."""
        var node = self.tree.exprs[expr].copy()
        if node.kind == COLUMN and node.column < 0:
            var known = node.qualifier == ""
            known = known or node.qualifier.lower() in own.tables
            if known and self.find_column(node, own) >= 0:
                return
            if node.qualifier != "":
                if node.qualifier.lower() not in scope.tables:
                    return
            var at = self.find_column(node, scope)
            if at >= 0:
                found.append(at)
            return
        if node.query >= 0:
            self.nested_outer_columns(node.query, own, scope, found)
        for arg in node.args:
            self.outer_columns(arg, own, scope, found)

    def nested_outer_columns(
        mut self, index: Int, own: _Scope, scope: _Scope, mut found: List[Int]
    ) raises:
        """Append the columns of `scope` that a subquery inside a subquery
        reads past both. A name means a column of the nearest query that has
        one, so the inner subquery's own columns come first, then `own`."""
        var query = self.tree.queries[index].copy()
        if query.kind != SELECT_QUERY:
            return
        var deeper = own.copy()
        deeper.outputs = List[_Output]()
        deeper.first = 0
        deeper.levels.append(len(deeper.names))
        # The two FROMs side by side need names of their own, as in a join.
        var used = self.used.copy()
        for name in own.names:
            self.used[name] = True
        deeper.append(self.own_scope(query))
        self.used = used^
        for part in self.parts_of(query):
            self.outer_columns(part, deeper, scope, found)

    def parts_of(self, query: SqlQuery) -> List[Int]:
        """The expressions of a subquery that may read the query around it."""
        var parts = List[Int]()
        for item in query.items:
            parts.append(item.expr)
        for expr in [query.where_, query.having, query.qualify]:
            if expr >= 0:
                parts.append(expr)
        for keys in query.group_by:
            parts.extend(keys.copy())
        return parts^

    def own_scope(mut self, query: SqlQuery) raises -> _Scope:
        """What a subquery's FROM provides."""
        if query.table < 0:
            var none = DataFrame([Series(_ROW, Column[Bool]([True]))]).clear()
            var out = _Scope("", none^)
            out.last = 0
            return out^
        var used = self.used.copy()
        var none = List[Int]()
        var out = self.from_tables(query.table, none).scope.copy()
        self.used = used^
        return out^

    def correlated(mut self, index: Int, scope: _Scope) raises -> List[Int]:
        """The columns of `scope` that the subquery reads from the query
        around it."""
        var found = List[Int]()
        var query = self.tree.queries[index].copy()
        if query.kind != SELECT_QUERY:
            return found^
        var own = self.own_scope(query)
        for part in self.parts_of(query):
            self.outer_columns(part, own, scope, found)
        return found^

    def find_outer_columns(
        mut self, expr: Int, scope: _Scope, mut found: List[Int]
    ) raises:
        """Append the columns of `scope` that subqueries in `expr` read."""
        var node = self.tree.exprs[expr].copy()
        if node.query >= 0:
            found.extend(self.correlated(node.query, scope))
        for arg in node.args:
            self.find_outer_columns(arg, scope, found)

    def filter_by_subqueries(
        mut self,
        mut tables: _From,
        part_of: List[Int],
        part: Int,
        mut done: List[Bool],
        rest: Bool,
    ) raises:
        """Apply the conditions with subqueries that read only tables already
        joined, or with `rest` all that remain."""
        for i in range(len(done)):
            var condition = tables.conditions[i].copy()
            if done[i] or not self.has_subquery(condition.expr):
                continue
            if not rest and self.part(condition.inputs, part_of) != part:
                continue
            done[i] = True
            var names = List[String]()
            for at in range(len(tables.scope.names)):
                ref name = tables.scope.names[at]
                if part_of[tables.input_of[at]] == part and name not in names:
                    names.append(name)
            var view = self.view(tables.scope, condition)
            if (
                condition.last == tables.scope.last
                or len(tables.input_of) > condition.last
            ):
                view.last = tables.scope.last
            tables.frames[part] = self.filtered(
                tables.frames[part], view, names, condition.expr
            )
            # Results of subqueries that other conditions could reuse stay.
            for at in range(len(tables.scope.names), len(view.names)):
                var empty = view.empty.column(view.names[at])
                tables.scope.add_computed(view.names[at], empty)
                tables.input_of.append(part)

    def filtered(
        mut self,
        frame: LazyFrame,
        mut scope: _Scope,
        names: List[String],
        expr: Int,
    ) raises -> LazyFrame:
        """The rows of `frame`, whose columns are `names`, for which a
        condition with subqueries is true."""
        var node = self.tree.exprs[expr].copy()
        if node.kind == UNARY and node.text == "not":
            var negated = self.tree.exprs[node.args[0]].copy()
            if negated.kind == EXISTS or negated.kind == IN_QUERY:
                negated.negated = not negated.negated
                node = negated^
        if node.kind == COMPARE_QUERY:
            if (node.text == "=" and not node.flag) or (
                node.text == "!=" and node.flag
            ):
                node.kind = IN_QUERY
                node.negated = node.flag
        if node.query >= 0:
            var rewritten = self.rewritten_subquery(node, scope)
            if rewritten >= 0:
                return self.filtered(frame, scope, names, rewritten)
        # After GROUP BY the rows are groups, which the joins below do not
        # see; the general form below plans those.
        var grouped = scope.clause == ""
        if node.kind == EXISTS and not grouped:
            var reads = self.correlated(node.query, scope)
            if len(reads) > 0:
                var shaped = self.for_exists(
                    self.tree.queries[node.query].copy()
                )
                if shaped[1] == _HAS_ROWS and len(shaped[0].group_by) == 0:
                    self.tree.queries.append(shaped[0].copy())
                    node.query = len(self.tree.queries) - 1
                    return self.filter_exists(frame, scope, names, node, -1)
        if node.kind == IN_QUERY and not self.has_subquery(node.args[0]):
            var reads = self.correlated(node.query, scope)
            if len(reads) > 0 and not node.negated and not grouped:
                return self.filter_exists(
                    frame, scope, names, node, node.args[0]
                )
            if len(reads) == 0:
                return self.filter_in(frame, scope, names, node)
        if node.kind == BINARY and node.text == "and":
            var left = self.filtered(frame, scope, names, node.args[0])
            return self.filtered(left, scope, names, node.args[1])
        var input = frame.copy()
        var lowered = self.without_subqueries(expr, input, scope, strict=True)
        return input.filter(self.condition(lowered, scope))

    def check_correlated(
        self, query: SqlQuery, scope: _Scope, at: Int, grouped: Bool
    ) raises:
        """Refuse the forms of subqueries that read the query around them for
        which there is no join."""
        var what = String()
        if scope.clause == "":
            what = "after GROUP BY"
        elif query.group_by_all or query.grouping_sets:
            what = "with GROUP BY ALL or grouping sets"
        elif not grouped and (query.limit >= 0 or query.offset > 0):
            what = "with LIMIT"
        elif not grouped and (len(query.group_by) > 0 or query.group_by_all):
            what = "with GROUP BY"
        elif not grouped and query.having >= 0:
            what = "with HAVING"
        elif query.qualify >= 0 or len(query.windows) > 0:
            what = "with window functions"
        elif len(query.distinct_on) > 0:
            what = "with DISTINCT ON"
        elif query.table < 0:
            what = "without FROM"
        elif not grouped:
            for item in query.items:
                if self.has_aggregate(item.expr):
                    what = "with an aggregate here"
        if what:
            raise self.unsupported(
                at, "a subquery that reads the outer query " + what + " is"
            )

    def has_aggregate(self, expr: Int) -> Bool:
        ref node = self.tree.exprs[expr]
        if node.kind == CALL and node.window < 0 and is_aggregate(node.text):
            return True
        for arg in node.args:
            if self.has_aggregate(arg):
                return True
        return False

    def filter_exists(
        mut self,
        frame: LazyFrame,
        scope: _Scope,
        names: List[String],
        node: SqlExpr,
        value: Int,
    ) raises -> LazyFrame:
        """Keep the rows for which a subquery that reads them has a row, or
        none if `node` is negated. With `value`, its row must equal that."""
        var query = self.tree.queries[node.query].copy()
        self.check_correlated(query, scope, node.start, False)
        var none = List[Int]()
        var own = self.from_tables(query.table, none)
        var outside = List[Int]()
        if query.where_ >= 0:
            var parts = List[Int]()
            self.split(query.where_, "and", parts)
            for part in parts:
                var reads = List[Int]()
                self.outer_columns(part, own.scope, scope, reads)
                if len(reads) > 0:
                    outside.append(part)
                else:
                    self.add_conditions(own, part, "WHERE", 0)
        var item = -1
        if value >= 0:
            if len(query.items) != 1:
                raise self.error(
                    node.start, "IN needs a subquery of one column"
                )
            item = query.items[0].expr
        var inner = self.joined(own)
        var nested = False
        for part in outside:
            nested = nested or self.has_subquery(part)
        if nested:
            return self.filter_pairs(
                frame, scope, own.scope, inner, outside, node, value, item
            )
        var both = self.beside(frame, scope, own.scope, inner)
        for part in outside:
            self.add_conditions(both, part, "WHERE", 0)
        if value >= 0:
            # The item's own names, not those of the query around it.
            var item_node = self.pinned(item, both.scope)
            self.add_equality(both, self.pinned(value, scope), item_node)
        return self.matching(
            both,
            names,
            _distinct(own.scope.names),
            "anti" if node.negated else "semi",
            0,
            node.start,
        )

    def filter_pairs(
        mut self,
        frame: LazyFrame,
        scope: _Scope,
        own: _Scope,
        inner: LazyFrame,
        outside: List[Int],
        node: SqlExpr,
        value: Int,
        item: Int,
    ) raises -> LazyFrame:
        """`filter_exists` when a subquery inside the subquery reads the rows
        of `frame`, so that some conditions read both sides and a subquery.
        The rows are numbered and joined with the subquery's rows on what
        the conditions allow; each pair is then one row of a query whose
        subqueries read it, planned as any other. A row has a match if some
        pair of it is left."""
        var row = self.fresh("row")
        var numbered = frame.with_row_index(row)
        var rows = scope.copy()
        _ = self.add_result(rows, row, DataType.INT64, node.start)
        var both = self.beside(numbered, rows, own, inner)
        for part in outside:
            self.add_conditions(both, part, "WHERE", 0)
        if value >= 0:
            var item_node = self.pinned(item, both.scope)
            self.add_equality(both, self.pinned(value, rows), item_node)
        var pairs = self.joined(both)
        var paired = self.fresh("row")
        var found = pairs.select_exprs([col(row).alias(paired)]).unique()
        return numbered.join(
            found,
            left_on=[row],
            right_on=[paired],
            how="anti" if node.negated else "semi",
        ).drop([row])

    def beside(
        self,
        frame: LazyFrame,
        scope: _Scope,
        own: _Scope,
        inner: LazyFrame,
    ) raises -> _From:
        """The rows of a query and of its subquery, to be matched."""
        var outer = scope.copy()
        outer.outputs = List[_Output]()
        outer.first = 0
        outer.last = len(outer.names)
        var columns = len(outer.names)
        var both = _From(outer^, frame.copy())
        both.append(_From(own.copy(), inner.copy()))
        both.scope.levels.append(columns)
        return both^

    def add_equality(mut self, mut both: _From, left: Int, right: Int) raises:
        var start = self.start(left)
        self.tree.exprs.append(
            SqlExpr(BINARY, start, start, "=", [left, right])
        )
        self.add_conditions(both, len(self.tree.exprs) - 1, "WHERE", 0)

    def one_column(
        mut self, index: Int, at: Int
    ) raises -> Tuple[LazyFrame, _Scope]:
        """A subquery that gives one column, under a name of its own."""
        var plan = self.query(index)
        var empty = self.schema_of(plan, at)
        if empty.width() != 1:
            raise self.error(
                at,
                "this subquery must give one column, not "
                + String(empty.width()),
            )
        var name = self.fresh("value")
        var old = empty.columns()[0]
        return (
            plan.select_exprs([col(old).alias(name)]),
            _Scope("", empty.rename({old: name})),
        )

    def filter_in(
        mut self,
        frame: LazyFrame,
        scope: _Scope,
        names: List[String],
        node: SqlExpr,
    ) raises -> LazyFrame:
        """Keep the rows whose value a subquery's rows hold, or with NOT IN
        those whose value they do not."""
        var values = self.one_column(node.query, node.start)
        var both = self.beside(frame, scope, values[1], values[0])
        var value = self.pinned(node.args[0], scope)
        var column = self.column_at(len(scope.names), node.start)
        self.add_equality(both, value, column)
        var out = self.matching(
            both,
            names,
            values[1].names,
            "anti" if node.negated else "semi",
            0,
            node.start,
        )
        if not node.negated:
            return out^
        # With a null among the values, or a null to look for, a value that
        # matches none is neither in nor not in them.
        ref name = values[1].names[0]
        var rows = self.fresh("rows")
        var present = self.fresh("present")
        var counts = values[0].select_exprs(
            [row_count().alias(rows), col(name).count().alias(present)]
        )
        var known = self.bind(value, scope).expr.is_not_null()
        return out.join(counts, how="cross").filter(
            (col(rows) == Expr(0)) | ((col(rows) == col(present)) & known)
        )

    def without_subqueries(
        mut self,
        expr: Int,
        mut frame: LazyFrame,
        mut scope: _Scope,
        strict: Bool = False,
    ) raises -> Int:
        """`expr` with each subquery replaced by a column joined to `frame`.
        With `strict`, rows for which `expr` is null are not needed."""
        if not self.has_subquery(expr):
            return expr
        var node = self.tree.exprs[expr].copy()
        var rewritten = self.rewritten_subquery(node, scope)
        if rewritten >= 0:
            return self.without_subqueries(rewritten, frame, scope, strict)
        if scope.clause == "" and node.query >= 0:
            if len(self.correlated(node.query, scope)) > 0:
                return self.after_grouping(expr, frame, scope, strict)
        if node.kind == SCALAR_QUERY:
            return self.scalar(node, frame, scope, strict)
        var comparison = node.kind == BINARY and node.text in [
            "=",
            "!=",
            "<",
            "<=",
            ">",
            ">=",
        ]
        for ref arg in node.args:
            arg = self.without_subqueries(
                arg, frame, scope, strict and comparison
            )
        if node.kind == EXISTS:
            return self.exists_mark(node, frame, scope)
        if node.kind == IN_QUERY:
            return self.in_mark(node, frame, scope)
        if node.kind == COMPARE_QUERY:
            return self.compare_mark(node, frame, scope)
        self.tree.exprs.append(node^)
        return len(self.tree.exprs) - 1

    def add_result(
        mut self,
        mut scope: _Scope,
        name: String,
        dtype: DataType,
        at: Int,
    ) raises -> Int:
        """An expression for a subquery's result, now a column of the rows."""
        var row = DataFrame([Series(_ROW, Column[Bool]([True]))]).clear()
        var empty = row.select(null(dtype).alias(name)).clear()
        scope.add_computed(name, empty.column(name))
        return self.column_at(len(scope.names) - 1, at)

    def scalar(
        mut self,
        node: SqlExpr,
        mut frame: LazyFrame,
        mut scope: _Scope,
        strict: Bool,
    ) raises -> Int:
        """A subquery used as a value: null if it has no row, and an error if
        it has several."""
        var query = self.tree.queries[node.query].copy()
        if len(self.correlated(node.query, scope)) > 0:
            return self.correlated_scalar(query, node, frame, scope, strict)
        var values = self.one_column(node.query, node.start)
        ref name = values[1].names[0]
        var dtype = values[1].empty.column(name).dtype()
        var plan = values[0].copy()
        var one_row = (
            query.kind == SELECT_QUERY
            and len(query.group_by) == 0
            and not query.group_by_all
            and query.having < 0
            and query.limit < 0
            and query.offset == 0
            and self.has_aggregate(query.items[0].expr)
        )
        if not one_row:
            plan = plan.select_exprs([_only_value(name)])
        frame = frame.join(plan, how="cross")
        return self.add_result(scope, name, dtype, node.start)

    def correlated_scalar(
        mut self,
        query: SqlQuery,
        node: SqlExpr,
        mut frame: LazyFrame,
        mut scope: _Scope,
        strict: Bool,
        inner_key: Int = -1,
        outer_key: Int = -1,
    ) raises -> Int:
        """A value for each row, from a subquery that compares its rows with
        it: the subquery grouped by what it compares, then joined. With
        `inner_key`, an expression of the subquery's rows, only those rows
        where it equals `outer_key`, an expression of the row pinned to
        `scope`, count, as if the subquery's WHERE also said so."""
        self.check_correlated(query, scope, node.start, True)
        if len(query.items) != 1:
            raise self.error(
                node.start,
                "this subquery must give one column, not "
                + String(len(query.items)),
            )
        var item = query.items[0].expr
        var own = self.own_scope(query)
        var outer_reads = List[Int]()
        self.outer_columns(item, own, scope, outer_reads)
        var parts = List[Int]()
        if query.where_ >= 0:
            self.split(query.where_, "and", parts)
        # (k and a) or (k and b) is k and (a or b): an equality with the
        # outer query written in every branch is one to group by.
        var seen = self.beside(frame, scope, own, frame).scope.copy()
        var written = parts.copy()
        parts.clear()
        for part in written:
            ref branch = self.tree.exprs[part]
            if branch.kind == BINARY and branch.text == "or":
                var common = self.common_conditions(part, seen)
                if len(common) > 0:
                    for each in common:
                        self.split(each, "and", parts)
                    continue
            parts.append(part)
        var grouped = SqlQuery(SELECT_QUERY, query.start)
        grouped.table = query.table
        var keys = List[Int]()
        var sides = List[Int]()
        var others = 0
        for part in parts:
            var reads = List[Int]()
            self.outer_columns(part, own, scope, reads)
            if len(reads) == 0:
                grouped.where_ = part if grouped.where_ < 0 else self.both(
                    "and", grouped.where_, part
                )
                continue
            var equal = self.tree.exprs[part].copy()
            var side = -1
            # A subquery that reads the outer query from inside this one
            # needs the outer rows paired with these, as `row_scalar` does.
            if (
                equal.kind == BINARY
                and equal.text == "="
                and not self.has_subquery(part)
            ):
                for i in range(2):
                    var here = List[Int]()
                    self.outer_columns(equal.args[i], own, scope, here)
                    var there = List[Int]()
                    self.outer_columns(equal.args[1 - i], own, scope, there)
                    var local = self.reads_own(equal.args[i], own)
                    if len(here) > 0 and not local and len(there) == 0:
                        side = i
            if side < 0:
                others += 1
                continue
            sides.append(self.pinned(equal.args[side], scope))
            keys.append(equal.args[1 - side])
        if inner_key >= 0:
            var reads = List[Int]()
            self.outer_columns(inner_key, own, scope, reads)
            if len(reads) > 0:
                others += 1
            else:
                sides.append(outer_key)
                keys.append(inner_key)
        var later = List[Int]()
        for one in query.group_by:
            for key in one:
                self.outer_columns(key, own, scope, later)
        if query.having >= 0:
            self.outer_columns(query.having, own, scope, later)
        for key in query.order_by:
            self.outer_columns(key.expr, own, scope, later)
        if len(later) > 0:
            raise self.unsupported(
                node.start,
                "a subquery used as a value whose GROUP BY, HAVING or ORDER BY"
                " reads the outer query is",
            )
        if others > 0 or len(outer_reads) > 0:
            return self.row_scalar(
                query, node, frame, scope, strict, inner_key, outer_key
            )
        var has_groups = len(query.group_by) > 0
        # Without GROUP BY, an aggregate or HAVING makes one row of the rows
        # a key matches.
        var folds = self.has_aggregate(item) or (
            query.having >= 0 and not has_groups
        )
        var first_row = False
        if query.limit >= 0 or query.offset > 0:
            if query.limit != 1 or query.offset != 0:
                raise self.unsupported(
                    node.start,
                    "a subquery that reads the outer query with a LIMIT other"
                    " than 1 is",
                )
            first_row = has_groups or not folds
        for key in keys:
            grouped.items.append(SelectItem(key, self.fresh("key")))
        var name = self.fresh("value")
        grouped.items.append(SelectItem(item, name))
        if folds or has_groups:
            var by = keys.copy()
            if has_groups:
                by.extend(query.group_by[0].copy())
            grouped.group_by.append(by^)
        var passes = String()
        if query.having >= 0 and has_groups:
            grouped.having = query.having
        elif query.having >= 0:
            # A key whose rows fail HAVING has a null value, which is not
            # what a key without rows may have.
            passes = self.fresh("passes")
            grouped.items.append(SelectItem(query.having, passes))
        if first_row:
            for key in query.order_by:
                self.refuse_parameter_key(key.expr, "ORDER BY")
                ref order = self.tree.exprs[key.expr]
                if order.kind == NUMBER_LITERAL:
                    if order.text != "1":
                        raise self.error(
                            order.start,
                            "ORDER BY "
                            + order.text
                            + " is out of range; SELECT has 1 column",
                        )
                    grouped.order_by.append(
                        OrderKey(item, key.descending, key.nulls_first)
                    )
                else:
                    grouped.order_by.append(key.copy())
        grouped.distinct = query.distinct
        var plan = self.select_from(grouped.copy())
        var inner = _Scope("", self.schema_of(plan, node.start))
        var dtype = inner.empty.column(name).dtype()
        if passes:
            plan = plan.with_columns(
                [when(col(passes)).then(col(name)).end().alias(name)]
            )
        if first_row:
            plan = plan.unique(
                List[String](inner.names[: len(keys)]),
                keep="first",
                maintain_order=True,
            )
        elif has_groups or not folds:
            var by = List[Expr]()
            for i in range(len(keys)):
                by.append(col(inner.names[i]))
            plan = plan.group_by(by).agg([_only_value(name)])
        var empty_value = (
            folds and not has_groups and not self.null_for_no_rows(item)
        )
        var found = String()
        if empty_value:
            found = self.fresh("found")
            plan = plan.with_columns([lit(True).alias(found)])
        var both = self.beside(frame, scope, inner, plan)
        for i in range(len(keys)):
            var key = self.column_at(len(scope.names) + i, node.start)
            self.add_equality(both, sides[i], key)
        frame = self.matching(
            both,
            List[String](),
            List[String](),
            "inner" if strict and not empty_value else "left",
            0,
            node.start,
        )
        if empty_value:
            name = self.or_empty_value(frame, query, item, name, found)
        return self.add_result(scope, name, dtype, node.start)

    def or_empty_value(
        mut self,
        mut frame: LazyFrame,
        query: SqlQuery,
        item: Int,
        name: String,
        found: String,
    ) raises -> String:
        """Add a column that is column `name` in rows where `found` is not
        null, and elsewhere what the subquery gives without a row, such as a
        count of 0."""
        var none = SqlQuery(SELECT_QUERY, query.start)
        none.table = query.table
        var other = self.fresh("value")
        none.items.append(SelectItem(item, other))
        self.tree.exprs.append(
            SqlExpr(BOOL_LITERAL, query.start, query.start, flag=False)
        )
        none.where_ = len(self.tree.exprs) - 1
        none.having = query.having
        var value = self.select_from(none^)
        if query.having >= 0:
            # HAVING may leave no row.
            value = value.select_exprs([_only_value(other)])
        frame = frame.join(value, how="cross")
        var result = self.fresh("value")
        frame = frame.with_columns(
            [
                when(col(found).is_not_null())
                .then(col(name))
                .otherwise(col(other))
                .alias(result)
            ]
        )
        return result^

    def row_scalar(
        mut self,
        query: SqlQuery,
        node: SqlExpr,
        mut frame: LazyFrame,
        mut scope: _Scope,
        strict: Bool,
        inner_key: Int = -1,
        outer_key: Int = -1,
    ) raises -> Int:
        """A value for each row from a subquery that no equalities alone tie
        to it, as one comparing by `<` or selecting the row's own columns:
        the rows are numbered and paired with the subquery's rows that the
        conditions accept, and the pairs of each row give its value. Keys as
        for `correlated_scalar`."""
        if (
            len(query.group_by) > 0
            or query.having >= 0
            or query.limit >= 0
            or query.offset > 0
        ):
            raise self.unsupported(
                node.start,
                "a subquery that selects columns of the outer query, compares"
                " it other than by =, or reads it from a subquery inside, and"
                " has GROUP BY, HAVING or LIMIT is",
            )
        var item = query.items[0].expr
        var row = self.fresh("row")
        frame = frame.with_row_index(row)
        var row_key = self.add_result(scope, row, DataType.INT64, node.start)
        var none = List[Int]()
        var own = self.from_tables(query.table, none)
        var outside = List[Int]()
        var parts = List[Int]()
        if query.where_ >= 0:
            self.split(query.where_, "and", parts)
        for part in parts:
            var reads = List[Int]()
            self.outer_columns(part, own.scope, scope, reads)
            if len(reads) > 0:
                outside.append(part)
            else:
                self.add_conditions(own, part, "WHERE", 0)
        var item_reads = List[Int]()
        self.outer_columns(item, own.scope, scope, item_reads)
        var inner = self.joined(own)
        var both = self.beside(frame, scope, own.scope, inner)
        for part in outside:
            self.add_conditions(both, part, "WHERE", 0)
        if inner_key >= 0:
            # The key's own names, not those of the query around it.
            var inner_node = self.pinned(inner_key, both.scope)
            self.add_equality(both, outer_key, inner_node)
        var pairs = self.joined(both)
        var seen = both.scope.within("SELECT")
        var name = self.fresh("value")
        var found = self.fresh("found")
        var aggregated = self.has_aggregate(item)
        if not aggregated:
            # A subquery in the item reads the pair, as any row.
            item = self.without_subqueries(item, pairs, seen)
        var values: LazyFrame
        if aggregated:
            # The row's own columns are the same in all its pairs.
            var keys: List[Int] = [row_key]
            for at in item_reads:
                keys.append(self.column_at(at, node.start))
            var aggregates = List[Int]()
            self.find_aggregates(item, seen, aggregates)
            var totals = self.aggregate(pairs, seen, keys, aggregates)
            values = totals.select_exprs(
                [col(row), self.checked(item, seen).alias(name)]
            )
        else:
            values = pairs.select_exprs(
                [col(row), self.checked(item, seen).alias(name)]
            )
            if query.distinct:
                # Equal values of one row count once, as for EXISTS, which
                # asks only whether a row has any pair.
                values = values.unique()
            values = values.group_by([col(row)]).agg([_only_value(name)])
        var dtype = self.schema_of(values, node.start).column(name).dtype()
        var empty_value = aggregated and not self.null_for_no_rows(item)
        if empty_value and len(item_reads) > 0:
            raise self.unsupported(
                node.start,
                "a subquery whose value without rows depends on the outer"
                " query is",
            )
        var other = self.fresh("row")
        values = values.select_exprs(
            [col(row).alias(other), col(name), lit(True).alias(found)]
        )
        frame = frame.join(
            values,
            left_on=[row],
            right_on=[other],
            how="inner" if strict and not empty_value else "left",
        )
        if empty_value:
            name = self.or_empty_value(frame, query, item, name, found)
        return self.add_result(scope, name, dtype, node.start)

    def made(
        mut self, kind: Int, at: Int, text: String, var args: List[Int]
    ) -> Int:
        """A new expression of the tree."""
        self.tree.exprs.append(SqlExpr(kind, at, at, text, args^))
        return len(self.tree.exprs) - 1

    def truth_literal(mut self, value: Bool, at: Int) -> Int:
        self.tree.exprs.append(SqlExpr(BOOL_LITERAL, at, at, flag=value))
        return len(self.tree.exprs) - 1

    def compare_mark(
        mut self, node: SqlExpr, mut frame: LazyFrame, mut scope: _Scope
    ) raises -> Int:
        """`value < ANY (subquery)`, `value >= ALL (subquery)` and the like,
        as a true, false or null column.

        ANY is true if some row of the subquery compares true, and ALL is
        false if some row compares false. Otherwise both are null if a
        comparison is unknown, by a null on either side; and without that,
        ANY is false and ALL true, as they are when there are no rows. The
        least and greatest of the subquery's values decide whether some row
        compares true or false, so those two, the number of rows and the
        number that are not null are all that is needed of it."""
        var op = node.text.copy()
        var every = node.flag
        var at = node.start
        if (op == "=" and not every) or (op == "!=" and every):
            var member = node.copy()
            member.kind = IN_QUERY
            member.negated = every
            return self.in_mark(member, frame, scope)
        var value = self.pinned(node.args[0], scope)
        var parts = List[Int]()
        var reads_outer = len(self.correlated(node.query, scope)) > 0
        if reads_outer:
            # Four subqueries used as values, each tied to the row as the
            # subquery is.
            var query = self.tree.queries[node.query].copy()
            self.check_correlated(query, scope, at, False)
            if len(query.items) != 1:
                raise self.error(
                    at,
                    "this subquery must give one column, not "
                    + String(len(query.items)),
                )
            var item = query.items[0].expr
            # DISTINCT and ORDER BY change none of the four, but a parameter
            # key is an error wherever ORDER BY is written.
            for key in query.order_by:
                self.refuse_parameter_key(key.expr, "ORDER BY")
            query.distinct = False
            query.order_by = List[OrderKey]()
            var star = self.made(STAR, at, "", List[Int]())
            var calls: List[Tuple[String, Int]] = [
                ("min", item),
                ("max", item),
                ("count", star),
                ("count", item),
            ]
            for call in calls:
                var one = query.copy()
                var args: List[Int] = [call[1]]
                one.items = [
                    SelectItem(self.made(CALL, at, call[0], args^), "")
                ]
                self.tree.queries.append(one^)
                var scalar = SqlExpr(
                    SCALAR_QUERY, at, at, query=len(self.tree.queries) - 1
                )
                self.tree.exprs.append(scalar^)
                parts.append(len(self.tree.exprs) - 1)
        else:
            var values = self.one_column(node.query, at)
            ref name = values[1].names[0]
            var names = List[String]()
            for stem in ["least", "greatest", "rows", "present"]:
                names.append(self.fresh(stem))
            var summary = values[0].select_exprs(
                [
                    col(name).min().alias(names[0]),
                    col(name).max().alias(names[1]),
                    row_count().cast(DataType.INT64).alias(names[2]),
                    col(name).count().cast(DataType.INT64).alias(names[3]),
                ]
            )
            var dtype = values[1].empty.column(name).dtype()
            frame = frame.join(summary, how="cross")
            for i in range(4):
                parts.append(
                    self.add_result(
                        scope, names[i], dtype if i < 2 else DataType.INT64, at
                    )
                )
        var least = parts[0]
        var greatest = parts[1]
        var rows = parts[2]
        var present = parts[3]
        # The comparison that, true of the least or greatest value, settles
        # the answer: for ANY the one asked, for ALL its opposite.
        var settles = op.copy()
        if every:
            var opposite: Dict[String, String] = {
                "<": ">=",
                "<=": ">",
                ">": "<=",
                ">=": "<",
                "=": "!=",
            }
            settles = opposite[op].copy()
        var some: Int
        if settles == "!=":
            var low: List[Int] = [value, least]
            var high: List[Int] = [value, greatest]
            some = self.both(
                "or",
                self.made(BINARY, at, "!=", low^),
                self.made(BINARY, at, "!=", high^),
            )
        else:
            var sides: List[Int] = [
                value,
                greatest if settles.startswith("<") else least,
            ]
            some = self.made(BINARY, at, settles, sides^)
        var zero = self.made(NUMBER_LITERAL, at, "0", List[Int]())
        var no_rows: List[Int] = [rows, zero]
        var nulls: List[Int] = [rows, present]
        var sought: List[Int] = [value]
        var unknown = self.both(
            "or",
            self.made(BINARY, at, ">", nulls^),
            self.made(IS_NULL, at, "", sought^),
        )
        var branches: List[Int] = [
            self.made(BINARY, at, "=", no_rows^),
            self.truth_literal(every, at),
            some,
            self.truth_literal(not every, at),
            unknown,
            self.made(NULL_LITERAL, at, "", List[Int]()),
            self.truth_literal(every, at),
        ]
        var result = self.made(CASE, at, "", branches^)
        if reads_outer:
            return self.without_subqueries(result, frame, scope)
        return result

    def reads_own(self, expr: Int, own: _Scope) raises -> Bool:
        """Whether `expr` in a subquery reads the subquery's own columns."""
        ref node = self.tree.exprs[expr]
        if node.kind == COLUMN:
            if node.qualifier != "":
                if node.qualifier.lower() not in own.tables:
                    return False
            return self.find_column(node, own) >= 0
        for arg in node.args:
            if self.reads_own(arg, own):
                return True
        return False

    def select_from(mut self, var query: SqlQuery) raises -> LazyFrame:
        self.tree.queries.append(query^)
        return self.select(len(self.tree.queries) - 1)

    def null_for_no_rows(self, expr: Int) -> Bool:
        """Whether an expression over aggregates is surely null if there are
        no rows: every aggregate but a count is, and arithmetic keeps it."""
        ref node = self.tree.exprs[expr]
        if node.kind == CALL and is_aggregate(node.text):
            return node.text != "count"
        if (
            node.kind == CAST
            or (node.kind == UNARY and node.text != "not")
            or (
                node.kind == BINARY
                and node.text in ["+", "-", "*", "/", "//", "%"]
            )
        ):
            for arg in node.args:
                if self.null_for_no_rows(arg):
                    return True
        return False

    def exists_mark(
        mut self, node: SqlExpr, mut frame: LazyFrame, mut scope: _Scope
    ) raises -> Int:
        """EXISTS as a true or false column."""
        var query = self.tree.queries[node.query].copy()
        var name = self.fresh("exists")
        if len(self.correlated(node.query, scope)) == 0:
            var plan = self.query(node.query)
            var has_rows = row_count() > Expr(0)
            frame = frame.join(
                plan.slice(0, 1).select_exprs([has_rows.alias(name)]),
                how="cross",
            )
        else:
            var shaped = self.for_exists(query)
            var form = shaped[1]
            query = shaped[0].copy()
            if form == _ALWAYS or form == _NEVER:
                return self.truth_literal(
                    (form == _ALWAYS) != node.negated, node.start
                )
            if form == _VALUE_HOLDS:
                # One row, which HAVING keeps if true.
                var holds = self.correlated_scalar(
                    query, node, frame, scope, False
                )
                var out = self.is_true(holds)
                return self.negated(out) if node.negated else out
            # As a value: true for the keys that have a row, null for others.
            query.distinct = True
            var value = self.correlated_scalar(query, node, frame, scope, False)
            var found = scope.names[self.tree.exprs[value].column]
            frame = frame.with_columns([col(found).is_not_null().alias(name)])
        var out = self.add_result(scope, name, DataType.BOOL, node.start)
        return self.negated(out) if node.negated else out

    def negated(mut self, expr: Int) -> Int:
        var start = self.start(expr)
        self.tree.exprs.append(SqlExpr(UNARY, start, start, "not", [expr]))
        return len(self.tree.exprs) - 1

    def in_mark(
        mut self, node: SqlExpr, mut frame: LazyFrame, mut scope: _Scope
    ) raises -> Int:
        """IN (subquery) as a true, false or null column."""
        if len(self.correlated(node.query, scope)) > 0:
            return self.correlated_in_mark(node, frame, scope)
        var values = self.one_column(node.query, node.start)
        ref value = values[1].names[0]
        var found = self.fresh("found")
        var rows = self.fresh("rows")
        var present = self.fresh("present")
        var distinct = values[0].unique().with_columns([lit(True).alias(found)])
        var both = self.beside(frame, scope, values[1], distinct)
        var sought = self.pinned(node.args[0], scope)
        var column = self.column_at(len(scope.names), node.start)
        self.add_equality(both, sought, column)
        var counts = values[0].select_exprs(
            [row_count().alias(rows), col(value).count().alias(present)]
        )
        var missing = self.bind(sought, scope).expr.is_null()
        var name = self.fresh("in")
        frame = (
            self.matching(
                both,
                List[String](),
                List[String](),
                "left",
                0,
                node.start,
            )
            .join(counts, how="cross")
            .with_columns(
                [
                    when(col(found).is_not_null())
                    .then(lit(True))
                    .when(
                        (col(rows) > col(present))
                        | (missing & (col(rows) > Expr(0)))
                    )
                    .then(null(DataType.BOOL))
                    .otherwise(lit(False))
                    .alias(name)
                ]
            )
        )
        var out = self.add_result(scope, name, DataType.BOOL, node.start)
        return self.negated(out) if node.negated else out

    def correlated_in_mark(
        mut self, node: SqlExpr, mut frame: LazyFrame, mut scope: _Scope
    ) raises -> Int:
        """`x IN (subquery)`, for a subquery that reads the outer query, as a
        true, false or null column.

        It is true if some row of the subquery equals x. Otherwise it is null
        if the subquery has a null, or has rows while x is null, since some
        comparison is then unknown; and false if neither, as with no rows.
        Whether some row equals x is EXISTS with that equality added to the
        subquery's WHERE: a join on the compared columns and x together. The
        number of rows and of values that are not null are two counts of the
        subquery, each joined on the compared columns."""
        var at = node.start
        var query = self.tree.queries[node.query].copy()
        self.check_correlated(query, scope, at, False)
        if len(query.items) != 1:
            raise self.error(at, "IN needs a subquery of one column")
        # Neither order nor DISTINCT changes any of the three, but a
        # parameter key is an error wherever ORDER BY is written.
        for key in query.order_by:
            self.refuse_parameter_key(key.expr, "ORDER BY")
        query.order_by = List[OrderKey]()
        query.distinct = False
        var item = query.items[0].expr
        var value = self.pinned(node.args[0], scope)
        var matched = query.copy()
        matched.items = [SelectItem(self.truth_literal(True, at), "")]
        matched.distinct = True
        var hit = self.correlated_scalar(
            matched, node, frame, scope, False, item, value
        )
        var star = self.made(STAR, at, "", List[Int]())
        var rows = self.scalar_of(
            query, self.made(CALL, at, "count", [star]), at
        )
        var present = self.scalar_of(
            query, self.made(CALL, at, "count", [item]), at
        )
        var zero = self.made(NUMBER_LITERAL, at, "0", List[Int]())
        var nulls: List[Int] = [rows, present]
        var some: List[Int] = [rows, zero]
        var sought: List[Int] = [value]
        var unknown = self.both(
            "or",
            self.made(BINARY, at, ">", nulls^),
            self.both(
                "and",
                self.made(IS_NULL, at, "", sought^),
                self.made(BINARY, at, ">", some^),
            ),
        )
        self.tree.exprs.append(
            SqlExpr(IS_NULL, at, at, "", [hit], negated=True)
        )
        var found = len(self.tree.exprs) - 1
        var branches: List[Int] = [
            found,
            self.truth_literal(True, at),
            unknown,
            self.made(NULL_LITERAL, at, "", List[Int]()),
            self.truth_literal(False, at),
        ]
        var result = self.made(CASE, at, "", branches^)
        var out = self.without_subqueries(result, frame, scope)
        return self.negated(out) if node.negated else out

    def is_true(mut self, expr: Int) -> Int:
        """`expr IS TRUE`: false where `expr` is null."""
        var start = self.start(expr)
        self.tree.exprs.append(
            SqlExpr(IS_BOOL, start, start, "", [expr], flag=True)
        )
        return len(self.tree.exprs) - 1

    def scalar_query(mut self, var query: SqlQuery, at: Int) -> Int:
        """A subquery used as a value."""
        self.tree.queries.append(query^)
        self.tree.exprs.append(
            SqlExpr(SCALAR_QUERY, at, at, query=len(self.tree.queries) - 1)
        )
        return len(self.tree.exprs) - 1

    def scalar_of(mut self, query: SqlQuery, item: Int, at: Int) -> Int:
        """A subquery used as a value that selects `item`, an aggregate,
        from the rows `query` reads and its WHERE keeps."""
        var one = query.copy()
        one.items = [SelectItem(item, "")]
        one.having = -1
        one.order_by = List[OrderKey]()
        one.limit = -1
        one.distinct = False
        return self.scalar_query(one^, at)

    def names_item(self, expr: Int, query: SqlQuery) -> Bool:
        """Whether `expr`, in a clause of `query`, may name one of its SELECT
        items by alias."""
        ref node = self.tree.exprs[expr]
        if node.kind == COLUMN and node.qualifier == "":
            var folded = node.text.lower()
            for item in query.items:
                if item.alias.lower() == folded:
                    return True
        for arg in node.args:
            if self.names_item(arg, query):
                return True
        return False

    def for_exists(mut self, query: SqlQuery) -> Tuple[SqlQuery, Int]:
        """What EXISTS needs of a subquery that reads the outer query: one
        with a row for the same outer rows, and what then decides EXISTS
        (`_HAS_ROWS` and the rest).

        Order and a LIMIT above 0 do not change whether there is a row, and
        LIMIT 0 leaves none. GROUP BY makes a group if there is a row, so
        without HAVING it can go, with any aggregates. Aggregates without
        GROUP BY make exactly one row: EXISTS is then true, or with HAVING
        whatever HAVING says of that row. What SELECT lists is not needed
        otherwise, unless HAVING or GROUP BY names it."""
        var out = query.copy()
        if out.kind != SELECT_QUERY or out.offset > 0:
            return (out^, _HAS_ROWS)
        if out.limit == 0:
            return (out^, _NEVER)
        out.order_by = List[OrderKey]()
        out.limit = -1
        if out.group_by_all or out.grouping_sets:
            return (out^, _HAS_ROWS)
        if out.having >= 0 and self.names_item(out.having, out):
            return (out^, _HAS_ROWS)
        var truth = self.truth_literal(True, out.start)
        if len(out.group_by) > 0:
            if out.having < 0:
                out.group_by = List[List[Int]]()
            else:
                for key in out.group_by[0]:
                    var kind = self.tree.exprs[key].kind
                    if kind == NUMBER_LITERAL or self.names_item(key, out):
                        return (out^, _HAS_ROWS)
            out.items = [SelectItem(truth, "")]
            return (out^, _HAS_ROWS)
        var folds = out.having >= 0
        for item in out.items:
            folds = folds or self.has_aggregate(item.expr)
        if not folds:
            out.items = [SelectItem(truth, "")]
            return (out^, _HAS_ROWS)
        if out.having < 0:
            return (out^, _ALWAYS)
        out.items = [SelectItem(out.having, "")]
        out.having = -1
        return (out^, _VALUE_HOLDS)

    def rewritten_subquery(
        mut self, node: SqlExpr, scope: _Scope
    ) raises -> Int:
        """`node`, a subquery that reads the outer query, written as an
        expression whose subqueries have plans; or -1 if it needs none or
        there is none."""
        if node.kind not in [EXISTS, IN_QUERY, COMPARE_QUERY, SCALAR_QUERY]:
            return -1
        var query = self.tree.queries[node.query].copy()
        if query.kind != SELECT_QUERY:
            return -1
        var ranked = self.ranked_subquery(node, query, scope)
        if ranked >= 0:
            return ranked
        if (
            query.qualify >= 0
            or len(query.windows) > 0
            or len(query.distinct_on) > 0
        ):
            return -1
        for item in query.items:
            if self.has_window(item.expr):
                return -1
        if len(self.correlated(node.query, scope)) == 0:
            return -1
        if query.table < 0:
            return self.without_from(node, query, scope)
        if node.kind == SCALAR_QUERY:
            return self.lifted_scalar(node, query, scope)
        if node.kind == IN_QUERY or node.kind == COMPARE_QUERY:
            return self.as_comparison(node, query)
        return -1

    def ranked_subquery(
        mut self, node: SqlExpr, query: SqlQuery, scope: _Scope
    ) raises -> Int:
        """A subquery tied to the outer query by equalities alone, whose
        LIMIT, OFFSET, window functions, QUALIFY or DISTINCT ON, or for IN,
        ANY and ALL whose GROUP BY or HAVING, apply to the rows of each outer
        row apart. Those rows are the rows whose compared columns hold the
        outer row's values. So the subquery computed once over all rows, with
        the compared columns added to its windows' partitions, its groups and
        its DISTINCT ON, and the first rows taken for each of their values,
        is a table of every outer row's rows at once, marked by those
        columns. The subquery then reads that table, tied to the outer row by
        the equalities alone. -1 if that is not its form."""
        if query.table < 0 or query.group_by_all or query.grouping_sets:
            return -1
        var windowed = query.qualify >= 0 or len(query.windows) > 0
        for item in query.items:
            windowed = windowed or self.has_window(item.expr)
        var limited = query.limit >= 0 or query.offset > 0
        var grouped = len(query.group_by) > 0
        var folds = query.having >= 0 and not grouped
        for item in query.items:
            folds = folds or (not grouped and self.has_aggregate(item.expr))
        var needed = windowed or len(query.distinct_on) > 0
        if node.kind == EXISTS:
            needed = needed or query.offset > 0
        elif node.kind == SCALAR_QUERY:
            needed = needed or (
                limited and (query.limit != 1 or query.offset != 0)
            )
        else:
            needed = needed or limited or grouped or query.having >= 0
        if not needed:
            return -1
        var at = node.start
        var own = self.own_scope(query)
        var parts = List[Int]()
        if query.where_ >= 0:
            self.split(query.where_, "and", parts)
        var local = -1
        var keys = List[Int]()
        var sides = List[Int]()
        for part in parts:
            var reads = List[Int]()
            self.outer_columns(part, own, scope, reads)
            if len(reads) == 0:
                local = part if local < 0 else self.both("and", local, part)
                continue
            var equal = self.tree.exprs[part].copy()
            if (
                equal.kind != BINARY
                or equal.text != "="
                or self.has_subquery(part)
            ):
                return -1
            var side = -1
            for i in range(2):
                var here = List[Int]()
                self.outer_columns(equal.args[i], own, scope, here)
                var there = List[Int]()
                self.outer_columns(equal.args[1 - i], own, scope, there)
                var mine = self.reads_own(equal.args[i], own)
                if len(here) > 0 and not mine and len(there) == 0:
                    side = i
            if side < 0:
                return -1
            sides.append(equal.args[side])
            keys.append(equal.args[1 - side])
        if len(keys) == 0:
            return -1
        # Nothing but those equalities may read the outer row.
        var rest = List[Int]()
        for item in query.items:
            rest.append(item.expr)
        for expr in [query.having, query.qualify]:
            if expr >= 0:
                rest.append(expr)
        for one in query.group_by:
            rest.extend(one.copy())
        for key in query.order_by:
            rest.append(key.expr)
        rest.extend(query.distinct_on.copy())
        var around = self.windows.copy()
        self.windows = query.windows.copy()
        var found = List[Int]()
        for expr in rest.copy():
            self.find_windows(expr, found)
        for window in found:
            var spec = self.window(self.tree.exprs[window].window)
            rest.extend(spec.partition_by.copy())
            for key in spec.order_by:
                rest.append(key.expr)
        self.windows = around^
        var outer_reads = List[Int]()
        for expr in rest:
            self.outer_columns(expr, own, scope, outer_reads)
        if len(outer_reads) > 0:
            return -1
        if folds:
            # An aggregate without GROUP BY makes one row (HAVING may drop
            # it), which a LIMIT above 0 keeps and OFFSET or LIMIT 0 drop.
            if windowed or len(query.distinct_on) > 0 or not limited:
                return -1
            var one = query.copy()
            one.limit = -1
            one.offset = 0
            one.order_by = List[OrderKey]()
            if query.offset > 0 or query.limit == 0:
                one.where_ = self.truth_literal(False, at)
                one.limit = 0
            self.tree.queries.append(one^)
            var out = node.copy()
            out.query = len(self.tree.queries) - 1
            self.tree.exprs.append(out^)
            return len(self.tree.exprs) - 1
        var items = query.items.copy()
        for item in items:
            if self.tree.exprs[item.expr].kind == STAR:
                if node.kind != EXISTS or query.distinct:
                    return -1
                items = [SelectItem(self.truth_literal(True, at), "")]
                break
        # The item each ORDER BY key names by position or alias, or -1.
        var named_items = List[Int]()
        if limited:
            for key in query.order_by:
                self.refuse_parameter_key(key.expr, "ORDER BY")
                var written = self.tree.exprs[key.expr].copy()
                var named = -1
                if written.kind == NUMBER_LITERAL:
                    named = Int(written.text) - 1
                    if named < 0 or named >= len(query.items):
                        return -1
                elif self.names_item(key.expr, query):
                    for i in range(len(query.items)):
                        if query.items[i].alias.lower() == written.text.lower():
                            named = i
                if len(items) != len(query.items):
                    named = -1
                # Another column would change which rows DISTINCT keeps.
                if named < 0 and query.distinct:
                    return -1
                named_items.append(named)
        var table = SqlQuery(SELECT_QUERY, query.start)
        table.table = query.table
        table.where_ = local
        table.windows = query.windows.copy()
        table.having = query.having
        table.distinct = query.distinct
        var columns = List[String]()
        var around_windows = self.windows.copy()
        self.windows = query.windows.copy()
        for item in items:
            var alias = item.alias.copy()
            if alias == "":
                alias = self.fresh("item")
            table.items.append(
                SelectItem(self.partitioned(item.expr, keys), alias^)
            )
            columns.append(self.fresh("value"))
        var key_names = List[String]()
        for key in keys:
            table.items.append(SelectItem(key, self.fresh("key")))
            key_names.append(self.fresh("key"))
            columns.append(key_names[len(key_names) - 1])
        if grouped:
            var by = keys.copy()
            by.extend(query.group_by[0].copy())
            table.group_by.append(by^)
        if query.qualify >= 0:
            table.qualify = self.partitioned(query.qualify, keys)
        if len(query.distinct_on) > 0:
            var on = keys.copy()
            on.extend(query.distinct_on.copy())
            table.distinct_on = on^
            for key in query.order_by:
                var moved = key.copy()
                moved.expr = self.partitioned(key.expr, keys)
                table.order_by.append(moved^)
        # The order that decides which rows are first, as columns: a
        # position or an alias names an item's column.
        var order = List[OrderKey]()
        if limited:
            for i in range(len(query.order_by)):
                var key = query.order_by[i].copy()
                var named = named_items[i]
                var column: String
                if named >= 0:
                    column = columns[named].copy()
                else:
                    table.items.append(
                        SelectItem(
                            self.partitioned(key.expr, keys), self.fresh("by")
                        )
                    )
                    column = self.fresh("order")
                    columns.append(column.copy())
                order.append(
                    OrderKey(
                        self.made(COLUMN, at, column, List[Int]()),
                        key.descending,
                        key.nulls_first,
                    )
                )
        self.windows = around_windows^
        var source = self.derived(table^, columns, at)
        if limited:
            # Number the rows of each key in order, and keep those past
            # OFFSET, up to LIMIT of them.
            var first = SqlQuery(SELECT_QUERY, query.start)
            first.table = source
            first.items = [SelectItem(self.made(STAR, at, "", List[Int]()), "")]
            var window = SqlWindow(at)
            for name in key_names:
                window.partition_by.append(
                    self.made(COLUMN, at, name, List[Int]())
                )
            window.order_by = order^
            self.tree.windows.append(window^)
            var number = SqlExpr(CALL, at, at, "row_number")
            number.window = len(self.tree.windows) - 1
            self.tree.exprs.append(number^)
            var rank = len(self.tree.exprs) - 1
            var past: List[Int] = [
                rank,
                self.made(
                    NUMBER_LITERAL, at, String(query.offset), List[Int]()
                ),
            ]
            var keep = self.made(BINARY, at, ">", past^)
            if query.limit >= 0:
                var upto: List[Int] = [
                    rank,
                    self.made(
                        NUMBER_LITERAL,
                        at,
                        String(query.offset + query.limit),
                        List[Int](),
                    ),
                ]
                keep = self.both(
                    "and", keep, self.made(BINARY, at, "<=", upto^)
                )
            first.qualify = keep
            source = self.derived(first^, columns, at)
        var name = self.tree.tables[source].alias.copy()
        var reads = SqlQuery(SELECT_QUERY, query.start)
        reads.table = source
        for i in range(len(items)):
            var column = SqlExpr(COLUMN, at, at, columns[i])
            column.qualifier = name.copy()
            self.tree.exprs.append(column^)
            reads.items.append(SelectItem(len(self.tree.exprs) - 1, ""))
        for i in range(len(keys)):
            var column = SqlExpr(COLUMN, at, at, key_names[i])
            column.qualifier = name.copy()
            self.tree.exprs.append(column^)
            var pair: List[Int] = [sides[i], len(self.tree.exprs) - 1]
            var equal = self.made(BINARY, at, "=", pair^)
            reads.where_ = equal if reads.where_ < 0 else self.both(
                "and", reads.where_, equal
            )
        self.tree.queries.append(reads^)
        var out = node.copy()
        out.query = len(self.tree.queries) - 1
        self.tree.exprs.append(out^)
        return len(self.tree.exprs) - 1

    def derived(
        mut self, var query: SqlQuery, columns: List[String], at: Int
    ) raises -> Int:
        """A table in FROM that is `query`, its columns named `columns`."""
        self.tree.queries.append(query^)
        var table = SqlTable(TABLE_QUERY, at, query=len(self.tree.queries) - 1)
        table.alias = self.fresh("rows")
        table.column_aliases = columns.copy()
        self.tree.tables.append(table^)
        return len(self.tree.tables) - 1

    def partitioned(mut self, expr: Int, keys: List[Int]) raises -> Int:
        """`expr` with `keys` leading the partition of each window in it.
        The windows of the current query's WINDOW clause must be in view."""
        if not self.has_window(expr):
            return expr
        var node = self.tree.exprs[expr].copy()
        if node.window >= 0:
            var window = self.window(node.window)
            window.base = ""
            window.name = ""
            var by = keys.copy()
            by.extend(window.partition_by.copy())
            window.partition_by = by^
            self.tree.windows.append(window^)
            node.window = len(self.tree.windows) - 1
        for ref arg in node.args:
            arg = self.partitioned(arg, keys)
        self.tree.exprs.append(node^)
        return len(self.tree.exprs) - 1

    def without_from(
        mut self, node: SqlExpr, query: SqlQuery, scope: _Scope
    ) raises -> Int:
        """A subquery without FROM that reads the outer query. Its one row,
        kept if WHERE holds, holds expressions of the outer row, so it is
        those expressions, under a CASE on WHERE."""
        if (
            len(query.group_by) > 0
            or query.group_by_all
            or query.grouping_sets
            or query.having >= 0
            or query.limit >= 0
            or query.offset > 0
        ):
            return -1
        if len(query.items) != 1 and node.kind != EXISTS:
            return -1
        for item in query.items:
            ref written = self.tree.exprs[item.expr]
            if written.kind == STAR or self.has_aggregate(item.expr):
                return -1
        var at = node.start
        var where_ = -1
        if query.where_ >= 0:
            where_ = self.pinned(query.where_, scope)
        var result: Int
        if node.kind == EXISTS:
            result = self.truth_literal(True, at)
            if where_ >= 0:
                result = self.is_true(where_)
        else:
            var item = self.pinned(query.items[0].expr, scope)
            var none: Int
            if node.kind == SCALAR_QUERY:
                result = item
                none = self.made(NULL_LITERAL, at, "", List[Int]())
            else:
                var op = (
                    String("=") if node.kind == IN_QUERY else node.text.copy()
                )
                var sides: List[Int] = [node.args[0], item]
                result = self.made(BINARY, at, op, sides^)
                # ALL of no rows is true, and IN or ANY of them false.
                none = self.truth_literal(
                    node.kind == COMPARE_QUERY and node.flag, at
                )
            if where_ >= 0:
                var branches: List[Int] = [where_, result, none]
                result = self.made(CASE, at, "", branches^)
        return self.negated(result) if node.negated else result

    def as_comparison(mut self, node: SqlExpr, query: SqlQuery) raises -> Int:
        """`x IN (subquery)`, `x < ANY (subquery)` and the like as
        `x = (subquery)` or `x < (subquery)`, when the subquery surely gives
        one row: an aggregate without GROUP BY or HAVING. Over one row, IN,
        ANY and ALL all mean that one comparison, nulls included."""
        if (
            len(query.group_by) > 0
            or query.group_by_all
            or query.grouping_sets
            or query.offset > 0
            or query.limit == 0
            or len(query.items) != 1
        ):
            return -1
        if not self.has_aggregate(query.items[0].expr):
            return -1
        if query.having >= 0 and self.names_item(query.having, query):
            return -1
        var at = node.start
        var value = self.scalar_of(query, query.items[0].expr, at)
        var op = String("=") if node.kind == IN_QUERY else node.text.copy()
        var sides: List[Int] = [node.args[0], value]
        var out = self.made(BINARY, at, op, sides^)
        if query.having >= 0:
            # HAVING keeps the one row or none. Without it, ALL is true and
            # IN and ANY false; a null HAVING keeps no row either.
            var holds = self.scalar_of(query, query.having, at)
            var empty = self.truth_literal(
                node.kind == COMPARE_QUERY and node.flag, at
            )
            var branches: List[Int] = [holds, out, empty]
            out = self.made(CASE, at, "", branches^)
        return self.negated(out) if node.negated else out

    def lifted_scalar(
        mut self, node: SqlExpr, query: SqlQuery, scope: _Scope
    ) raises -> Int:
        """A value subquery without GROUP BY whose SELECT or HAVING reads the
        outer row beside its aggregates, as `(SELECT count(*) + t.j FROM u
        WHERE u.i = t.i)`. Its aggregates make its one row, so each is a
        subquery of its own over the same rows, and the rest is an
        expression of the outer row: `(SELECT count(*) ...) + t.j`. HAVING
        decides whether that row is there: CASE WHEN it THEN the value END.
        -1 if that is not its form."""
        if (
            len(query.group_by) > 0
            or query.group_by_all
            or query.grouping_sets
            or query.offset > 0
            or query.limit == 0
            or len(query.items) != 1
        ):
            return -1
        var item = query.items[0].expr
        if not self.has_aggregate(item) and query.having < 0:
            return -1
        var own = self.own_scope(query)
        var outside = self.reads_outer_outside_aggregates(item, own, scope)
        if query.having >= 0:
            if self.names_item(query.having, query):
                return -1
            var reads = List[Int]()
            self.outer_columns(query.having, own, scope, reads)
            outside = outside or len(reads) > 0
        if not outside:
            return -1
        var value = self.lifted(item, query, own, scope)
        if value < 0 or query.having < 0:
            return value
        var holds = self.lifted(query.having, query, own, scope)
        if holds < 0:
            return -1
        var at = node.start
        var branches: List[Int] = [
            holds,
            value,
            self.made(NULL_LITERAL, at, "", List[Int]()),
        ]
        return self.made(CASE, at, "", branches^)

    def lifted(
        mut self, expr: Int, query: SqlQuery, own: _Scope, scope: _Scope
    ) raises -> Int:
        """`expr`, of the SELECT or HAVING of a subquery without GROUP BY,
        with each aggregate a subquery of its own over the same rows, and
        each other column one of the outer row. -1 if it reads the
        subquery's own rows outside an aggregate."""
        var node = self.tree.exprs[expr].copy()
        if node.kind == CALL and node.window < 0 and is_aggregate(node.text):
            return self.scalar_of(query, expr, node.start)
        if node.query >= 0 or node.window >= 0:
            return -1
        if node.kind == COLUMN:
            if self.reads_own(expr, own):
                return -1
            return self.pinned(expr, scope)
        for ref arg in node.args:
            arg = self.lifted(arg, query, own, scope)
            if arg < 0:
                return -1
        self.tree.exprs.append(node^)
        return len(self.tree.exprs) - 1

    def reads_outer_outside_aggregates(
        mut self, expr: Int, own: _Scope, scope: _Scope
    ) raises -> Bool:
        """Whether `expr` in a subquery reads the outer query other than
        inside an aggregate."""
        var node = self.tree.exprs[expr].copy()
        if node.kind == CALL and node.window < 0 and is_aggregate(node.text):
            return False
        if node.kind == COLUMN:
            var found = List[Int]()
            self.outer_columns(expr, own, scope, found)
            return len(found) > 0
        for arg in node.args:
            if self.reads_outer_outside_aggregates(arg, own, scope):
                return True
        return False

    def after_grouping(
        mut self,
        expr: Int,
        mut frame: LazyFrame,
        mut scope: _Scope,
        strict: Bool,
    ) raises -> Int:
        """A subquery that reads the outer query after GROUP BY, whose rows
        are then the groups. It may read only grouping keys, and a key that
        is a column keeps that column's name in the grouped rows. Taken as a
        table, with the keys and aggregates as its columns, the grouped rows
        are rows like any other to plan the subquery against."""
        var node = self.tree.exprs[expr].copy()
        var query = self.tree.queries[node.query].copy()
        var own = self.own_scope(query)
        var parts = List[Int]()
        for item in query.items:
            parts.append(item.expr)
        for part in [query.where_, query.having]:
            if part >= 0:
                parts.append(part)
        var aggregates = List[Int]()
        for part in parts:
            self.find_aggregates(part, own, aggregates)
        for aggregate in aggregates:
            var reads = List[Int]()
            self.outer_columns(aggregate, own, scope, reads)
            if len(reads) > 0:
                raise self.unsupported(
                    self.start(aggregate),
                    "after GROUP BY, a subquery with an aggregate that reads"
                    " the outer query is",
                )
        for at in self.correlated(node.query, scope):
            ref name = scope.names[at]
            var key = "(c " + String(name.byte_length()) + ":" + name + ")"
            if key not in scope.computed or scope.computed[key] != name:
                raise self.error(
                    node.start,
                    "the column '"
                    + scope.labels[at]
                    + "' must be in GROUP BY or inside an aggregate",
                )
        var flat = scope.copy()
        flat.clause = "SELECT"
        flat.computed = Dict[String, String]()
        var positions = Dict[String, Int]()
        for i in range(len(flat.names)):
            positions[flat.names[i]] = i
        for name in scope.empty.columns():
            if name not in positions:
                flat.names.append(name)
                flat.labels.append("")
                flat.owners.append(0)
                flat.hidden.append(True)
                positions[name] = len(flat.names) - 1
        flat.last = len(flat.names)
        for ref arg in node.args:
            arg = self.flattened(arg, scope, positions)
        self.tree.exprs.append(node^)
        var out = self.without_subqueries(
            len(self.tree.exprs) - 1, frame, flat, strict
        )
        flat.clause = ""
        flat.computed = scope.computed.copy()
        scope = flat^
        return out

    def flattened(
        mut self, expr: Int, scope: _Scope, positions: Dict[String, Int]
    ) raises -> Int:
        """`expr`, after GROUP BY, with the keys and aggregates it reads as
        columns of the grouped rows, at their `positions`."""
        var node = self.tree.exprs[expr].copy()
        if node.query < 0 and node.window < 0:
            var signature = self.signature(expr, scope)
            if signature in scope.computed:
                return self.column_at(
                    positions[scope.computed[signature]], node.start
                )
        if node.kind == COLUMN:
            var at = self.find_column(node, scope)
            if at >= 0 and scope.labels[at] != "":
                raise self.error(
                    node.start,
                    "the column '"
                    + node.text
                    + "' must be in GROUP BY or inside an aggregate",
                )
            if at < 0:
                var alias = self.find_alias(node, scope)
                if alias >= 0 and scope.outputs[alias].expr != expr:
                    return self.flattened(
                        scope.outputs[alias].expr, scope, positions
                    )
            return expr
        for ref arg in node.args:
            arg = self.flattened(arg, scope, positions)
        self.tree.exprs.append(node^)
        return len(self.tree.exprs) - 1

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

    def refuse_parameter_key(self, expr: Int, clause: String) raises:
        """An error if a GROUP BY or ORDER BY key is a parameter."""
        ref node = self.tree.exprs[expr]
        if node.parameter > 0:
            # A whole number here names a SELECT column, and a value passed
            # beside the query is not a name. As a constant it would group
            # or order nothing, so neither reading is useful.
            raise self.error(
                node.start,
                clause
                + " cannot take a parameter as a key; write the column or"
                + " its position in the query",
            )

    def position(self, expr: Int, clause: String, scope: _Scope) raises -> Int:
        """The SELECT item a whole number refers to, as in ORDER BY 2; -1 for
        any other expression."""
        self.refuse_parameter_key(expr, clause)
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
            var columns = List[Int]()
            self.find_columns(key, scope, columns)
            var value = self.checked(key, inside)
            var splits = False
            for column in columns:
                splits = splits or scope.names[column] not in fixed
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

    def is_grouping(self, expr: Int) -> Bool:
        ref node = self.tree.exprs[expr]
        return node.kind == CALL and (
            node.text == "grouping" or node.text == "grouping_id"
        )

    def grouping_sets(
        mut self, index: Int, scope: _Scope, aggregates: List[Int]
    ) raises -> List[List[Int]]:
        """The keys of each grouping set, with positions replaced by the
        SELECT expressions they stand for. Empty for a plain GROUP BY whose
        query does not call GROUPING."""
        var sets = List[List[Int]]()
        var query = self.tree.queries[index].copy()
        var asked = query.grouping_sets
        for aggregate in aggregates:
            if self.is_grouping(aggregate):
                if len(query.group_by) == 0:
                    raise self.error(
                        self.start(aggregate),
                        self.tree.exprs[aggregate].text.upper()
                        + " needs a GROUP BY",
                    )
                asked = True
        if not asked:
            return sets^
        for one in query.group_by:
            var keys = List[Int]()
            for key in one:
                var at = self.position(key, "GROUP BY", scope)
                keys.append(scope.outputs[at].expr if at >= 0 else key)
            sets.append(keys^)
        return sets^

    def aggregate_sets(
        mut self,
        frame: LazyFrame,
        mut scope: _Scope,
        sets: List[List[Int]],
        aggregates: List[Int],
    ) raises -> LazyFrame:
        """Compute the aggregates once for each grouping set, and point
        `scope` at the result. Every key is a column of it, null in the rows
        of a set that does not group by it; what SELECT computes from a key
        is therefore null there too."""
        var inside = scope.within("GROUP BY")
        var computed = Dict[String, String]()
        var added = List[Expr]()
        var every = List[String]()
        var members = List[List[String]]()
        for keys in sets:
            var names = List[String]()
            for key in keys:
                var signature = self.signature(key, scope)
                if signature not in computed:
                    var node = self.tree.exprs[key].copy()
                    var name = "__sql_key_" + String(len(every))
                    if (
                        node.kind == COLUMN
                        and self.find_column(node, scope) >= 0
                    ):
                        name = scope.names[self.find_column(node, scope)]
                    else:
                        added.append(self.checked(key, inside).alias(name))
                    every.append(name)
                    computed[signature] = name
                ref name = computed[signature]
                if name not in names:
                    names.append(name)
            members.append(names^)
        var values = List[Expr]()
        var rows = scope.within("another aggregate")
        var measured = False
        for aggregate in aggregates:
            var signature = self.signature(aggregate, scope)
            if signature in computed:
                continue
            var name = "__sql_value_" + String(len(values))
            computed[signature] = name
            if self.is_grouping(aggregate):
                var node = self.tree.exprs[aggregate].copy()
                var names = List[String]()
                for arg in node.args:
                    var key = self.signature(arg, scope)
                    if key not in computed or computed[key] not in every:
                        raise self.error(
                            self.start(arg),
                            node.text.upper()
                            + " takes expressions that GROUP BY groups by",
                        )
                    names.append(computed[key])
                if len(node.args) == 0:
                    if node.text == "grouping":
                        raise self.error(
                            node.start, "GROUPING needs an argument"
                        )
                    names = every.copy()
                if node.flag or node.filter >= 0:
                    raise self.error(
                        node.start,
                        node.text.upper() + " takes no DISTINCT or FILTER",
                    )
                if len(every) == 0:
                    values.append(lit(Int64(0)).alias(name))
                else:
                    values.append(grouping_id(names).alias(name))
                continue
            var value = self.aggregate_call(aggregate, rows)
            self.check(value, aggregate, scope)
            values.append(value.alias(name))
            measured = True
        if not measured:
            values.append(row_count().alias("__sql_count"))
        var out: LazyFrame
        if len(every) == 0:
            # Only (): each set is the one group that holds every row.
            var total = frame.select_exprs(values)
            var totals = List[LazyFrame]()
            for _ in sets:
                totals.append(total.copy())
            out = concat(totals) if len(totals) > 1 else total^
        else:
            var input = frame.copy()
            if len(added) > 0:
                input = frame.with_columns(added)
            out = input.group_by_grouping_sets(members).agg(values)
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
        if node.window >= 0:
            for part in self.window_reads(node.window):
                self.find_aggregates(part, scope, found)
        for arg in node.args:
            self.find_aggregates(arg, scope, found)

    def find_columns(
        self, expr: Int, scope: _Scope, mut found: List[Int]
    ) raises:
        """Append the positions of the columns `expr` reads, also through
        aliases."""
        ref node = self.tree.exprs[expr]
        if node.kind == COLUMN:
            var at = self.find_column(node, scope)
            if at >= 0:
                found.append(at)
                return
            var alias = self.find_alias(node, scope)
            if alias >= 0 and scope.outputs[alias].expr != expr:
                self.find_columns(scope.outputs[alias].expr, scope, found)
            return
        for arg in node.args:
            self.find_columns(arg, scope, found)

    def reads_rows(self, expr: Int, scope: _Scope) raises -> Bool:
        """Whether the value comes from the rows, not only from literals."""
        var columns = List[Int]()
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
                ref name = scope.names[at]
                return "(c " + String(name.byte_length()) + ":" + name + ")"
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

    def first_of_each(
        mut self,
        frame: LazyFrame,
        scope: _Scope,
        keys: List[Int],
        sorted: Bool,
    ) raises -> LazyFrame:
        """DISTINCT ON: the first row, in the query's order, for each value
        of the keys."""
        var names = List[String]()
        var added = List[Expr]()
        for key in keys:
            var at = self.position(key, "DISTINCT ON", scope)
            var expr = scope.outputs[at].expr if at >= 0 else key
            var name = self.fresh("distinct")
            added.append(self.checked(expr, scope).alias(name))
            names.append(name)
        return frame.with_columns(added).unique(
            names, keep="first" if sorted else "any", maintain_order=sorted
        )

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
        if node.qualifier != "" and node.qualifier.lower() not in scope.tables:
            for outer in self.enclosing:
                if node.qualifier.lower() in outer.tables:
                    raise self.unsupported(node.start, self.outer_read(node))
            raise self.error(
                node.start,
                "there is no table named '" + node.qualifier + "' in FROM",
            )

    def find_column(self, node: SqlExpr, scope: _Scope) raises -> Int:
        """The position of the column a name refers to, or -1. A column
        spelled exactly so comes first; otherwise letter case must leave only
        one."""
        if node.column >= 0:
            return node.column
        self.check_qualifier(node, scope)
        if len(scope.levels) > 0:
            var own = scope.copy()
            var start = own.levels.pop()
            own.first = start
            var outer_levels = own.levels.copy()
            own.levels = List[Int]()
            var found = self.find_column(node, own)
            if found >= 0:
                return found
            own.first = scope.first
            own.last = start
            own.levels = outer_levels^
            return self.find_column(node, own)
        var found = self.find_spelled(node, scope, False)
        return found if found >= 0 else self.find_spelled(node, scope, True)

    def find_spelled(
        self, node: SqlExpr, scope: _Scope, any_case: Bool
    ) raises -> Int:
        var qualifier = node.qualifier.lower()
        var name = node.text.lower() if any_case else node.text.copy()
        var found = -1
        for i in range(scope.first, scope.last):
            if any_case:
                if scope.labels[i].lower() != name:
                    continue
            elif scope.labels[i] != name:
                continue
            if qualifier == "":
                if scope.hidden[i]:
                    continue
            elif scope.tables[scope.owners[i]] != qualifier:
                continue
            if found >= 0:
                raise self.error(
                    node.start,
                    "the name '"
                    + node.text
                    + "' matches both "
                    + self.described(scope, found)
                    + " and "
                    + self.described(scope, i),
                )
            found = i
        return found

    def outer_read(self, node: SqlExpr) -> String:
        """The error for a name of an outer query read where no plan of a
        subquery reaches it."""
        var what = (
            "'" + node.qualifier + "', a table"
        ) if node.qualifier else ("'" + node.text + "', a column")
        return (
            "reading "
            + what
            + " of an outer query, from a subquery in FROM, a set operation,"
            " a join's ON or ORDER BY inside a subquery, is"
        )

    def described(self, scope: _Scope, at: Int) -> String:
        """A column as it can be written to mean no other."""
        ref table = scope.tables[scope.owners[at]]
        return "'" + (table + "." if table else "") + scope.labels[at] + "'"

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
            if scope.clause == "" and scope.labels[at] != "":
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
        # The innermost query is the one being planned, whose names a clause
        # may not all see, as ON sees only the tables it joins.
        for i in range(len(self.enclosing) - 1):
            var outer = self.enclosing[i].within("SELECT")
            var found: Int
            try:
                found = self.find_column(node, outer)
            except:
                found = -1
            if found >= 0:
                raise self.unsupported(node.start, self.outer_read(node))
        var known = String("")
        var shown = 0
        for i in range(scope.first, scope.last):
            if scope.hidden[i]:
                continue
            if shown == 10:
                known += ", ..."
                break
            known += (", " if shown else "") + scope.labels[i]
            shown += 1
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
        if value.kind == _MIDNIGHT and dtype.is_date():
            var day = value.expr.cast(DataType.DATE)
            return lit(scope.empty.select(day.alias("v")).item())
        if value.kind == _DECIMAL and dtype.is_float():
            return lit(Float64(value.text))
        return value.expr.copy()

    def matched(
        self,
        values: List[_Bound],
        args: List[Int],
        scope: _Scope,
        compared: Bool = False,
    ) raises -> List[Expr]:
        """Operands of one comparison or choice, with literals as the type of
        the others, and dates as timestamps when compared with them. With
        `compared`, only whether the operands are equal or in order matters,
        not the type of a result."""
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
            if compared and target and target.value().is_decimal():
                var fitted = self.decimal_constant(
                    value, args[i], target.value(), scope
                )
                if fitted:
                    exprs.append(fitted.take())
                    continue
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

    def decimal_constant(
        self, value: _Bound, arg: Int, dtype: DataType, scope: _Scope
    ) raises -> Optional[Expr]:
        """A whole-number constant, such as `8` or `8 + 10`, as a decimal of
        type `dtype` if it fits. A decimal column then meets a value of its
        own type, and no row of it is converted to compare them."""
        var number = 0
        if value.kind == _INTEGER:
            try:
                number = Int(value.text)
            except:
                return None
        elif (
            value.kind == _VALUE
            and not self.has_subquery(arg)
            and not self.reads_rows(arg, scope)
            and self.dtype(value, scope).is_integer()
        ):
            try:
                var cell = scope.empty.select(
                    value.expr.cast(DataType.INT64).alias("v")
                ).item()
                if cell.is_null():
                    return None
                number = Int(cell.int64())
            except:
                # Left to fail, if it does, where it is computed.
                return None
        else:
            return None
        var limit = 1
        for _ in range(min(dtype.precision() - dtype.scale(), 18)):
            limit *= 10
        if number <= -limit or number >= limit:
            return None
        return Optional(lit(String(number)).cast(dtype))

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
        if kind == FLOAT_LITERAL:
            return _Bound(lit(_float_value(node.text)))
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
        raise self.unsupported(node.start, "a subquery in this place is")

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
        for i in range(2):
            if self.tree.exprs[node.args[i]].kind == INTERVAL_LITERAL:
                return self.shifted(node, op, i, scope)
        var values = self.bind_all(node.args, scope)
        if op == "||":
            return self.concatenated(values, scope, False)
        if op == "+" or op == "-" or op == "*":
            return self.arithmetic(node, op, values, scope)
        if op == "/" or op == "//" or op == "%":
            return self.arithmetic(node, op, values, scope)
        if op == "similar to" or op == "not similar to" or "~" in op:
            return self.regex_match(node, op, values)
        var sides = self.matched(values, node.args, scope, True)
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
        if self.may_be_temporal(node.args[0], scope) or self.may_be_temporal(
            node.args[1], scope
        ):
            var types: List[DataType] = [
                self.dtype(_Bound(left.copy()), scope),
                self.dtype(_Bound(right.copy()), scope),
            ]
            if types[0].is_temporal() or types[1].is_temporal():
                return self.date_arithmetic(node, op, left, right, types)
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

    def date_arithmetic(
        self,
        node: SqlExpr,
        op: String,
        left: Expr,
        right: Expr,
        types: List[DataType],
    ) raises -> _Bound:
        """A date and a number of days, or the time between two dates (whole
        days) or timestamps (a duration)."""
        if types[0].is_date() and types[1].is_integer():
            var days = duration(days=right.cast(DataType.INT64))
            if op == "+":
                return _Bound((left + days).cast(DataType.DATE))
            if op == "-":
                return _Bound((left - days).cast(DataType.DATE))
        if types[0].is_integer() and types[1].is_date() and op == "+":
            var days = duration(days=left.cast(DataType.INT64))
            return _Bound((right + days).cast(DataType.DATE))
        if op == "-":
            if types[0].is_date() and types[1].is_date():
                return _Bound((left - right).dt().total_days())
            if types[0].is_datetime() and types[1].is_date():
                return _Bound(left - right.cast(types[0]))
            if types[0].is_date() and types[1].is_datetime():
                return _Bound(left.cast(types[1]) - right)
            if types[0].is_datetime() and types[0] == types[1]:
                return _Bound(left - right)
        raise self.error(
            node.start,
            "cannot compute "
            + String(types[0])
            + " "
            + op
            + " "
            + String(types[1]),
        )

    def shifted(
        mut self, node: SqlExpr, op: String, interval: Int, scope: _Scope
    ) raises -> _Bound:
        """A date or timestamp and an INTERVAL. The result is a timestamp."""
        var span = self.tree.exprs[node.args[interval]].copy()
        var other = node.args[1 - interval]
        var value = self.bind(other, scope)
        if value.kind == _TEXT:
            value = _Bound(
                self.typed(value, DataType.DATE, self.start(other), scope)
            )
        var dtype = self.dtype(value, scope)
        if not (dtype.is_date() or dtype.is_datetime()) or not (
            op == "+" or (op == "-" and interval == 1)
        ):
            raise self.error(
                node.start,
                "an INTERVAL can only be added to or subtracted from a date or"
                " timestamp",
            )
        var count = Int(span.extra)
        var shift = interval_text(span.text, -count if op == "-" else count)
        if shift == "":
            raise self.error(
                span.start, "there is no INTERVAL unit " + span.text.upper()
            )
        var shifted = value.expr.copy()
        if dtype.is_date():
            shifted = shifted.cast(DataType.datetime("us"))
        shifted = shifted.dt().offset_by(shift)
        var columns = List[Int]()
        self.find_columns(other, scope, columns)
        if len(columns) > 0 or scope.clause == "":
            return _Bound(shifted^)
        # A constant is computed now, so that filters on it stay simple.
        var moment = lit(scope.empty.select(shifted.alias("v")).item())
        var day = moment.cast(DataType.DATE)
        var same = scope.empty.select(
            (day.cast(DataType.datetime("us")) == moment).alias("v")
        ).item()
        if dtype.is_date() and same.bool():
            return _Bound(moment^, _MIDNIGHT, "")
        return _Bound(moment^)

    def may_be_temporal(self, expr: Int, scope: _Scope) raises -> Bool:
        """Whether `expr` reads a date or time anywhere, which is cheaper to
        rule out than its type is to compute."""
        ref node = self.tree.exprs[expr]
        if node.kind == DATE_LITERAL or node.kind == TIMESTAMP_LITERAL:
            return True
        if node.kind == CAST or node.kind == CALL:
            return True
        if node.kind == INTERVAL_LITERAL:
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
        var parts = self.matched(values, node.args, scope, True)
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
        """SIMILAR TO matches the whole string; `~` finds a match anywhere
        in it."""
        var pattern = self.text_of(node.args[1], "a regular expression")
        var sought = String("(?i)" if "*" in op else "")
        if "~" in op:
            sought += pattern
        else:
            sought += "\\A(?:" + pattern + ")\\z"
        var found = values[0].expr.str().contains(sought)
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

    # Windows --------------------------------------------------------------
    # Window functions are computed after grouping, as columns added to the
    # rows. SELECT, QUALIFY and ORDER BY then read those columns.

    def has_window(self, expr: Int) -> Bool:
        ref node = self.tree.exprs[expr]
        if node.window >= 0:
            return True
        for arg in node.args:
            if self.has_window(arg):
                return True
        return False

    def find_windows(self, expr: Int, mut found: List[Int]):
        """Append the window functions within `expr`, each once."""
        ref node = self.tree.exprs[expr]
        if node.window >= 0:
            if expr not in found:
                found.append(expr)
            return
        for arg in node.args:
            self.find_windows(arg, found)

    def refuse_windows(self, query: SqlQuery) raises:
        """Report a window function in a clause that runs before windows are
        computed."""
        var places = List[Int]()
        var clauses = List[String]()
        if query.where_ >= 0:
            places.append(query.where_)
            clauses.append("WHERE; filter by it with QUALIFY")
        for keys in query.group_by:
            for key in keys:
                places.append(key)
                clauses.append("GROUP BY")
        if query.having >= 0:
            places.append(query.having)
            clauses.append("HAVING; filter by it with QUALIFY")
        for i in range(len(places)):
            var found = List[Int]()
            self.find_windows(places[i], found)
            if len(found) > 0:
                raise self.error(
                    self.start(found[0]),
                    "a window function is not allowed in " + clauses[i],
                )

    def window(self, index: Int, depth: Int = 0) raises -> SqlWindow:
        """A window, with what it takes from the named window it extends."""
        var own = self.tree.windows[index].copy()
        if own.base == "":
            return own^
        var folded = own.base.lower()
        for named in self.windows:
            if self.tree.windows[named].name.lower() != folded:
                continue
            if depth > len(self.windows):
                raise self.error(
                    own.start,
                    "the window '" + own.base + "' is defined by itself",
                )
            var out = self.window(named, depth + 1)
            if len(own.partition_by) > 0:
                raise self.error(
                    own.start,
                    "a window that extends '"
                    + own.base
                    + "' cannot have its own PARTITION BY",
                )
            if len(own.order_by) > 0:
                if len(out.order_by) > 0:
                    raise self.error(
                        own.start,
                        "the window '" + own.base + "' already has an ORDER BY",
                    )
                out.order_by = own.order_by.copy()
            if own.frame != "":
                out.frame = own.frame.copy()
                out.from_bound = own.from_bound.copy()
                out.from_offset = own.from_offset
                out.to_bound = own.to_bound.copy()
                out.to_offset = own.to_offset
            out.start = own.start
            return out^
        raise self.error(
            own.start, "there is no window named '" + own.base + "'"
        )

    def window_reads(self, index: Int) -> List[Int]:
        """The PARTITION BY and ORDER BY expressions of a window."""
        var out = List[Int]()
        try:
            var window = self.window(index)
            out = window.partition_by.copy()
            for key in window.order_by:
                out.append(key.expr)
        except:
            # Reported where the window is computed.
            pass
        return out^

    def window_key(self, window: SqlWindow, scope: _Scope) raises -> String:
        """Text that is equal for windows with the same partitions and
        order, which can share one sort."""
        var key = String("")
        for part in window.partition_by:
            key += self.signature(part, scope)
        key += " by"
        for order in window.order_by:
            key += self.signature(order.expr, scope)
            key += "d" if order.descending else "a"
            key += "f" if order.nulls_first else "l"
        return key^

    def window_column(
        mut self, expr: Int, scope: _Scope, mut added: List[Expr]
    ) raises -> String:
        """The column holding a PARTITION BY or ORDER BY expression, adding
        one to `added` if the rows have none."""
        var name = self.column_read(expr, scope)
        if name == "":
            name = self.fresh("window")
            added.append(self.checked(expr, scope).alias(name))
        return name^

    def with_windows(
        mut self,
        query: SqlQuery,
        mut frame: LazyFrame,
        mut scope: _Scope,
        mut order: List[OrderKey],
    ) raises -> Int:
        """Compute the window functions of SELECT, QUALIFY and ORDER BY as
        columns of `frame`, and make those clauses read the columns. Returns
        QUALIFY's condition, or -1."""
        var calls = List[Int]()
        for output in scope.outputs:
            self.find_windows(output.expr, calls)
        if query.qualify >= 0:
            self.find_windows(query.qualify, calls)
        for key in order:
            self.find_windows(key.expr, calls)
        if len(calls) == 0:
            return query.qualify
        var inside = scope.copy()
        if scope.clause != "":
            inside.clause = "a window function"
        var windows = List[SqlWindow]()
        var keys = List[String]()
        for call in calls:
            var window = self.window(self.tree.exprs[call].window)
            keys.append(self.window_key(window, inside))
            windows.append(window^)
        var results = List[String](length=len(calls), fill="")
        for i in range(len(calls)):
            if results[i] != "":
                continue
            # Every function of one window: a column for each of its
            # expressions, one sort by its order, then the functions.
            var added = List[Expr]()
            var partition = List[String]()
            for part in windows[i].partition_by:
                var name = self.window_column(part, inside, added)
                if name not in partition:
                    partition.append(name^)
            if len(partition) == 0:
                # One partition holding every row.
                var all_rows = self.fresh("window")
                added.append(lit(Int64(0)).alias(all_rows))
                partition.append(all_rows^)
            var peers = partition.copy()
            var names = List[String]()
            var descending = List[Bool]()
            var nulls_last = List[Bool]()
            for key in windows[i].order_by:
                var name = self.window_column(key.expr, inside, added)
                if name in names:
                    continue
                names.append(name)
                descending.append(key.descending)
                nulls_last.append(not key.nulls_first)
                if name not in peers:
                    peers.append(name^)
            if len(added) > 0:
                frame = frame.with_columns(added)
            if len(names) > 0:
                frame = frame.sort(
                    names, descending=descending, nulls_last=nulls_last
                )
            var columns = WindowColumns(
                partition^,
                peers^,
                self.fresh("window"),
                self.fresh("window"),
                names.copy(),
                descending.copy(),
            )
            var steps = WindowSteps(self.fresh("window"))
            var values = List[Expr]()
            # An aggregate of the whole partition needs no row numbers.
            var numbered = False
            for j in range(i, len(calls)):
                if keys[j] != keys[i]:
                    continue
                numbered = numbered or not (
                    is_aggregate(self.tree.exprs[calls[j]].text)
                    and windows[j].frame == ""
                    and len(windows[j].order_by) == 0
                )
            if numbered:
                frame = frame.with_columns(
                    [
                        (
                            int_range(row_count()).over(columns.partition)
                            + lit(Int64(1))
                        ).alias(columns.row),
                        row_count()
                        .over(columns.partition)
                        .cast(DataType.INT64)
                        .alias(columns.rows),
                    ]
                )
            for j in range(i, len(calls)):
                if keys[j] != keys[i]:
                    continue
                results[j] = self.fresh("window")
                var value = self.window_call(
                    calls[j], windows[j], columns, inside, steps
                )
                values.append(value.alias(results[j]))
            for stage in steps.stages():
                frame = frame.with_columns(stage)
            frame = frame.with_columns(values)
        var schema = self.schema_of(frame, self.start(calls[0]))
        var columns = List[Int]()
        for i in range(len(calls)):
            scope.add_computed(results[i], schema.column(results[i]))
            columns.append(
                self.column_at(len(scope.names) - 1, self.start(calls[i]))
            )
        for i in range(len(scope.outputs)):
            var expr = scope.outputs[i].expr
            var lowered = self.without_windows(expr, calls, columns)
            if lowered != expr:
                scope.outputs[i].expr = lowered
                for ref key in order:
                    if key.expr == expr:
                        key.expr = lowered
        for ref key in order:
            key.expr = self.without_windows(key.expr, calls, columns)
        if query.qualify < 0:
            return -1
        return self.without_windows(query.qualify, calls, columns)

    def without_windows(
        mut self, expr: Int, calls: List[Int], columns: List[Int]
    ) -> Int:
        """`expr` with each window function replaced by its column."""
        for i in range(len(calls)):
            if calls[i] == expr:
                return columns[i]
        if not self.has_window(expr):
            return expr
        var node = self.tree.exprs[expr].copy()
        for ref arg in node.args:
            arg = self.without_windows(arg, calls, columns)
        self.tree.exprs.append(node^)
        return len(self.tree.exprs) - 1

    def frame_offset(mut self, expr: Int, scope: _Scope) raises -> Int:
        """A ROWS or GROUPS frame's offset: a number of rows or of groups,
        from an expression that reads no column. A number with a fraction
        is rounded to the nearest whole one, halves away from zero, as
        casting it to an integer rounds."""
        if expr < 0:
            return 0
        ref node = self.tree.exprs[expr]
        if node.kind == NUMBER_LITERAL:
            var whole = Optional[Int]()
            try:
                whole = Int(node.text)
            except:
                pass
            if whole:
                return whole.value()
        var value = self.constant_offset(expr, scope)
        var dtype = value.dtype()
        if not dtype.is_numeric():
            raise self.error(
                self.start(expr),
                "a frame's offset must be a number, not " + dtype.name(),
            )
        if dtype.is_integer():
            return Int(value.cast(DataType.INT64).get(0).int64())
        var number = value.cast(DataType.FLOAT64).get(0).float64()
        return Int(floor(number + 0.5))

    def constant_offset(mut self, expr: Int, scope: _Scope) raises -> Series:
        """The value of a frame offset written as an expression that reads
        no column, as a column of one row; an error if it is null or below
        zero."""
        var bound = self.bind(expr, scope)
        var at = self.start(expr)
        if bound.kind == _NULL:
            raise self.error(at, "a frame's offset cannot be NULL")
        if not reads_no_rows(bound.expr)[len(bound.expr._nodes) - 1]:
            raise self.unsupported(
                at,
                "a frame offset that reads a column (a different offset"
                " for each row) is",
            )
        var row = DataFrame([Series(_ROW, Column[Bool]([True]))])
        var value: Series
        try:
            value = row.select(bound.expr.alias("offset")).get_column("offset")
        except error:
            raise self.error(at, String(error))
        if value.null_count() > 0:
            raise self.error(at, "a frame's offset cannot be NULL")
        var dtype = value.dtype()
        if (
            dtype.is_numeric()
            and value.cast(DataType.FLOAT64).get(0).float64() < 0
        ):
            raise self.error(at, "a frame's offset cannot be negative")
        return value^

    def window_call(
        mut self,
        expr: Int,
        window: SqlWindow,
        columns: WindowColumns,
        scope: _Scope,
        mut steps: WindowSteps,
    ) raises -> Expr:
        """One window function over rows in its window's order."""
        var node = self.tree.exprs[expr].copy()
        ref name = node.text
        var frame = WindowFrame(ROW_EDGE, 0, ROW_EDGE, 0)
        var keyed = Optional[KeyedFrame]()
        var measured = window.frame == "groups" or (
            window.frame == "range"
            and (
                window.from_bound in ["preceding", "following"]
                or window.to_bound in ["preceding", "following"]
            )
        )
        try:
            if measured:
                # The edges' order is checked as a ROWS frame's would be;
                # their amounts are read with the key they measure.
                _ = window_frame(
                    "rows",
                    window.from_bound,
                    0,
                    window.to_bound,
                    0,
                    len(window.order_by) > 0,
                )
                keyed = self.keyed_frame(window, columns, scope, steps)
            else:
                frame = window_frame(
                    window.frame,
                    window.from_bound,
                    self.frame_offset(window.from_offset, scope),
                    window.to_bound,
                    self.frame_offset(window.to_offset, scope),
                    len(window.order_by) > 0,
                )
        except error:
            var message = String(error)
            if message.startswith("SQL error"):
                raise error^
            raise self.error(window.start, message)
        var ignore_nulls = node.extra == "ignore nulls"
        if ignore_nulls and name not in [
            "lag",
            "lead",
            "first_value",
            "last_value",
            "nth_value",
        ]:
            # An aggregate skips nulls already, and a rank reads no value.
            raise self.error(
                node.start,
                "IGNORE NULLS applies to LAG, LEAD, FIRST_VALUE and"
                " LAST_VALUE, not to " + name.upper(),
            )
        if is_aggregate(name) and keyed:
            return self.framed_aggregate(
                node, frame, columns, scope, steps, keyed
            )
        if is_aggregate(name):
            if frame.whole() or frame.peers():
                # The aggregate of a group of rows, given to each of them.
                var value = self.aggregate_call(expr, scope)
                self.check(value, expr, scope)
                if frame.whole():
                    return value.over(columns.partition)
                return value.over(columns.peers)
            if frame.empty():
                # The aggregate over each row alone has the result's type
                # and raises the errors the call would.
                var typed = self.framed_aggregate(
                    node,
                    WindowFrame(ROW_EDGE, 0, ROW_EDGE, 0),
                    columns,
                    scope,
                    steps,
                )
                if name == "count":
                    return no_rows_count(columns)
                return no_rows(typed, columns)
            return self.framed_aggregate(node, frame, columns, scope, steps)
        if node.flag or node.filter >= 0:
            raise self.error(
                node.start,
                "DISTINCT and FILTER need an aggregate; "
                + name.upper()
                + " is not one",
            )
        if is_ranking(name):
            var buckets = 1
            self.argument_count(node, 1 if name == "ntile" else 0)
            if name == "ntile":
                buckets = self.integer_of(node.args[0], "NTILE's bucket count")
            try:
                return window_ranking(name, buckets, columns, steps)
            except error:
                raise self.error(node.start, String(error))
        if name == "lag" or name == "lead":
            self.argument_count(node, 1, 3)
            var values = self.bind_all(node.args, scope)
            var offset = 1
            if len(values) > 1:
                offset = self.integer_of(
                    node.args[1], name.upper() + "'s offset"
                )
            var value = values[0].expr.copy()
            var fill = Optional[Expr]()
            if len(values) > 2 and values[2].kind != _NULL:
                var both: List[_Bound] = [values[0].copy(), values[2].copy()]
                var sides = self.matched(
                    both, [node.args[0], node.args[2]], scope
                )
                value = sides[0].copy()
                fill = sides[1].copy()
                self.check(sides[1], node.args[2], scope)
            self.check(value, node.args[0], scope)
            return window_shift(
                value,
                offset if name == "lag" else -offset,
                fill,
                columns,
                ignore_nulls,
            )
        if name == "first_value" or name == "last_value":
            self.argument_count(node, 1)
            var value = self.checked(node.args[0], scope)
            if keyed:
                var function = String(
                    "first" if name == "first_value" else "last"
                )
                if ignore_nulls:
                    function += "_valid"
                return keyed_value(value, function, keyed.value(), columns)
            if frame.empty():
                return no_rows(value, columns)
            if name == "first_value":
                if ignore_nulls:
                    return window_first_valid(value, frame, columns, steps)
                return window_first(value, frame, columns)
            if ignore_nulls:
                return window_last_valid(value, frame, columns, steps)
            return window_last(value, frame, columns)
        if name == "nth_value":
            self.argument_count(node, 2)
            var value = self.checked(node.args[0], scope)
            var position = self.integer_of(node.args[1], "NTH_VALUE's position")
            if position < 1:
                raise self.error(
                    node.start, "NTH_VALUE's position must be 1 or more"
                )
            if not keyed and (ignore_nulls or frame.first == PEER_EDGE):
                # The nth row from a first peer, or the nth value that is
                # not null, is a different number of rows away for each row:
                # the frame is found as a run of rows instead.
                keyed = keyed_from(frame, columns, steps)
            if keyed:
                return keyed_value(
                    value,
                    "nth_valid" if ignore_nulls else "nth",
                    keyed.value(),
                    columns,
                    position,
                )
            if frame.empty():
                return no_rows(value, columns)
            try:
                return window_nth(value, position, frame, columns)
            except error:
                raise self.error(node.start, String(error))
        raise self.error(node.start, name.upper() + " is not a window function")

    def framed_aggregate(
        mut self,
        node: SqlExpr,
        frame: WindowFrame,
        columns: WindowColumns,
        scope: _Scope,
        mut steps: WindowSteps,
        keyed: Optional[KeyedFrame] = None,
    ) raises -> Expr:
        """An aggregate over a frame that is part of the partition, from
        running values read at the frame's edges, or over the runs of rows
        a `keyed` frame finds."""
        ref name = node.text
        var what = name.upper()
        if node.flag:
            what += "(DISTINCT ...)"
        var statistic = _is_frame_statistic(name)
        if (
            node.flag
            or not statistic
            and name
            not in [
                "count",
                "sum",
                "avg",
                "mean",
                "min",
                "max",
                "bool_and",
                "bool_or",
                "first",
                "last",
            ]
        ):
            raise self.unsupported(
                node.start,
                what + " over a frame that is part of the partition is",
            )
        var keep = Optional[Expr]()
        if node.filter >= 0:
            keep = self.condition(node.filter, scope)
        if name == "count":
            var all_rows = len(node.args) == 0
            if len(node.args) == 1:
                ref arg = self.tree.exprs[node.args[0]]
                all_rows = arg.kind == STAR or arg.kind == NUMBER_LITERAL
            if all_rows:
                var counted = Optional[Expr]()
                if keep:
                    counted = when(keep.value()).then(lit(True)).end()
                if keyed:
                    return keyed_count(counted, keyed.value(), columns)
                return window_count(counted, frame, columns, steps)
        var quantile = Float64(0.5)
        if name.startswith("quantile"):
            self.argument_count(node, 2)
            quantile = self.quantile_fraction(node, scope)
        else:
            self.argument_count(node, 1)
        var bound = self.bind(node.args[0], scope)
        self.check(bound.expr, node.args[0], scope)
        var dtype = self.dtype(bound, scope)
        if statistic and name != "quantile" and name != "quantile_disc":
            if not (dtype.is_numeric() or dtype == DataType.NULL):
                raise self.unsupported(
                    node.start,
                    what
                    + " of "
                    + dtype.name()
                    + " values over a frame that is part of the partition"
                    " is",
                )
        var value = bound.expr.copy()
        if reads_no_rows(value)[len(value._nodes) - 1]:
            # A constant has a value at every row of the frame, so SUM(1)
            # counts the frame's rows. The running steps read a value per
            # row, so the constant is given one at each row.
            if dtype == DataType.NULL:
                # A bare NULL is taken as an integer, the type a bare whole
                # number has; any type of null gives the same answer.
                value = value.cast(DataType.INT32)
                dtype = DataType.INT32
            value = self.at_every_row(value, node, scope)
        if keep:
            value = when(keep.value()).then(value).end()
        if statistic and not keyed:
            # Read over each row's frame as a run of rows: by row number
            # for a frame with a row offset, else by group of peers.
            var runs = keyed_from(frame, columns, steps)
            return self.keyed_aggregate(
                name, value, dtype, runs, columns, quantile
            )
        if keyed:
            return self.keyed_aggregate(
                name, value, dtype, keyed.value(), columns, quantile
            )
        if name == "first":
            return window_first(value, frame, columns)
        if name == "last":
            return window_last(value, frame, columns)
        if name == "count":
            return window_count(Optional[Expr](value^), frame, columns, steps)
        if name == "sum" or name == "avg" or name == "mean":
            # Narrow integers add up as Int64, and conditions as 0 and 1.
            if dtype == DataType.BOOL or (
                dtype.is_integer() and dtype.bit_width() < 64
            ):
                value = value.cast(DataType.INT64)
            if name == "sum":
                return window_sum(value, frame, columns, steps)
            return window_mean(value, frame, columns, steps)
        try:
            if name == "min" or name == "max":
                return window_extreme(
                    value, name == "max", dtype, frame, columns, steps
                )
            # As numbers, whose least and greatest say the same.
            return window_extreme(
                value.cast(DataType.UINT8),
                name == "bool_or",
                DataType.UINT8,
                frame,
                columns,
                steps,
            ).cast(DataType.BOOL)
        except error:
            raise self.error(node.start, String(error))

    def keyed_aggregate(
        self,
        name: String,
        value: Expr,
        dtype: DataType,
        frame: KeyedFrame,
        columns: WindowColumns,
        quantile: Float64 = 0.5,
    ) raises -> Expr:
        """An aggregate over a frame measured in key values or peer
        groups. `quantile` is the fraction of a quantile function."""
        if name == "median" or name == "quantile_cont":
            return keyed_quantile(
                value, "quantile_cont", quantile, frame, columns
            )
        if name == "quantile" or name == "quantile_disc":
            return keyed_quantile(
                value, "quantile_disc", quantile, frame, columns
            )
        if name.startswith("stddev") or name.startswith("var"):
            # The sample forms divide by one less than the count.
            var ddof = 0 if name.endswith("_pop") else 1
            var function = String("std") if name.startswith(
                "stddev"
            ) else String("var")
            return keyed_moment(value, function, ddof, frame, columns)
        if name == "first":
            return keyed_value(value, "first", frame, columns)
        if name == "last":
            return keyed_value(value, "last", frame, columns)
        if name == "count":
            return keyed_count(Optional[Expr](value.copy()), frame, columns)
        if name == "sum" or name == "avg" or name == "mean":
            # Narrow integers add up as Int64, and conditions as 0 and 1.
            var summed = value.copy()
            if dtype == DataType.BOOL or (
                dtype.is_integer() and dtype.bit_width() < 64
            ):
                summed = summed.cast(DataType.INT64)
            if name == "sum":
                return keyed_sum(summed, frame, columns)
            return keyed_mean(summed, frame, columns)
        if name == "min" or name == "max":
            return keyed_extreme(value, name == "max", dtype, frame, columns)
        # As numbers, whose least and greatest say the same.
        return keyed_extreme(
            value.cast(DataType.UINT8),
            name == "bool_or",
            DataType.UINT8,
            frame,
            columns,
        ).cast(DataType.BOOL)

    def keyed_frame(
        mut self,
        window: SqlWindow,
        columns: WindowColumns,
        scope: _Scope,
        mut steps: WindowSteps,
    ) raises -> KeyedFrame:
        """A RANGE frame with an offset, or a GROUPS frame, as edges
        measured in a key within which the rows are in order."""
        if window.frame == "groups":
            # Peer groups numbered from 1 in each partition: n groups before
            # the current row's is n below its number. Rows whose ORDER BY
            # is null are a group like any other.
            var key = peer_groups(columns, steps)
            return KeyedFrame(
                key^,
                self.group_edge(window.from_bound, window.from_offset, scope),
                self.group_edge(window.to_bound, window.to_offset, scope),
                False,
            )
        if len(window.order_by) != 1 or len(columns.order) != 1:
            raise self.error(
                window.start,
                "a RANGE frame with an offset needs exactly one ORDER BY"
                " expression",
            )
        var bound = self.bind(window.order_by[0].expr, scope)
        var dtype = self.dtype(bound, scope)
        if not (dtype.is_numeric() or dtype.is_date() or dtype.is_datetime()):
            raise self.error(
                self.start(window.order_by[0].expr),
                "a RANGE frame with an offset needs a number, date or"
                " timestamp to order by, not " + dtype.name(),
            )
        return KeyedFrame(
            col(columns.order[0]),
            self.range_edge(
                window.from_bound, window.from_offset, dtype, scope
            ),
            self.range_edge(window.to_bound, window.to_offset, dtype, scope),
            columns.descending[0],
        )

    def group_edge(
        mut self, bound: String, offset: Int, scope: _Scope
    ) raises -> String:
        if bound.startswith("unbounded"):
            return "u"
        if bound == "current row":
            return "+0"
        var count = self.frame_offset(offset, scope)
        return ("-" if bound == "preceding" else "+") + String(count)

    def range_edge(
        mut self, bound: String, offset: Int, dtype: DataType, scope: _Scope
    ) raises -> String:
        """One edge of a RANGE frame: an amount of the ORDER BY's own
        kind, a number, or for dates and timestamps an INTERVAL (a number
        of days for dates)."""
        if bound.startswith("unbounded"):
            return "u"
        if bound == "current row":
            return "+0"
        var sign = String("-") if bound == "preceding" else String("+")
        ref node = self.tree.exprs[offset]
        if node.kind == NULL_LITERAL:
            raise self.error(node.start, "a frame's offset cannot be NULL")
        if node.kind == UNARY and node.text == "-":
            raise self.error(node.start, "a frame's offset cannot be negative")
        if node.kind == INTERVAL_LITERAL:
            if not (dtype.is_date() or dtype.is_datetime()):
                raise self.error(
                    node.start,
                    "an INTERVAL frame offset needs a date or timestamp to"
                    " order by, not " + dtype.name(),
                )
            var count = Int(node.extra)
            if count < 0:
                raise self.error(
                    node.start, "a frame's offset cannot be negative"
                )
            var shift = interval_text(node.text, count)
            if shift == "":
                raise self.error(
                    node.start,
                    "there is no INTERVAL unit " + node.text.upper(),
                )
            return sign + shift
        if node.kind == NUMBER_LITERAL:
            if dtype.is_datetime():
                raise self.error(
                    node.start,
                    "a RANGE frame over timestamps needs INTERVAL offsets",
                )
            return sign + node.text
        # An expression that reads no column, as `1 + 1`: its value.
        var at = node.start
        var value = self.constant_offset(offset, scope)
        var kind = value.dtype()
        if not kind.is_numeric():
            raise self.unsupported(
                at,
                "a RANGE frame offset of type " + kind.name() + " is",
            )
        if dtype.is_datetime():
            raise self.error(
                at, "a RANGE frame over timestamps needs INTERVAL offsets"
            )
        if kind.is_integer():
            return sign + String(value.cast(DataType.INT128).get(0).int128())
        if kind.is_decimal():
            return sign + value.cast(DataType.STRING).get(0).string()
        var text = String(value.cast(DataType.FLOAT64).get(0).float64())
        for byte in text.as_bytes():
            if byte != 46 and (byte < 48 or byte > 57):
                # An exponent, infinity or NaN.
                raise self.error(
                    at, "a frame's offset must be a plain number, got " + text
                )
        return sign + text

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
            raise self.error(
                node.start,
                "a window function is not allowed in "
                + (scope.clause if scope.clause else "this place"),
            )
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
                    pattern = "(?i)" + pattern.copy()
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
        two = two or name.startswith("quantile")
        self.argument_count(node, 2 if two else 1)
        var bound = self.bind(node.args[0], rows)
        var value = bound.expr.copy()
        if reads_no_rows(value)[len(value._nodes) - 1]:
            # In SQL a constant has a value at every row, so SUM(1) counts
            # the rows. An expression's reduction of a literal is of the
            # one value, which would answer 1.
            if self.dtype(bound, rows) == DataType.NULL:
                # A bare NULL has no type for the aggregate to work in. It
                # is taken as an integer, the type a bare whole number has:
                # the result is the null (or zero count) that any type of
                # null gives.
                value = value.cast(DataType.INT32)
            value = self.at_every_row(value, node, rows)
        var by = value.copy()
        if name.startswith("arg_") or name.endswith("_by"):
            # A row whose value is null is not a candidate.
            by = self.bind(node.args[1], rows).expr.copy()
            if reads_no_rows(by)[len(by._nodes) - 1]:
                by = self.at_every_row(by, node, rows)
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
            # Integers of up to 32 bits add up as Int64 (`sum_type`).
            var total = value.sum(min_count=1)
            if self.is_condition(node.args[0], rows):
                return total.cast(DataType.INT64)
            return total^
        if name == "avg" or name == "mean":
            return value.mean()
        if name == "min":
            return value.min()
        if name == "max":
            # NaN orders above every number, so it is the greatest value
            # whenever one is present (and the least only when nothing else
            # is, which is what `min` gives).
            if self.dtype(bound, rows).is_float():
                return value.nan_max()
            return value.max()
        if name == "median":
            return value.median()
        if name.startswith("quantile"):
            var fraction = self.quantile_fraction(node, rows)
            var dtype = self.dtype(bound, rows)
            if not (dtype.is_numeric() or dtype == DataType.NULL):
                raise self.unsupported(
                    node.start,
                    name.upper() + " of " + dtype.name() + " values is",
                )
            if name == "quantile_cont":
                return value.quantile(fraction, "linear")
            # The discrete forms pick the smallest value that at least that
            # fraction of the values are at or below: one of the values, so
            # of their type.
            var found = value.quantile(fraction, "equiprobable")
            if dtype.is_integer():
                found = found.cast(dtype)
            return found^
        if name == "stddev" or name == "stddev_samp":
            return value.std()
        if name == "stddev_pop":
            return value.std(0)
        if name == "variance" or name == "var_samp":
            return value.var()
        if name == "var_pop":
            return value.var(0)
        if name == "product":
            # A product of no values is 1, the number that leaves a product
            # unchanged; an aggregate of no values is null.
            return when(value.count() > 0).then(value.product()).end()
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

    def quantile_fraction(
        mut self, node: SqlExpr, rows: _Scope
    ) raises -> Float64:
        """The fraction a quantile function's second argument writes: a
        number from 0 to 1."""
        var at = self.bind(node.args[1], rows)
        var fraction = Float64(0)
        ref written = self.tree.exprs[node.args[1]]
        if at.kind == _INTEGER or at.kind == _DECIMAL:
            fraction = Float64(at.text)
        elif written.kind == FLOAT_LITERAL:
            # A float passed as a parameter: the same number as the digits
            # that write it.
            fraction = _float_value(written.text)
        if (
            at.kind != _INTEGER
            and at.kind != _DECIMAL
            and written.kind != FLOAT_LITERAL
        ) or not (fraction >= 0 and fraction <= 1):
            raise self.error(
                self.start(node.args[1]),
                "the quantile must be a number from 0 to 1",
            )
        return fraction

    def at_every_row(
        self, constant: Expr, call: SqlExpr, rows: _Scope
    ) raises -> Expr:
        """`constant`, a value that reads no rows, as a value at each of
        `rows`, for the aggregate `call` to reduce.

        An aggregate reduces the values its input has at the rows, so its
        input must be something the rows give. Either branch of a choice
        made row by row is such a value, and when both branches are the
        constant the choice is the constant whatever it tests. The test
        (of any column of the frame; all have the same rows) only ties
        the value to the rows, so that a filter, a group or DISTINCT sees
        one value for each row it keeps."""
        var columns = rows.empty.columns()
        if len(columns) == 0:
            raise self.unsupported(
                call.start, call.text.upper() + " of a constant is"
            )
        return (
            when(col(columns[0]).is_null()).then(constant).otherwise(constant)
        )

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
