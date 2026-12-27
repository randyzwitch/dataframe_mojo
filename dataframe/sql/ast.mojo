# SPDX-License-Identifier: MIT
# Adapted from Quixote (https://quixote.sh), src/sql/ast.h.
# Copyright (c) 2026 Kenn Software, Inc. See THIRD_PARTY_NOTICES.md.
"""The syntax tree of a SQL query.

Expressions, tables, windows and queries live in four lists, and refer to one
another by position, with -1 for an absent part. A tree of nested structs
would have to own itself recursively; positions also let grouping sets share
their key expressions.
"""

# Expression kinds. Comments give the fields each kind uses.
comptime COLUMN = 0  # text: name; qualifier: table name or ""
comptime STAR = 1  # qualifier: table name or ""
comptime NUMBER_LITERAL = 2  # text: digits as written
comptime STRING_LITERAL = 3  # text: value
comptime BOOL_LITERAL = 4  # flag: value
comptime NULL_LITERAL = 5
comptime DATE_LITERAL = 6  # text: value
comptime TIMESTAMP_LITERAL = 7  # text: value; flag: WITH TIME ZONE
comptime INTERVAL_LITERAL = 8  # text: unit; extra: count
comptime UNARY = 9  # text: "-", "+" or "not"
comptime BINARY = 10  # text: operator
comptime IS_NULL = 11  # negated
comptime IS_BOOL = 12  # negated; flag: TRUE or FALSE
comptime BETWEEN = 13  # args: value, low, high; negated; flag: SYMMETRIC
comptime LIKE = 14  # args: value, pattern; negated; flag: ILIKE; extra: escape
comptime IN_LIST = 15  # args: value, then the list; negated
comptime IN_QUERY = 16  # args: value; query; negated
comptime COMPARE_QUERY = 17  # args: value; text: operator; query; flag: ALL
comptime EXISTS = 18  # query; negated
comptime SCALAR_QUERY = 19  # query
comptime CASE = 20
"""Args: the operand when `flag`, each WHEN and THEN, then the ELSE value."""
comptime CAST = 21
"""Args: value, then the type's arguments; text: type; flag: TRY_CAST."""
comptime CALL = 22
"""Text: function in lower case; args; flag: DISTINCT; filter; window;
extra: `ignore nulls` when the call says IGNORE NULLS."""
comptime SUBSCRIPT = 23  # args: value, index
comptime TUPLE = 24  # args: items
comptime LIST_LITERAL = 25  # args: items
comptime FLOAT_LITERAL = 26
"""Text: the value's 64 bits, read as a signed whole number. Only a parameter
makes one: digits written in a query are a NUMBER_LITERAL, and text keeps
every float exactly, NaN and the infinities included."""

# Table kinds.
comptime NAMED_TABLE = 0  # name
comptime TABLE_FUNCTION = 1  # name in lower case; args
comptime TABLE_QUERY = 2  # query
comptime TABLE_JOIN = 3  # join, left, right, on, using

# Query kinds.
comptime SELECT_QUERY = 0
comptime VALUES_QUERY = 1
comptime SET_QUERY = 2


struct SqlExpr(Copyable):
    """An expression. `start` and `end` are its bytes in the SQL text: errors
    point at them, and an unnamed output column is labelled with them."""

    var kind: Int
    var start: Int
    var end: Int
    var text: String
    var qualifier: String
    var extra: String
    var args: List[Int]
    var negated: Bool
    var flag: Bool
    var quoted: Bool
    """Whether a column name was written in double quotes."""
    var filter: Int
    var window: Int
    var query: Int
    var column: Int
    """For a column that `*` stands for, its position among the columns in
    FROM; otherwise -1."""
    var parameter: Int
    """For a literal that a parameter's value became, the parameter's number
    from 1; otherwise 0."""
    var depth: Int

    def __init__(
        out self,
        kind: Int,
        start: Int,
        end: Int,
        var text: String = "",
        var args: List[Int] = List[Int](),
        *,
        var qualifier: String = "",
        var extra: String = "",
        negated: Bool = False,
        flag: Bool = False,
        query: Int = -1,
    ):
        self.kind = kind
        self.start = start
        self.end = end
        self.text = text^
        self.qualifier = qualifier^
        self.extra = extra^
        self.args = args^
        self.negated = negated
        self.flag = flag
        self.quoted = False
        self.filter = -1
        self.window = -1
        self.query = query
        self.column = -1
        self.parameter = 0
        self.depth = 1


@fieldwise_init
struct SqlParameter(Copyable):
    """A value passed beside the query, as the literal that would write it:
    `kind` is a literal kind, and `text` and `flag` are what a node of that
    kind holds. A number's `text` has no sign; `negative` carries it, as a
    written `-5` is a minus applied to `5`."""

    var kind: Int
    var text: String
    var flag: Bool
    var negative: Bool


@fieldwise_init
struct OrderKey(Copyable):
    """One ORDER BY key. Nulls sort last in both directions unless the query
    says NULLS FIRST."""

    var expr: Int
    var descending: Bool
    var nulls_first: Bool


struct SqlWindow(Copyable):
    """An OVER clause or a named window. `base` names the window it extends.
    Frame bounds are `unbounded preceding`, `preceding`, `current row`,
    `following` or `unbounded following`; `preceding` and `following` carry
    an offset expression."""

    var start: Int
    var name: String
    var base: String
    var partition_by: List[Int]
    var order_by: List[OrderKey]
    var frame: String
    """`rows`, `range` or `groups`; empty without a frame clause."""
    var from_bound: String
    var from_offset: Int
    var to_bound: String
    var to_offset: Int

    def __init__(out self, start: Int):
        self.start = start
        self.name = ""
        self.base = ""
        self.partition_by = List[Int]()
        self.order_by = List[OrderKey]()
        self.frame = ""
        self.from_bound = ""
        self.from_offset = -1
        self.to_bound = ""
        self.to_offset = -1


struct SqlTable(Copyable):
    """A table, table function, subquery or join in FROM."""

    var kind: Int
    var start: Int
    var name: String
    var alias: String
    var column_aliases: List[String]
    var args: List[Int]
    var query: Int
    var join: String
    """`inner`, `left`, `right`, `full`, `semi`, `anti` or `cross`."""
    var left: Int
    var right: Int
    var on: Int
    var using: List[String]
    var depth: Int

    def __init__(
        out self,
        kind: Int,
        start: Int,
        var name: String = "",
        *,
        query: Int = -1,
    ):
        self.kind = kind
        self.start = start
        self.name = name^
        self.alias = ""
        self.column_aliases = List[String]()
        self.args = List[Int]()
        self.query = query
        self.join = ""
        self.left = -1
        self.right = -1
        self.on = -1
        self.using = List[String]()
        self.depth = 1


@fieldwise_init
struct SelectItem(Copyable):
    var expr: Int
    var alias: String


@fieldwise_init
struct CommonTable(Copyable):
    """One `name [(columns)] AS (query)` of a WITH clause."""

    var name: String
    var start: Int
    var column_aliases: List[String]
    var query: Int


struct SqlQuery(Copyable):
    """A query: SELECT, VALUES, or a set operation on two queries, with the
    WITH, ORDER BY, LIMIT and OFFSET clauses that surround it."""

    var kind: Int
    var start: Int
    var common_tables: List[CommonTable]
    var order_by: List[OrderKey]
    var limit: Int
    """The row limit, or -1 for none."""
    var offset: Int

    # SELECT_QUERY
    var distinct: Bool
    var distinct_on: List[Int]
    var items: List[SelectItem]
    var table: Int
    var where_: Int
    var group_by: List[List[Int]]
    """One list of keys for each grouping set. A plain GROUP BY is one set;
    without GROUP BY there are none."""
    var grouping_sets: Bool
    """Whether ROLLUP, CUBE, GROUPING SETS or () made the sets."""
    var group_by_all: Bool
    var having: Int
    var windows: List[Int]
    var qualify: Int

    # VALUES_QUERY
    var rows: List[List[Int]]

    # SET_QUERY
    var operator: String
    """`union`, `intersect` or `except`."""
    var keep_duplicates: Bool
    var left: Int
    var right: Int
    var depth: Int

    def __init__(out self, kind: Int, start: Int):
        self.kind = kind
        self.start = start
        self.common_tables = List[CommonTable]()
        self.order_by = List[OrderKey]()
        self.limit = -1
        self.offset = 0
        self.distinct = False
        self.distinct_on = List[Int]()
        self.items = List[SelectItem]()
        self.table = -1
        self.where_ = -1
        self.group_by = List[List[Int]]()
        self.grouping_sets = False
        self.group_by_all = False
        self.having = -1
        self.windows = List[Int]()
        self.qualify = -1
        self.rows = List[List[Int]]()
        self.operator = ""
        self.keep_duplicates = False
        self.left = -1
        self.right = -1
        self.depth = 1


struct SqlTree(Copyable):
    """A parsed query and the text it came from. `root` is the outermost
    query's position in `queries`."""

    var sql: String
    var exprs: List[SqlExpr]
    var tables: List[SqlTable]
    var windows: List[SqlWindow]
    var queries: List[SqlQuery]
    var root: Int

    def __init__(out self, var sql: String):
        self.sql = sql^
        self.exprs = List[SqlExpr]()
        self.tables = List[SqlTable]()
        self.windows = List[SqlWindow]()
        self.queries = List[SqlQuery]()
        self.root = -1

    def source(self, expr: Int) -> String:
        """The expression as the query wrote it."""
        ref node = self.exprs[expr]
        return String(self.sql[byte = node.start : node.end])
