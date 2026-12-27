# SPDX-License-Identifier: MIT
# Ported from Quixote (https://quixote.sh), src/sql/parser.cc.
# Copyright (c) 2026 Kenn Software, Inc. See THIRD_PARTY_NOTICES.md.
"""Parse a SQL query into a SqlTree.

A recursive descent parser: each method reads one grammar rule and returns
the position of what it added to the tree. Operators bind, from loosest to
tightest: OR, AND, NOT, comparisons, pattern matches, `||`, `+ -`, `* / // %`,
unary minus, then `::` and `[]`.
"""
from dataframe.sql.ast import (
    BETWEEN,
    BINARY,
    BOOL_LITERAL,
    CALL,
    CASE,
    CAST,
    COLUMN,
    COMPARE_QUERY,
    CommonTable,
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
    SET_QUERY,
    STAR,
    STRING_LITERAL,
    SUBSCRIPT,
    SelectItem,
    SqlExpr,
    SqlParameter,
    SqlQuery,
    SqlTable,
    SqlTree,
    SqlWindow,
    TABLE_FUNCTION,
    TABLE_JOIN,
    TABLE_QUERY,
    TIMESTAMP_LITERAL,
    TUPLE,
    UNARY,
    VALUES_QUERY,
)
from dataframe.sql.tokens import (
    END,
    NUMBER,
    PARAMETER,
    QUOTED,
    SYMBOL,
    TEXT,
    Token,
    WORD,
    sql_error,
    tokenize,
)

comptime _MAX_NESTING = 128
"""Deepest nesting of parentheses, subqueries and prefix operators. Reading
one level takes several calls, so this bounds the stack the parser uses."""
comptime _MAX_DEPTH = 1000
"""Tallest expression, join or set operation. `a OR b OR ...` nests once per
operator, and later passes walk the tree recursively."""
comptime _MAX_GROUPING_SETS = 1024

comptime _RESERVED = (
    " all and any as asc between by case cast cross desc distinct else end"
    " except exists fetch for from full group having in inner intersect into"
    " is join left like limit natural not null offset on or order qualify"
    " right select some then union using values when where window with "
)
"""Words that cannot name a table or a column unless they are quoted."""

comptime _NOT_AN_ALIAS = " anti asc asof desc escape filter format nulls over semi set "
"""Words that continue a clause, so a bare one never starts an alias."""


def _values(count: Int) -> String:
    if count == 1:
        return "1 value was"
    if count == 0:
        return "no values were"
    return String(count) + " values were"


def _listed(words: String, word: String) -> Bool:
    return word.byte_length() > 0 and (" " + word + " ") in words


def parse_query(
    sql: String, var parameters: List[SqlParameter] = List[SqlParameter]()
) raises -> SqlTree:
    """Parse one query. Errors name the line and column they refer to.

    Each `?` or `$1` in the text becomes the literal its value in
    `parameters` would be written as, so the tree is the one the query with
    its values written out has. A value is never read as SQL text: it cannot
    close a string or add a clause.
    """
    var parser = _Parser(sql, parameters^)
    return parser^.finish()


struct _Parser(Movable):
    var tree: SqlTree
    var tokens: List[Token]
    var parameters: List[SqlParameter]
    var at: Int
    var nesting: Int

    def __init__(
        out self, sql: String, var parameters: List[SqlParameter]
    ) raises:
        self.tokens = tokenize(sql)
        self.tree = SqlTree(sql)
        self.parameters = parameters^
        self.at = 0
        self.nesting = 0
        self.check_parameters()

    def check_parameters(self) raises:
        """Every parameter has a value and every value has a parameter. A
        value nothing reads is more likely a mistake in the query than
        something to ignore, so it is an error too."""
        var given = len(self.parameters)
        var read = List[Bool](length=given, fill=False)
        var first = -1
        var numbered = False
        var count = 0
        for token in self.tokens:
            if token.kind != PARAMETER:
                continue
            if first < 0:
                first = token.start
                numbered = self.tree.sql.as_bytes()[first] == UInt8(ord("$"))
            var number = Int(token.text)
            count = max(count, number)
            if number > given:
                raise self.error_at(
                    token.start,
                    "parameter "
                    + token.text
                    + " has no value: "
                    + _values(given)
                    + " passed to sql()",
                )
            read[number - 1] = True
        for i in range(given):
            if read[i]:
                continue
            if numbered:
                raise self.error_at(
                    first,
                    "value "
                    + String(i + 1)
                    + " is not used: the query has no $"
                    + String(i + 1),
                )
            var has = String("no parameters")
            if count > 0:
                has = String(count) + " parameter" + ("" if count == 1 else "s")
            raise self.error_at(
                max(first, 0),
                _values(given) + " passed to sql(), but the query has " + has,
            )

    def finish(deinit self) raises -> SqlTree:
        while self.take_symbol(";"):
            pass
        if self.kind() == END:
            raise self.error("the query is empty")
        if self.kind() == WORD and not self.at_query():
            raise self.error(
                "only queries (SELECT, WITH, VALUES) are supported, got "
                + self.describe()
            )
        self.tree.root = self.query()
        while self.take_symbol(";"):
            pass
        if self.kind() != END:
            raise self.error("unexpected " + self.describe())
        return self.tree^

    # Tokens ---------------------------------------------------------------

    def kind(self, ahead: Int = 0) -> Int:
        return self.tokens[min(self.at + ahead, len(self.tokens) - 1)].kind

    def start(self) -> Int:
        return self.tokens[self.at].start

    def last_end(self) -> Int:
        """The end of the token read most recently."""
        return self.tokens[max(self.at - 1, 0)].end

    def advance(mut self):
        if self.at + 1 < len(self.tokens):
            self.at += 1

    def take_text(mut self) -> String:
        var text = self.tokens[self.at].text.copy()
        self.advance()
        return text^

    def at_symbol(self, symbol: String, ahead: Int = 0) -> Bool:
        ref token = self.tokens[min(self.at + ahead, len(self.tokens) - 1)]
        return token.kind == SYMBOL and token.text == symbol

    def at_word(self, word: String, ahead: Int = 0) -> Bool:
        ref token = self.tokens[min(self.at + ahead, len(self.tokens) - 1)]
        return token.kind == WORD and token.word == word

    def take_symbol(mut self, symbol: String) -> Bool:
        if not self.at_symbol(symbol):
            return False
        self.advance()
        return True

    def take_word(mut self, word: String) -> Bool:
        if not self.at_word(word):
            return False
        self.advance()
        return True

    def expect_symbol(mut self, symbol: String) raises:
        if not self.take_symbol(symbol):
            raise self.error(
                "expected '" + symbol + "', got " + self.describe()
            )

    def expect_word(mut self, word: String) raises:
        if not self.take_word(word):
            raise self.error(
                "expected " + word.upper() + ", got " + self.describe()
            )

    def describe(self) -> String:
        ref token = self.tokens[self.at]
        if token.kind == END:
            return "the end of the query"
        if token.kind == TEXT:
            return "the string '" + token.text + "'"
        if token.kind == PARAMETER:
            return "a parameter"
        return "'" + token.text + "'"

    def error(self, message: String) -> Error:
        return sql_error(self.tree.sql, self.start(), message)

    def error_at(self, at: Int, message: String) -> Error:
        return sql_error(self.tree.sql, at, message)

    def enter(mut self) raises:
        self.nesting += 1
        if self.nesting > _MAX_NESTING:
            raise self.error("the query is nested too deeply")

    def leave(mut self):
        self.nesting -= 1

    # Names ----------------------------------------------------------------

    def at_name(self) -> Bool:
        ref token = self.tokens[self.at]
        return token.kind == QUOTED or (
            token.kind == WORD and not _listed(_RESERVED, token.word)
        )

    def name(mut self, what: String) raises -> String:
        """An unreserved or quoted name."""
        if self.at_name():
            return self.take_text()
        if self.kind() == WORD:
            raise self.error(
                "expected "
                + what
                + ", got the keyword "
                + self.describe()
                + "; put it in double quotes to use it as a name"
            )
        raise self.error("expected " + what + ", got " + self.describe())

    def optional_alias(mut self) raises -> String:
        """A name after AS, where every word is allowed, or a bare one."""
        if self.take_word("as"):
            if self.kind() == WORD:
                return self.take_text()
            return self.name("an alias after AS")
        ref token = self.tokens[self.at]
        if self.at_name() and not _listed(_NOT_AN_ALIAS, token.word):
            return self.take_text()
        return ""

    def name_list(mut self) raises -> List[String]:
        var names = List[String]()
        self.expect_symbol("(")
        while True:
            names.append(self.name("a column name"))
            if not self.take_symbol(","):
                break
        self.expect_symbol(")")
        return names^

    # Nodes ----------------------------------------------------------------

    def add(mut self, var node: SqlExpr) raises -> Int:
        var below = 0
        for arg in node.args:
            below = max(below, self.tree.exprs[arg].depth)
        if node.filter >= 0:
            below = max(below, self.tree.exprs[node.filter].depth)
        node.depth = below + 1
        if node.depth > _MAX_DEPTH:
            raise self.error_at(
                node.start,
                "this expression chains more than "
                + String(_MAX_DEPTH)
                + " operators",
            )
        self.tree.exprs.append(node^)
        return len(self.tree.exprs) - 1

    def add_over(
        mut self,
        kind: Int,
        text: String,
        var args: List[Int],
        *,
        negated: Bool = False,
        flag: Bool = False,
        extra: String = "",
        query: Int = -1,
    ) raises -> Int:
        """A node whose text runs from its first argument to the last token
        read."""
        var start = self.tree.exprs[args[0]].start
        return self.add(
            SqlExpr(
                kind,
                start,
                self.last_end(),
                text,
                args^,
                negated=negated,
                flag=flag,
                extra=extra,
                query=query,
            )
        )

    def expr_items(mut self, close: String) raises -> List[Int]:
        """Comma-separated expressions, possibly none, before `close`."""
        var items = List[Int]()
        if not self.at_symbol(close):
            while True:
                items.append(self.expr())
                if not self.take_symbol(","):
                    break
        return items^

    def expr_list(mut self, close: String) raises -> List[Int]:
        """Comma-separated expressions, possibly none, up to `close`."""
        var items = self.expr_items(close)
        if self.at_word("order"):
            raise self.error("ORDER BY inside a function is not supported")
        self.expect_symbol(close)
        return items^

    # Queries --------------------------------------------------------------

    def at_query(self, ahead: Int = 0) -> Bool:
        return (
            self.at_word("select", ahead)
            or self.at_word("with", ahead)
            or self.at_word("values", ahead)
        )

    def query(mut self) raises -> Int:
        """WITH, then SELECTs joined by set operations, then ORDER BY and
        LIMIT, which apply to the combined rows."""
        self.enter()
        var start = self.start()
        var common = List[CommonTable]()
        if self.take_word("with"):
            if self.at_word("recursive"):
                raise self.error("WITH RECURSIVE is not supported")
            while True:
                var at = self.start()
                var name = self.name("a name for this WITH query")
                var columns = List[String]()
                if self.at_symbol("("):
                    columns = self.name_list()
                self.expect_word("as")
                if self.take_word("not"):
                    self.expect_word("materialized")
                else:
                    _ = self.take_word("materialized")
                self.expect_symbol("(")
                var inner = self.query()
                self.expect_symbol(")")
                common.append(CommonTable(name^, at, columns^, inner))
                if not self.take_symbol(","):
                    break
        var out = self.set_operations()
        ref node = self.tree.queries[out]
        var ordered = len(node.order_by) > 0 or node.limit >= 0
        ordered = ordered or node.offset > 0
        var tail = (
            self.at_word("order")
            or self.at_word("limit")
            or self.at_word("offset")
            or self.at_word("fetch")
        )
        if (tail and ordered) or (
            len(common) > 0 and len(node.common_tables) > 0
        ):
            # `(SELECT ... LIMIT 5) ORDER BY x` sorts the limited rows, so the
            # parenthesized query becomes a table of its own.
            out = self.select_all_from(out, start)
        if len(common) > 0:
            self.tree.queries[out].common_tables = common^
        self.order_and_limit(out)
        self.leave()
        return out

    def select_all_from(mut self, query: Int, start: Int) raises -> Int:
        """SELECT * FROM (query)."""
        self.tree.tables.append(SqlTable(TABLE_QUERY, start, query=query))
        var outer = SqlQuery(SELECT_QUERY, start)
        outer.table = len(self.tree.tables) - 1
        var star = self.add(SqlExpr(STAR, start, self.last_end()))
        outer.items.append(SelectItem(star, ""))
        self.tree.queries.append(outer^)
        return len(self.tree.queries) - 1

    def set_operations(mut self) raises -> Int:
        """UNION and EXCEPT, left to right; INTERSECT binds tighter."""
        var left = self.intersections()
        while self.at_word("union") or self.at_word("except"):
            var operator = self.take_text().lower()
            var keep = self.keeps_duplicates()
            left = self.combine(left, operator, keep, self.intersections())
        return left

    def intersections(mut self) raises -> Int:
        var left = self.query_term()
        while self.take_word("intersect"):
            var keep = self.keeps_duplicates()
            left = self.combine(left, "intersect", keep, self.query_term())
        return left

    def keeps_duplicates(mut self) raises -> Bool:
        if self.take_word("all"):
            return True
        _ = self.take_word("distinct")
        if self.at_word("by"):
            raise self.error("set operations BY NAME are not supported")
        return False

    def combine(
        mut self, left: Int, operator: String, keep: Bool, right: Int
    ) raises -> Int:
        ref first = self.tree.queries[left]
        var node = SqlQuery(SET_QUERY, first.start)
        node.operator = operator
        node.keep_duplicates = keep
        node.left = left
        node.right = right
        node.depth = 1 + max(first.depth, self.tree.queries[right].depth)
        if node.depth > _MAX_DEPTH:
            raise self.error("this query combines too many others")
        self.tree.queries.append(node^)
        return len(self.tree.queries) - 1

    def query_term(mut self) raises -> Int:
        if self.take_symbol("("):
            var inner = self.query()
            self.expect_symbol(")")
            return inner
        if self.at_word("values"):
            return self.values()
        return self.select()

    def values(mut self) raises -> Int:
        var node = SqlQuery(VALUES_QUERY, self.start())
        self.expect_word("values")
        while True:
            var at = self.start()
            self.expect_symbol("(")
            var row = self.expr_list(")")
            if len(row) == 0:
                raise self.error_at(at, "a VALUES row cannot be empty")
            if len(node.rows) > 0 and len(row) != len(node.rows[0]):
                raise self.error_at(
                    at,
                    "this VALUES row has "
                    + String(len(row))
                    + " values; the first has "
                    + String(len(node.rows[0])),
                )
            node.rows.append(row^)
            if not self.take_symbol(","):
                break
        self.tree.queries.append(node^)
        return len(self.tree.queries) - 1

    def select(mut self) raises -> Int:
        var node = SqlQuery(SELECT_QUERY, self.start())
        self.expect_word("select")
        if self.take_word("distinct"):
            node.distinct = True
            if self.take_word("on"):
                self.expect_symbol("(")
                node.distinct_on = self.expr_list(")")
        else:
            _ = self.take_word("all")
        while True:
            var expr = self.expr()
            node.items.append(SelectItem(expr, self.optional_alias()))
            if not self.take_symbol(","):
                break
        if self.take_word("from"):
            node.table = self.from_clause()
        if self.take_word("where"):
            node.where_ = self.expr()
        if self.take_word("group"):
            self.expect_word("by")
            self.group_by(node)
        if self.take_word("having"):
            node.having = self.expr()
        if self.take_word("window"):
            while True:
                var name = self.name("a window name")
                self.expect_word("as")
                var window = self.window_spec()
                self.tree.windows[window].name = name
                node.windows.append(window)
                if not self.take_symbol(","):
                    break
        if self.take_word("qualify"):
            node.qualify = self.expr()
        self.tree.queries.append(node^)
        return len(self.tree.queries) - 1

    def group_by(mut self, mut node: SqlQuery) raises:
        if self.take_word("all"):
            node.group_by_all = True
            return
        # Each comma-separated element gives one or more grouping sets, and
        # the clause groups by every combination of them.
        var sets: List[List[Int]] = [List[Int]()]
        while True:
            var at = self.start()
            var element = self.grouping_element(node.grouping_sets)
            if len(sets) * len(element) > _MAX_GROUPING_SETS:
                raise self.too_many_sets(at)
            var combined = List[List[Int]]()
            for before in sets:
                for added in element:
                    var keys = before.copy()
                    for key in added:
                        keys.append(key)
                    combined.append(keys^)
            sets = combined^
            if not self.take_symbol(","):
                break
        node.group_by = sets^

    def too_many_sets(self, at: Int) -> Error:
        return self.error_at(
            at,
            "GROUP BY makes more than "
            + String(_MAX_GROUPING_SETS)
            + " grouping sets",
        )

    def grouping_element(
        mut self, mut grouping_sets: Bool
    ) raises -> List[List[Int]]:
        var at = self.start()
        var out = List[List[Int]]()
        var rollup = self.at_word("rollup")
        if (rollup or self.at_word("cube")) and self.at_symbol("(", 1):
            grouping_sets = True
            self.advance()
            self.advance()
            var parts = List[List[Int]]()
            while True:
                parts.append(self.grouping_keys())
                if not self.take_symbol(","):
                    break
            self.expect_symbol(")")
            if rollup:
                for count in range(len(parts), -1, -1):
                    var keys = List[Int]()
                    for i in range(count):
                        for key in parts[i]:
                            keys.append(key)
                    out.append(keys^)
                return out^
            if len(parts) > 10:
                raise self.too_many_sets(at)
            for mask in range((1 << len(parts)) - 1, -1, -1):
                var keys = List[Int]()
                for i in range(len(parts)):
                    if mask & (1 << (len(parts) - 1 - i)):
                        for key in parts[i]:
                            keys.append(key)
                out.append(keys^)
            return out^
        if (
            self.at_word("grouping")
            and self.at_word("sets", 1)
            and self.at_symbol("(", 2)
        ):
            self.enter()
            grouping_sets = True
            for _ in range(3):
                self.advance()
            while True:
                if (
                    self.at_word("rollup")
                    or self.at_word("cube")
                    or self.at_word("grouping")
                ):
                    for keys in self.grouping_element(grouping_sets):
                        out.append(keys.copy())
                else:
                    out.append(self.grouping_keys())
                if len(out) > _MAX_GROUPING_SETS:
                    raise self.too_many_sets(at)
                if not self.take_symbol(","):
                    break
            self.expect_symbol(")")
            self.leave()
            return out^
        if self.at_symbol("(") and self.at_symbol(")", 1):
            grouping_sets = True
            self.advance()
            self.advance()
            out.append(List[Int]())
            return out^
        out.append(self.grouping_keys())
        return out^

    def grouping_keys(mut self) raises -> List[Int]:
        """One key, or a parenthesized list that counts as one element."""
        if self.at_symbol("(") and self.at_symbol(")", 1):
            self.advance()
            self.advance()
            return List[Int]()
        var key = self.expr()
        if self.tree.exprs[key].kind == TUPLE:
            return self.tree.exprs[key].args.copy()
        return [key]

    def order_keys(mut self) raises -> List[OrderKey]:
        var keys = List[OrderKey]()
        while True:
            var expr = self.expr()
            var descending = self.take_word("desc")
            if not descending:
                _ = self.take_word("asc")
            var nulls_first = False
            if self.take_word("nulls"):
                nulls_first = self.take_word("first")
                if not nulls_first:
                    if not self.at_word("last"):
                        raise self.error(
                            "expected FIRST or LAST after NULLS, got "
                            + self.describe()
                        )
                    self.advance()
            keys.append(OrderKey(expr, descending, nulls_first))
            if not self.take_symbol(","):
                return keys^

    def order_and_limit(mut self, query: Int) raises:
        if self.take_word("order"):
            self.expect_word("by")
            if self.at_word("all"):
                raise self.error("ORDER BY ALL is not supported")
            var keys = self.order_keys()
            self.tree.queries[query].order_by = keys^
        var limited = False
        var skipped = False
        while True:
            if not limited and self.take_word("limit"):
                limited = True
                if not self.take_word("all"):
                    var count = self.row_count("LIMIT")
                    self.tree.queries[query].limit = count
            elif not skipped and self.take_word("offset"):
                skipped = True
                var count = self.row_count("OFFSET")
                self.tree.queries[query].offset = count
                if not self.take_word("rows"):
                    _ = self.take_word("row")
            elif not limited and self.take_word("fetch"):
                limited = True
                if not self.take_word("first"):
                    self.expect_word("next")
                var count = self.row_count("FETCH")
                self.tree.queries[query].limit = count
                if not self.take_word("rows"):
                    self.expect_word("row")
                self.expect_word("only")
            else:
                return

    def row_count(mut self, clause: String) raises -> Int:
        if self.kind() == PARAMETER:
            var value = self.parameters[
                Int(self.tokens[self.at].text) - 1
            ].copy()
            if (
                value.kind == NUMBER_LITERAL
                and not value.negative
                and value.text.byte_length() <= 18
            ):
                try:
                    var count = Int(value.text)
                    self.advance()
                    return count
                except:
                    pass
            raise self.error(
                clause
                + " takes a whole number of rows, and this parameter's value"
                + " is not one"
            )
        var digits = self.tokens[self.at].text.copy()
        if self.kind() == NUMBER and digits.byte_length() <= 18:
            try:
                var count = Int(digits)
                self.advance()
                return count
            except:
                pass
        raise self.error(
            clause + " takes a whole number of rows, got " + self.describe()
        )

    # Tables ---------------------------------------------------------------

    def from_clause(mut self) raises -> Int:
        """Tables separated by commas, which are cross joins. An explicit JOIN
        binds tighter than a comma."""
        var left = self.joined_table()
        while True:
            var at = self.start()
            if not self.take_symbol(","):
                return left
            left = self.join(left, "cross", self.joined_table(), at)

    def join(
        mut self, left: Int, kind: String, right: Int, at: Int
    ) raises -> Int:
        var node = SqlTable(TABLE_JOIN, at)
        node.join = kind
        node.left = left
        node.right = right
        node.depth = 1 + max(
            self.tree.tables[left].depth, self.tree.tables[right].depth
        )
        if node.depth > _MAX_DEPTH:
            raise self.error_at(at, "this query joins too many tables")
        self.tree.tables.append(node^)
        return len(self.tree.tables) - 1

    def joined_table(mut self) raises -> Int:
        var left = self.table()
        while True:
            var at = self.start()
            var kind = self.join_kind()
            if kind == "":
                return left
            left = self.join(left, kind, self.table(), at)
            if kind == "cross":
                continue
            if self.take_word("on"):
                var condition = self.expr()
                self.tree.tables[left].on = condition
            elif self.take_word("using"):
                var columns = self.name_list()
                self.tree.tables[left].using = columns^
            else:
                raise self.error(
                    "expected ON or USING after this join, got "
                    + self.describe()
                )

    def join_kind(mut self) raises -> String:
        """Read the join keywords; an empty string if there is no join here."""
        if self.take_word("join"):
            return "inner"
        if self.at_word("natural") or self.at_word("asof"):
            if self.at_word("join", 1):
                raise self.error(
                    self.tokens[self.at].text.upper() + " JOIN is not supported"
                )
            return ""
        for kind in ["inner", "cross", "left", "right", "full", "semi", "anti"]:
            if not self.take_word(String(kind)):
                continue
            var out = String(kind)
            if self.at_word("semi") or self.at_word("anti"):
                if out == "right":
                    raise self.error(
                        "RIGHT SEMI and RIGHT ANTI joins are not supported;"
                        " swap the tables"
                    )
                if out == "left":
                    out = self.take_text().lower()
            elif out == "left" or out == "right" or out == "full":
                _ = self.take_word("outer")
            self.expect_word("join")
            return out^
        return ""

    def table(mut self) raises -> Int:
        self.enter()
        var at = self.start()
        var node: SqlTable
        if self.at_symbol("("):
            var ahead = 1
            while self.at_symbol("(", ahead):
                ahead += 1
            self.advance()
            if not self.at_query(ahead - 1):
                # A join in parentheses.
                var inner = self.from_clause()
                self.expect_symbol(")")
                self.leave()
                return inner
            node = SqlTable(TABLE_QUERY, at, query=self.query())
            self.expect_symbol(")")
        elif self.kind() == TEXT:
            # FROM 'file.parquet'
            var value = self.add(
                SqlExpr(
                    STRING_LITERAL,
                    at,
                    self.tokens[self.at].end,
                    self.tokens[self.at].text,
                )
            )
            self.advance()
            node = SqlTable(TABLE_FUNCTION, at, "read_file")
            node.args.append(value)
        else:
            var name = self.name("a table")
            if self.at_symbol("."):
                raise self.error_at(
                    at, "schema names are not supported; name the table alone"
                )
            if self.take_symbol("("):
                node = SqlTable(TABLE_FUNCTION, at, name.lower())
                node.args = self.expr_list(")")
            else:
                node = SqlTable(NAMED_TABLE, at, name^)
        node.alias = self.optional_alias()
        if node.alias != "" and self.at_symbol("("):
            node.column_aliases = self.name_list()
        self.leave()
        self.tree.tables.append(node^)
        return len(self.tree.tables) - 1

    # Expressions ----------------------------------------------------------

    def expr(mut self) raises -> Int:
        var left = self.conjunction()
        while self.take_word("or"):
            var right = self.conjunction()
            left = self.add_over(BINARY, "or", [left, right])
        return left

    def conjunction(mut self) raises -> Int:
        var left = self.negation()
        while self.take_word("and"):
            var right = self.negation()
            left = self.add_over(BINARY, "and", [left, right])
        return left

    def negation(mut self) raises -> Int:
        var start = self.start()
        if not self.take_word("not"):
            return self.comparison()
        self.enter()
        var value = self.negation()
        self.leave()
        return self.add(SqlExpr(UNARY, start, self.last_end(), "not", [value]))

    def comparison(mut self) raises -> Int:
        var left = self.pattern()
        while True:
            if self.take_word("is"):
                left = self.is_test(left)
                continue
            var negated = self.at_word("not") and (
                self.at_word("in", 1)
                or self.at_word("between", 1)
                or self.at_word("like", 1)
                or self.at_word("ilike", 1)
            )
            if negated:
                self.advance()
            if self.take_word("between"):
                var symmetric = self.take_word("symmetric")
                var low = self.pattern()
                self.expect_word("and")
                var high = self.pattern()
                left = self.add_over(
                    BETWEEN,
                    "",
                    [left, low, high],
                    negated=negated,
                    flag=symmetric,
                )
            elif self.at_word("like") or self.at_word("ilike"):
                var ignore_case = self.take_text().lower() == "ilike"
                var pattern = self.pattern()
                var escape = String("")
                if self.take_word("escape"):
                    if (
                        self.kind() != TEXT
                        or self.tokens[self.at].text.count_codepoints() != 1
                    ):
                        raise self.error(
                            "ESCAPE takes a string of one character, got "
                            + self.describe()
                        )
                    escape = self.take_text()
                left = self.add_over(
                    LIKE,
                    "",
                    [left, pattern],
                    negated=negated,
                    flag=ignore_case,
                    extra=escape,
                )
            elif self.take_word("in"):
                self.expect_symbol("(")
                if self.at_subquery():
                    var query = self.query()
                    self.expect_symbol(")")
                    left = self.add_over(
                        IN_QUERY, "", [left], negated=negated, query=query
                    )
                else:
                    var args: List[Int] = [left]
                    var at = self.start()
                    for item in self.expr_list(")"):
                        args.append(item)
                    if len(args) == 1:
                        raise self.error_at(at, "IN needs at least one value")
                    left = self.add_over(IN_LIST, "", args^, negated=negated)
            elif self.at_comparison():
                left = self.compare(left)
            else:
                return left

    def is_test(mut self, value: Int) raises -> Int:
        """The rest of IS [NOT] NULL, TRUE, FALSE or DISTINCT FROM."""
        var negated = self.take_word("not")
        if self.take_word("null"):
            return self.add_over(IS_NULL, "", [value], negated=negated)
        if self.at_word("true") or self.at_word("false"):
            var expected = self.take_text().lower() == "true"
            return self.add_over(
                IS_BOOL, "", [value], negated=negated, flag=expected
            )
        if self.take_word("distinct"):
            self.expect_word("from")
            var other = self.pattern()
            return self.add_over(
                BINARY,
                "is not distinct from" if negated else "is distinct from",
                [value, other],
            )
        raise self.error(
            "expected NULL, TRUE, FALSE or DISTINCT FROM after IS, got "
            + self.describe()
        )

    def at_comparison(self) -> Bool:
        for symbol in ["=", "!=", "<>", "<", "<=", ">", ">="]:
            if self.at_symbol(String(symbol)):
                return True
        return False

    def compare(mut self, left: Int) raises -> Int:
        var operator = self.take_text()
        if operator == "<>":
            operator = "!="
        var every = self.at_word("all")
        if (
            every or self.at_word("any") or self.at_word("some")
        ) and self.at_symbol("(", 1):
            self.advance()
            self.advance()
            if not self.at_subquery():
                raise self.error("ANY, SOME and ALL take a subquery")
            var query = self.query()
            self.expect_symbol(")")
            return self.add_over(
                COMPARE_QUERY, operator, [left], flag=every, query=query
            )
        var right = self.pattern()
        return self.add_over(BINARY, operator, [left, right])

    def pattern(mut self) raises -> Int:
        """SIMILAR TO, and the regular expression operators `~ !~ ~* !~*`."""
        var left = self.concatenation()
        while True:
            var negated = self.at_word("not") and self.at_word("similar", 1)
            if self.at_word("similar", Int(negated)) and self.at_word(
                "to", 1 + Int(negated)
            ):
                for _ in range(2 + Int(negated)):
                    self.advance()
                var right = self.concatenation()
                if self.at_word("escape"):
                    raise self.error("ESCAPE is not supported with SIMILAR TO")
                left = self.add_over(
                    BINARY,
                    "not similar to" if negated else "similar to",
                    [left, right],
                )
            elif (
                self.at_symbol("~")
                or self.at_symbol("!~")
                or self.at_symbol("~*")
                or self.at_symbol("!~*")
            ):
                var operator = self.take_text()
                var right = self.concatenation()
                left = self.add_over(BINARY, operator, [left, right])
            else:
                return left

    def concatenation(mut self) raises -> Int:
        var left = self.sum()
        while self.take_symbol("||"):
            var right = self.sum()
            left = self.add_over(BINARY, "||", [left, right])
        return left

    def sum(mut self) raises -> Int:
        var left = self.product()
        while self.at_symbol("+") or self.at_symbol("-"):
            var operator = self.take_text()
            var right = self.product()
            left = self.add_over(BINARY, operator, [left, right])
        return left

    def product(mut self) raises -> Int:
        var left = self.signed()
        while (
            self.at_symbol("*")
            or self.at_symbol("/")
            or self.at_symbol("//")
            or self.at_symbol("%")
        ):
            var operator = self.take_text()
            var right = self.signed()
            left = self.add_over(BINARY, operator, [left, right])
        return left

    def signed(mut self) raises -> Int:
        var start = self.start()
        var minus = self.at_symbol("-")
        if not minus and not self.at_symbol("+"):
            return self.postfix()
        self.advance()
        self.enter()
        var value = self.signed()
        self.leave()
        return self.add(
            SqlExpr(
                UNARY, start, self.last_end(), "-" if minus else "+", [value]
            )
        )

    def postfix(mut self) raises -> Int:
        var value = self.primary()
        while True:
            if self.take_symbol("::"):
                value = self.cast_to(value, self.tree.exprs[value].start)
            elif self.take_symbol("["):
                var index = self.expr()
                self.expect_symbol("]")
                value = self.add_over(SUBSCRIPT, "", [value, index])
            else:
                return value

    def cast_to(
        mut self, value: Int, start: Int, *, attempt: Bool = False
    ) raises -> Int:
        """Read a type name with its arguments, as DECIMAL(10, 2)."""
        var name = self.name("a type").lower()
        if name == "double":
            _ = self.take_word("precision")
        elif name == "character":
            _ = self.take_word("varying")
        var args: List[Int] = [value]
        if self.take_symbol("("):
            for arg in self.expr_list(")"):
                args.append(arg)
        if name == "timestamp" or name == "time":
            if self.zone_suffix():
                name += "tz"
        if self.at_symbol("[") and self.at_symbol("]", 1):
            raise self.error("list types are not supported in a cast")
        return self.add(
            SqlExpr(CAST, start, self.last_end(), name^, args^, flag=attempt)
        )

    def zone_suffix(mut self) raises -> Bool:
        """Read WITH or WITHOUT TIME ZONE; whether it was WITH."""
        if not self.at_word("time", 1) or not (
            self.at_word("with") or self.at_word("without")
        ):
            return False
        var zoned = self.take_text().lower() == "with"
        self.expect_word("time")
        self.expect_word("zone")
        return zoned

    def at_subquery(self) -> Bool:
        """After an opening parenthesis: whether a query follows, rather than
        an expression that only begins with one, as in `((SELECT 1) + 2)`."""
        if self.at_query():
            return True
        var opened = 0
        while self.at_symbol("(", opened):
            opened += 1
        if opened == 0 or not self.at_query(opened):
            return False
        # Find where the parentheses before SELECT close. Inside a query, each
        # is followed by another closing one or by the next clause.
        var depth = opened
        var ahead = opened
        while self.at + ahead < len(self.tokens):
            if self.at_symbol("(", ahead):
                depth += 1
            elif self.at_symbol(")", ahead):
                depth -= 1
                if depth < opened:
                    opened = depth
                    var next = ahead + 1
                    if not (
                        self.at_symbol(")", next)
                        or self.at_word("union", next)
                        or self.at_word("except", next)
                        or self.at_word("intersect", next)
                        or self.at_word("order", next)
                        or self.at_word("limit", next)
                        or self.at_word("offset", next)
                        or self.at_word("fetch", next)
                    ):
                        return False
                    if opened == 0:
                        return True
            ahead += 1
        return False

    def literal(
        mut self, kind: Int, start: Int, flag: Bool = False
    ) raises -> Int:
        var end = self.tokens[self.at].end
        return self.add(SqlExpr(kind, start, end, self.take_text(), flag=flag))

    def parameter(mut self) raises -> Int:
        """The literal the parameter at this token stands for. Its place in
        the text is the parameter's, so an error about the value points at
        the `?`."""
        var start = self.start()
        var end = self.tokens[self.at].end
        var number = Int(self.tokens[self.at].text)
        self.advance()
        var value = self.parameters[number - 1].copy()
        var node = SqlExpr(
            value.kind, start, end, value.text.copy(), flag=value.flag
        )
        node.parameter = number
        var out = self.add(node^)
        if value.negative:
            var minus = SqlExpr(UNARY, start, end, "-", [out])
            minus.parameter = number
            out = self.add(minus^)
        return out

    def primary(mut self) raises -> Int:
        self.enter()
        var out = self.unguarded_primary()
        self.leave()
        return out

    def unguarded_primary(mut self) raises -> Int:
        var start = self.start()
        var kind = self.kind()
        if kind == NUMBER:
            return self.literal(NUMBER_LITERAL, start)
        if kind == TEXT:
            return self.literal(STRING_LITERAL, start)
        if kind == PARAMETER:
            return self.parameter()
        if self.take_symbol("("):
            return self.parenthesized(start)
        if self.take_symbol("["):
            var items = self.expr_list("]")
            return self.add(
                SqlExpr(LIST_LITERAL, start, self.last_end(), "", items^)
            )
        if self.at_symbol("*"):
            self.advance()
            return self.add(SqlExpr(STAR, start, self.last_end()))
        if kind == QUOTED:
            return self.column(start)
        if kind != WORD:
            raise self.error("expected an expression, got " + self.describe())
        if self.take_word("null"):
            return self.add(SqlExpr(NULL_LITERAL, start, self.last_end()))
        if self.at_word("true") or self.at_word("false"):
            return self.literal(BOOL_LITERAL, start, self.at_word("true"))
        if self.take_word("case"):
            return self.case_expr(start)
        if self.at_word("exists") and self.at_symbol("(", 1):
            self.advance()
            self.advance()
            var query = self.query()
            self.expect_symbol(")")
            return self.add(
                SqlExpr(EXISTS, start, self.last_end(), query=query)
            )
        var attempt = self.at_word("try_cast")
        if (attempt or self.at_word("cast")) and self.at_symbol("(", 1):
            self.advance()
            self.advance()
            var value = self.expr()
            self.expect_word("as")
            var cast = self.cast_to(value, start, attempt=attempt)
            self.expect_symbol(")")
            self.tree.exprs[cast].end = self.last_end()
            return cast
        if self.at_word("extract") and self.at_symbol("(", 1):
            # EXTRACT(minute FROM t) is minute(t).
            self.advance()
            self.advance()
            var field = self.take_text().lower()
            self.expect_word("from")
            var value = self.expr()
            self.expect_symbol(")")
            return self.add(
                SqlExpr(CALL, start, self.last_end(), field^, [value])
            )
        if self.at_word("interval") and self.kind(1) == PARAMETER:
            self.advance()
            raise self.error(
                "a parameter as an INTERVAL's count is not supported yet;"
                " add the parameter as a number of days, or pass the date"
            )
        if self.at_word("interval") and not self.ends_operand(1):
            self.advance()
            return self.interval(start)
        if self.kind(1) == TEXT:
            if self.take_word("date"):
                return self.literal(DATE_LITERAL, start)
            if self.take_word("timestamp"):
                return self.literal(TIMESTAMP_LITERAL, start)
            if self.take_word("timestamptz"):
                return self.literal(TIMESTAMP_LITERAL, start, True)
        if (
            self.at_word("timestamp")
            and (self.at_word("with", 1) or self.at_word("without", 1))
            and self.at_word("time", 2)
            and self.at_word("zone", 3)
            and self.kind(4) == TEXT
        ):
            self.advance()
            var zoned = self.zone_suffix()
            return self.literal(TIMESTAMP_LITERAL, start, zoned)
        if self.at_symbol("(", 1) and (
            self.at_name() or self.at_word("left") or self.at_word("right")
        ):
            return self.call(start)
        return self.column(start)

    def ends_operand(self, ahead: Int) -> Bool:
        """Whether the token `ahead` cannot begin an INTERVAL's count, so the
        word before it is a column that happens to be called `interval`."""
        return not (
            self.kind(ahead) == TEXT
            or self.kind(ahead) == NUMBER
            or (self.at_symbol("-", ahead) and self.kind(ahead + 1) == NUMBER)
        )

    def parenthesized(mut self, start: Int) raises -> Int:
        if self.at_subquery():
            var query = self.query()
            self.expect_symbol(")")
            return self.add(
                SqlExpr(SCALAR_QUERY, start, self.last_end(), query=query)
            )
        var first = self.expr()
        if self.take_symbol(","):
            var items: List[Int] = [first]
            for item in self.expr_list(")"):
                items.append(item)
            return self.add(SqlExpr(TUPLE, start, self.last_end(), "", items^))
        self.expect_symbol(")")
        # A label or an error covers the parentheses too.
        self.tree.exprs[first].start = start
        self.tree.exprs[first].end = self.last_end()
        return first

    def case_expr(mut self, start: Int) raises -> Int:
        var args = List[Int]()
        var has_operand = not self.at_word("when")
        if has_operand:
            args.append(self.expr())
        if not self.at_word("when"):
            raise self.error("CASE needs a WHEN, got " + self.describe())
        while self.take_word("when"):
            args.append(self.expr())
            self.expect_word("then")
            args.append(self.expr())
        if self.take_word("else"):
            args.append(self.expr())
        else:
            args.append(
                self.add(SqlExpr(NULL_LITERAL, self.start(), self.start()))
            )
        self.expect_word("end")
        return self.add(
            SqlExpr(CASE, start, self.last_end(), "", args^, flag=has_operand)
        )

    def interval(mut self, start: Int) raises -> Int:
        """INTERVAL '90' DAY, INTERVAL '90 days' or INTERVAL 90 DAY."""
        var count = String("")
        if self.take_symbol("-"):
            count = "-"
        var unit = String("")
        for part in self.take_text().split():
            if unit != "":
                raise self.error_at(
                    start, "an INTERVAL takes one number and one unit"
                )
            if count == "" or count == "-":
                count += String(part)
            else:
                unit = String(part).lower()
        if unit == "":
            if self.kind() != WORD:
                raise self.error(
                    "expected an INTERVAL unit such as DAY or MONTH, got "
                    + self.describe()
                )
            unit = self.take_text().lower()
        try:
            _ = Int(count)
        except:
            raise self.error_at(
                start, "INTERVAL takes a whole number, got '" + count + "'"
            )
        return self.add(
            SqlExpr(
                INTERVAL_LITERAL, start, self.last_end(), unit^, extra=count^
            )
        )

    def column(mut self, start: Int) raises -> Int:
        """`name`, `table.name` or `table.*`."""
        var quoted = self.kind() == QUOTED
        var name = self.name("an expression")
        var qualifier = String("")
        if self.take_symbol("."):
            qualifier = name^
            if self.take_symbol("*"):
                return self.add(
                    SqlExpr(STAR, start, self.last_end(), qualifier=qualifier^)
                )
            quoted = self.kind() == QUOTED
            if self.kind() == WORD:
                name = self.take_text()
            else:
                name = self.name("a column name")
            if self.at_symbol("."):
                raise self.error(
                    "a column name has at most two parts, table.column"
                )
        var node = SqlExpr(
            COLUMN, start, self.last_end(), name^, qualifier=qualifier^
        )
        node.quoted = quoted
        return self.add(node^)

    def call(mut self, start: Int) raises -> Int:
        var node = SqlExpr(CALL, start, start, self.take_text().lower())
        var nulls_at = -1
        self.expect_symbol("(")
        if node.text == "position":
            # POSITION(needle IN haystack) is strpos(haystack, needle).
            var needle = self.concatenation()
            self.expect_word("in")
            var haystack = self.expr()
            self.expect_symbol(")")
            node.text = "strpos"
            node.args = [haystack, needle]
        elif node.text == "trim":
            if self.take_word("leading"):
                node.text = "ltrim"
            elif self.take_word("trailing"):
                node.text = "rtrim"
            else:
                _ = self.take_word("both")
            if self.take_word("from"):
                node.args = [self.expr()]
            else:
                node.args = [self.expr()]
                if self.take_word("from"):
                    # TRIM('x' FROM s) is trim(s, 'x').
                    var value = self.expr()
                    node.args = [value, node.args[0]]
                elif self.take_symbol(","):
                    node.args.append(self.expr())
            self.expect_symbol(")")
        elif (
            node.text == "substring" or node.text == "substr"
        ) and not self.at_symbol(")"):
            node.text = "substring"
            node.args = [self.expr()]
            if self.take_word("from"):
                node.args.append(self.expr())
                if self.take_word("for"):
                    node.args.append(self.expr())
            else:
                while self.take_symbol(","):
                    node.args.append(self.expr())
            self.expect_symbol(")")
        else:
            node.flag = self.take_word("distinct")
            if not node.flag:
                _ = self.take_word("all")
            var option_first = (
                self.at_word("ignore") or self.at_word("respect")
            ) and self.at_word("nulls", 1)
            if not option_first:
                node.args = self.expr_items(")")
            # lag(x, 2 IGNORE NULLS): the option follows the arguments.
            var option = self.start()
            if (
                self.at_word("ignore") or self.at_word("respect")
            ) and self.at_word("nulls", 1):
                nulls_at = option
                if self.at_word("ignore"):
                    node.extra = "ignore nulls"
                self.advance()
                self.advance()
            if self.at_word("order"):
                raise self.error("ORDER BY inside a function is not supported")
            self.expect_symbol(")")
        if self.at_word("filter") and self.at_symbol("(", 1):
            self.advance()
            self.advance()
            self.expect_word("where")
            node.filter = self.expr()
            self.expect_symbol(")")
        if self.take_word("over"):
            if self.at_symbol("("):
                node.window = self.window_spec()
            else:
                var window = SqlWindow(self.start())
                window.base = self.name("a window name or '(' after OVER")
                self.tree.windows.append(window^)
                node.window = len(self.tree.windows) - 1
        if nulls_at >= 0 and node.window < 0:
            # Which rows come before a row is only defined in a window.
            raise self.error_at(
                nulls_at,
                "IGNORE NULLS and RESPECT NULLS need a window function, with"
                " OVER",
            )
        node.end = self.last_end()
        return self.add(node^)

    def window_spec(mut self) raises -> Int:
        var window = SqlWindow(self.start())
        self.expect_symbol("(")
        if (
            self.at_name()
            and not self.at_word("partition")
            and not self.at_frame()
        ):
            window.base = self.take_text()
        if self.take_word("partition"):
            self.expect_word("by")
            while True:
                window.partition_by.append(self.expr())
                if not self.take_symbol(","):
                    break
        if self.take_word("order"):
            self.expect_word("by")
            window.order_by = self.order_keys()
        if self.at_frame():
            window.frame = self.take_text().lower()
            if self.take_word("between"):
                window.from_bound = self.frame_bound(window.from_offset)
                self.expect_word("and")
                window.to_bound = self.frame_bound(window.to_offset)
            else:
                window.from_bound = self.frame_bound(window.from_offset)
                window.to_bound = "current row"
            if (
                self.at_word("exclude")
                and self.at_word("no", 1)
                and self.at_word("others", 2)
            ):
                # Leaves every row of the frame in, as no EXCLUDE does.
                self.advance()
                self.advance()
                self.advance()
            elif self.at_word("exclude"):
                raise self.error(
                    "EXCLUDE in a window is not supported yet, other than"
                    " EXCLUDE NO OTHERS"
                )
        self.expect_symbol(")")
        self.tree.windows.append(window^)
        return len(self.tree.windows) - 1

    def at_frame(self) -> Bool:
        return (
            self.at_word("rows")
            or self.at_word("range")
            or self.at_word("groups")
        )

    def frame_bound(mut self, mut offset: Int) raises -> String:
        if self.take_word("current"):
            self.expect_word("row")
            return "current row"
        var unbounded = self.take_word("unbounded")
        if not unbounded:
            offset = self.sum()
        if not self.at_word("preceding") and not self.at_word("following"):
            raise self.error(
                "expected PRECEDING or FOLLOWING, got " + self.describe()
            )
        var side = self.take_text().lower()
        return "unbounded " + side if unbounded else side
