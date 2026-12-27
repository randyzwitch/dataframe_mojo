"""SQL text to syntax tree: the grammar, operator binding and error places."""
# contract-group: sql
from std.testing import assert_equal, assert_true

from dataframe.sql.ast import (
    BETWEEN,
    BINARY,
    BOOL_LITERAL,
    CALL,
    CASE,
    CAST,
    COLUMN,
    COMPARE_QUERY,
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
    SqlParameter,
    SqlTree,
    TABLE_FUNCTION,
    TABLE_JOIN,
    TIMESTAMP_LITERAL,
    UNARY,
    VALUES_QUERY,
)
from dataframe.sql.parser import parse_query


def _all(tree: SqlTree, exprs: List[Int]) -> String:
    var out = String("")
    for i in range(len(exprs)):
        out += (" " if i else "") + _expr(tree, exprs[i])
    return out


def _order(tree: SqlTree, keys: List[OrderKey]) -> String:
    var out = String("")
    for i in range(len(keys)):
        out += (" " if i else "") + _expr(tree, keys[i].expr)
        out += ":desc" if keys[i].descending else ""
        out += ":nulls first" if keys[i].nulls_first else ""
    return out


def _expr(tree: SqlTree, at: Int) -> String:
    """An expression as `(operator operand ...)`."""
    ref node = tree.exprs[at]
    var out = String("(not " if node.negated else "(")
    if node.kind == COLUMN or node.kind == STAR:
        var name = "*" if node.kind == STAR else node.text
        return (node.qualifier + "." if node.qualifier else "") + name
    if node.kind == NUMBER_LITERAL:
        return node.text
    if node.kind == STRING_LITERAL:
        return "'" + node.text + "'"
    if node.kind == BOOL_LITERAL:
        return "true" if node.flag else "false"
    if node.kind == NULL_LITERAL:
        return "null"
    if node.kind == DATE_LITERAL:
        return "(date " + node.text + ")"
    if node.kind == TIMESTAMP_LITERAL:
        return (
            ("(timestamptz " if node.flag else "(timestamp ") + node.text + ")"
        )
    if node.kind == INTERVAL_LITERAL:
        return "(interval " + node.extra + " " + node.text + ")"
    if node.kind == UNARY or node.kind == BINARY:
        out += node.text
    elif node.kind == IS_NULL:
        out += "null?"
    elif node.kind == IS_BOOL:
        out += "true?" if node.flag else "false?"
    elif node.kind == BETWEEN:
        out += "between" + (" symmetric" if node.flag else "")
    elif node.kind == LIKE:
        out += "ilike" if node.flag else "like"
    elif node.kind == IN_LIST or node.kind == IN_QUERY:
        out += "in"
    elif node.kind == COMPARE_QUERY:
        out += node.text + (" all" if node.flag else " any")
    elif node.kind == EXISTS:
        out += "exists"
    elif node.kind == SCALAR_QUERY:
        out += "query"
    elif node.kind == CASE:
        out += "case" + (" of" if node.flag else "")
    elif node.kind == CAST:
        out += ("try_cast " if node.flag else "cast ") + node.text
    elif node.kind == CALL:
        out += node.text + (" distinct" if node.flag else "")
    elif node.kind == SUBSCRIPT:
        out += "at"
    elif node.kind == LIST_LITERAL:
        out += "list"
    else:
        out += "tuple"
    if len(node.args):
        out += " " + _all(tree, node.args)
    if node.extra and node.kind == LIKE:
        out += " escape " + node.extra
    if node.query >= 0:
        out += " " + _query(tree, node.query)
    if node.filter >= 0:
        out += " filter " + _expr(tree, node.filter)
    if node.window >= 0:
        out += " over " + _window(tree, node.window)
    return out + ")"


def _window(tree: SqlTree, at: Int) -> String:
    ref window = tree.windows[at]
    var out = "[" + window.base
    if len(window.partition_by):
        out += " by " + _all(tree, window.partition_by)
    if len(window.order_by):
        out += " order " + _order(tree, window.order_by)
    if window.frame:
        out += " " + window.frame + " " + window.from_bound
        if window.from_offset >= 0:
            out += " " + _expr(tree, window.from_offset)
        out += " to " + window.to_bound
        if window.to_offset >= 0:
            out += " " + _expr(tree, window.to_offset)
    return out + "]"


def _table(tree: SqlTree, at: Int) -> String:
    ref table = tree.tables[at]
    var out: String
    if table.kind == NAMED_TABLE:
        out = table.name.copy()
    elif table.kind == TABLE_FUNCTION:
        out = table.name + "(" + _all(tree, table.args) + ")"
    elif table.kind == TABLE_JOIN:
        out = "<" + table.join + " " + _table(tree, table.left)
        out += " " + _table(tree, table.right)
        if table.on >= 0:
            out += " on " + _expr(tree, table.on)
        if len(table.using):
            out += " using " + String(",").join(table.using)
        out += ">"
    else:
        out = "{" + _query(tree, table.query) + "}"
    if table.alias:
        out += "=" + table.alias
    if len(table.column_aliases):
        out += "(" + String(",").join(table.column_aliases) + ")"
    return out


def _query(tree: SqlTree, at: Int) -> String:
    ref query = tree.queries[at]
    var out = String("")
    for common in query.common_tables:
        out += "with " + common.name
        if len(common.column_aliases):
            out += "(" + String(",").join(common.column_aliases) + ")"
        out += " {" + _query(tree, common.query) + "} "
    if query.kind == VALUES_QUERY:
        out += "values"
        for row in query.rows:
            out += " (" + _all(tree, row) + ")"
    elif query.kind == SET_QUERY:
        out += "{" + _query(tree, query.left) + "} " + query.operator
        out += " all" if query.keep_duplicates else ""
        out += " {" + _query(tree, query.right) + "}"
    else:
        out += "select"
        if query.distinct:
            out += " distinct"
        if len(query.distinct_on):
            out += " on (" + _all(tree, query.distinct_on) + ")"
        for item in query.items:
            out += " " + _expr(tree, item.expr)
            out += "=" + item.alias if item.alias else ""
        if query.table >= 0:
            out += " from " + _table(tree, query.table)
        if query.where_ >= 0:
            out += " where " + _expr(tree, query.where_)
        if query.group_by_all:
            out += " group all"
        if len(query.group_by):
            out += " group sets" if query.grouping_sets else " group"
            for keys in query.group_by:
                out += " (" + _all(tree, keys) + ")"
        if query.having >= 0:
            out += " having " + _expr(tree, query.having)
        for window in query.windows:
            out += " window " + tree.windows[window].name
            out += _window(tree, window)
        if query.qualify >= 0:
            out += " qualify " + _expr(tree, query.qualify)
    if len(query.order_by):
        out += " order " + _order(tree, query.order_by)
    if query.limit >= 0:
        out += " limit " + String(query.limit)
    if query.offset:
        out += " offset " + String(query.offset)
    return out


def _reads(sql: String, expected: String) raises:
    var tree = parse_query(sql)
    assert_equal(_query(tree, tree.root), expected, sql)


def _reads_expr(text: String, expected: String) raises:
    var tree = parse_query("SELECT " + text)
    assert_equal(
        _expr(tree, tree.queries[tree.root].items[0].expr), expected, text
    )


def _fails(sql: String, line: Int, column: Int, message: String) raises:
    """Parsing fails at this place with a message containing `message`."""
    var found = String("no error")
    try:
        _ = parse_query(sql)
    except error:
        found = String(error)
    var place = (
        "SQL error at line " + String(line) + ", column " + String(column)
    )
    assert_true(place + ": " in found, sql + "\n" + place + "\n" + found)
    assert_true(message in found, sql + "\n" + message + "\n" + found)


def test_operators_bind_in_sql_order() raises:
    _reads_expr("a OR b AND NOT c = d", "(or a (and b (not (= c d))))")
    _reads_expr("a + b * c - d", "(- (+ a (* b c)) d)")
    _reads_expr("a - b - c", "(- (- a b) c)")
    _reads_expr("a // b % c / d", "(/ (% (// a b) c) d)")
    _reads_expr("(a + b) * c", "(* (+ a b) c)")
    _reads_expr("-7 % 3", "(% (- 7) 3)")
    _reads_expr("-x::int", "(- (cast int x))")
    _reads_expr("- - +x", "(- (- (+ x)))")
    _reads_expr("a || b || c = d", "(= (|| (|| a b) c) d)")
    _reads_expr("a || b + 1", "(|| a (+ b 1))")
    _reads_expr("a <> b", "(!= a b)")
    _reads_expr("a < b AND b <= c", "(and (< a b) (<= b c))")


def test_tests_and_patterns() raises:
    _reads_expr("a IS NULL", "(null? a)")
    _reads_expr("a + 1 IS NOT NULL", "(not null? (+ a 1))")
    _reads_expr("a IS TRUE", "(true? a)")
    _reads_expr("a IS NOT FALSE", "(not false? a)")
    _reads_expr("a IS DISTINCT FROM b", "(is distinct from a b)")
    _reads_expr("a IS NOT DISTINCT FROM b", "(is not distinct from a b)")
    _reads_expr("a BETWEEN 1 AND 2 + 3 AND b", "(and (between a 1 (+ 2 3)) b)")
    _reads_expr("a NOT BETWEEN 1 AND 2", "(not between a 1 2)")
    _reads_expr("a BETWEEN SYMMETRIC 2 AND 1", "(between symmetric a 2 1)")
    _reads_expr("a LIKE 'x%'", "(like a 'x%')")
    _reads_expr("a NOT ILIKE 'x!%' ESCAPE '!'", "(not ilike a 'x!%' escape !)")
    _reads_expr("a IN (1, -1)", "(in a 1 (- 1))")
    _reads_expr("a NOT IN (1)", "(not in a 1)")
    _reads_expr(
        "(a, b) IN ((1, 2), (3, 4))",
        ("(in (tuple a b) (tuple 1 2) (tuple 3 4))"),
    )
    _reads_expr("a !~* 'x'", "(!~* a 'x')")
    _reads_expr("a NOT SIMILAR TO 'x'", "(not similar to a 'x')")


def test_literals_and_names() raises:
    _reads_expr("'it''s'", "'it's'")
    _reads_expr("''", "''")
    _reads_expr("1.5e-3", "1.5e-3")
    _reads_expr(".5", ".5")
    _reads_expr("TRUE", "true")
    _reads_expr("Null", "null")
    _reads_expr("date '2024-01-02'", "(date 2024-01-02)")
    _reads_expr("TIMESTAMP '2024-01-02 03:04'", "(timestamp 2024-01-02 03:04)")
    _reads_expr("timestamp with time zone 'x'", "(timestamptz x)")
    _reads_expr("INTERVAL '90' DAY", "(interval 90 day)")
    _reads_expr("INTERVAL '-3 months'", "(interval -3 months)")
    _reads_expr("INTERVAL - 2 hour", "(interval -2 hour)")
    # Words that are only sometimes special still name columns.
    _reads_expr("date + interval", "(+ date interval)")
    _reads_expr("timestamp", "timestamp")
    _reads_expr('"select" + "a""b"', '(+ select a"b)')
    _reads_expr("t.value", "t.value")
    _reads_expr("größe", "größe")
    _reads_expr("[1, 2][1]", "(at (list 1 2) 1)")


def test_case_cast_and_calls() raises:
    _reads_expr(
        "CASE WHEN a THEN 1 WHEN b THEN 2 ELSE 3 END", "(case a 1 b 2 3)"
    )
    _reads_expr("CASE a WHEN 1 THEN 2 END", "(case of a 1 2 null)")
    _reads_expr("CAST(a + 1 AS DECIMAL(10, 2))", "(cast decimal (+ a 1) 10 2)")
    _reads_expr("try_cast(a AS double precision)", "(try_cast double a)")
    _reads_expr(
        "a::timestamp with time zone::text", "(cast text (cast timestamptz a))"
    )
    _reads_expr("count(*)", "(count *)")
    _reads_expr("now()", "(now)")
    _reads_expr("COUNT(DISTINCT a)", "(count distinct a)")
    _reads_expr("sum(a) FILTER (WHERE b > 1)", "(sum a filter (> b 1))")
    _reads_expr("extract(minute FROM t)", "(minute t)")
    _reads_expr("substring(s FROM 2 FOR 3)", "(substring s 2 3)")
    _reads_expr("substr(s, 2)", "(substring s 2)")
    _reads_expr("position('x' IN s)", "(strpos s 'x')")
    _reads_expr("trim(leading 'x' FROM s)", "(ltrim s 'x')")
    _reads_expr("trim(s)", "(trim s)")
    _reads_expr("left(s, 2)", "(left s 2)")


def test_window_clauses() raises:
    _reads_expr(
        "sum(a) OVER (PARTITION BY b, c ORDER BY d DESC)",
        "(sum a over [ by b c order d:desc])",
    )
    _reads_expr(
        "avg(a) OVER (w ROWS BETWEEN 2 PRECEDING AND UNBOUNDED FOLLOWING)",
        "(avg a over [w rows preceding 2 to unbounded following])",
    )
    _reads_expr(
        "max(a) OVER (ORDER BY b RANGE UNBOUNDED PRECEDING)",
        "(max a over [ order b range unbounded preceding to current row])",
    )
    _reads(
        "SELECT rank() OVER w FROM t WINDOW w AS (ORDER BY a) QUALIFY b < 3",
        "select (rank over [w]) from t window w[ order a] qualify (< b 3)",
    )


def test_select_clauses() raises:
    _reads(
        'select DISTINCT a x, b AS "Y z", t.* FROM t AS u WHERE a > 1'
        " GROUP BY a, b HAVING count(*) > 1"
        " ORDER BY a, b DESC NULLS FIRST LIMIT 10 OFFSET 5;",
        "select distinct a=x b=Y z t.* from t=u where (> a 1) group (a b)"
        " having (> (count *) 1) order a b:desc:nulls first"
        " limit 10 offset 5",
    )
    _reads("SELECT DISTINCT ON (a) b", "select distinct on (a) b")
    _reads("SELECT a FROM t GROUP BY ALL", "select a from t group all")
    _reads(
        "SELECT 1 OFFSET 2 ROWS FETCH NEXT 3 ROWS ONLY",
        ("select 1 limit 3 offset 2"),
    )
    _reads("SELECT a AS order FROM t LIMIT ALL", "select a=order from t")
    _reads(
        "-- a comment\nSELECT /* nested /* comment */ here */ 1",
        "select 1",
    )


def test_grouping_sets() raises:
    _reads(
        "SELECT 1 GROUP BY ROLLUP (a, b)", ("select 1 group sets (a b) (a) ()")
    )
    _reads(
        "SELECT 1 GROUP BY CUBE (a, (b, c))",
        ("select 1 group sets (a b c) (a) (b c) ()"),
    )
    _reads("SELECT 1 GROUP BY a, ROLLUP (b)", "select 1 group sets (a b) (a)")
    _reads(
        "SELECT 1 GROUP BY GROUPING SETS (a, (a, b), (), CUBE (c))",
        "select 1 group sets (a) (a b) () (c) ()",
    )


def test_tables_and_joins() raises:
    _reads(
        "SELECT * FROM a, b JOIN c ON b.x = c.x",
        "select * from <cross a <inner b c on (= b.x c.x)>>",
    )
    _reads(
        "SELECT * FROM a LEFT OUTER JOIN b USING (x, y) CROSS JOIN c",
        "select * from <cross <left a b using x,y> c>",
    )
    _reads(
        "SELECT * FROM (a FULL JOIN b ON true) LEFT ANTI JOIN c ON false",
        "select * from <anti <full a b on true> c on false>",
    )
    _reads(
        "SELECT * FROM (SELECT 1) AS t (x), read_csv('a.csv') c",
        "select * from <cross {select 1}=t(x) read_csv('a.csv')=c>",
    )
    _reads(
        "SELECT * FROM 'x/*.parquet' p",
        "select * from read_file('x/*.parquet')=p",
    )
    _reads(
        "SELECT * FROM (VALUES (1, 'a'), (2, 'b')) t",
        "select * from {values (1 'a') (2 'b')}=t",
    )


def test_subqueries() raises:
    _reads_expr("a IN (SELECT b)", "(in a select b)")
    _reads_expr(
        "a NOT IN ((SELECT b) UNION (SELECT c))",
        ("(not in a {select b} union {select c})"),
    )
    _reads_expr("a IN ((SELECT 1), 2)", "(in a (query select 1) 2)")
    _reads_expr("NOT EXISTS (SELECT 1)", "(not (exists select 1))")
    _reads_expr("((SELECT 1) + 2)", "(+ (query select 1) 2)")
    _reads_expr("a >= ALL (SELECT b)", "(>= all a select b)")
    _reads_expr("a = SOME (SELECT b)", "(= any a select b)")


def test_with_and_set_operations() raises:
    _reads(
        "WITH a AS (SELECT 1), b (x) AS MATERIALIZED (SELECT 2) SELECT 3",
        "with a {select 1} with b(x) {select 2} select 3",
    )
    _reads(
        "SELECT 1 UNION ALL SELECT 2 EXCEPT SELECT 3 INTERSECT SELECT 4"
        " ORDER BY 1 LIMIT 1",
        "{{select 1} union all {select 2}} except"
        " {{select 3} intersect {select 4}} order 1 limit 1",
    )
    # An outer ORDER BY sorts the rows the inner LIMIT kept.
    _reads(
        "(SELECT a FROM t LIMIT 5) ORDER BY a",
        "select * from {select a from t limit 5} order a",
    )
    _reads("(SELECT a FROM t) ORDER BY a", "select a from t order a")


def test_source_text_of_expressions() raises:
    """Unnamed columns are labelled with the text that made them."""
    var tree = parse_query(
        "SELECT COUNT(*), (a  + 1), sum(b) FILTER (WHERE c), d::INT FROM t"
    )
    var labels = List[String]()
    for item in tree.queries[tree.root].items:
        labels.append(tree.source(item.expr))
    assert_equal(
        String("|").join(labels),
        "COUNT(*)|(a  + 1)|sum(b) FILTER (WHERE c)|d::INT",
    )


def test_errors_name_the_place() raises:
    _fails("", 1, 1, "the query is empty")
    _fails("SELECT a\nFROM t\nWHERE a = ", 3, 11, "the end of the query")
    _fails("SELECT a FROM t GROUP a", 1, 23, "expected BY, got 'a'")
    _fails("SELECT FROM t", 1, 8, "the keyword 'FROM'")
    _fails("SELECT a,, b", 1, 10, "expected an expression, got ','")
    _fails("SELECT (a", 1, 10, "expected ')', got the end of the query")
    _fails("SELECT 'abc", 1, 8, "no closing quote")
    _fails("SELECT /* abc", 1, 8, "never closed")
    _fails("SELECT 12ab", 1, 8, "followed by a letter")
    _fails("SELECT 'é' ^ 2", 1, 12, "unexpected character '^'")
    _fails("SELECT a FROM t LIMIT 1.5", 1, 23, "whole number of rows")
    _fails("SELECT a FROM t JOIN u", 1, 23, "ON or USING")
    _fails("VALUES (1, 2), (3)", 1, 16, "has 1 values; the first has 2")
    _fails("SELECT CASE a END", 1, 15, "CASE needs a WHEN")
    _fails("SELECT a FROM t t2 t3", 1, 20, "unexpected 't3'")


def test_errors_show_the_line() raises:
    var found = String("")
    try:
        _ = parse_query("SELECT a\nFROM t\nWHERE a == 1\nLIMIT 3")
    except error:
        found = String(error)
    assert_equal(
        found,
        "SQL error at line 3, column 10: expected an expression, got '='\n"
        "  WHERE a == 1\n"
        "           ^",
    )


def test_unsupported_forms_are_named() raises:
    _fails("CREATE TABLE t (a INT)", 1, 1, "only queries")
    _fails("DELETE FROM t", 1, 1, "got 'DELETE'")
    _fails("WITH RECURSIVE a AS (SELECT 1) SELECT 1", 1, 6, "WITH RECURSIVE")
    _fails("SELECT * FROM a NATURAL JOIN b", 1, 17, "NATURAL JOIN")
    _fails("SELECT * FROM a ASOF JOIN b", 1, 17, "ASOF JOIN")
    _fails("SELECT * FROM main.t", 1, 15, "schema names")
    _fails("SELECT string_agg(a ORDER BY b)", 1, 21, "ORDER BY inside")
    _fails("SELECT 1 UNION BY NAME SELECT 2", 1, 16, "BY NAME")


def test_parameters_become_literals() raises:
    """A parameter is the literal its value would be written as; a negative
    number is a minus applied to its digits, as written text is."""
    var values: List[SqlParameter] = [
        SqlParameter(STRING_LITERAL, "it's", False, False),
        SqlParameter(NUMBER_LITERAL, "5", False, True),
        SqlParameter(NUMBER_LITERAL, "3", False, False),
        SqlParameter(DATE_LITERAL, "2024-01-02", False, False),
    ]
    var numbered = parse_query(
        "SELECT a FROM t WHERE a = $2 AND b = $1 AND c < $4 AND d > $2"
        " LIMIT $3",
        values.copy(),
    )
    assert_equal(
        _query(numbered, numbered.root),
        "select a from t where (and (and (and (= a (- 5)) (= b 'it's'))"
        " (< c (date 2024-01-02))) (> d (- 5))) limit 3",
    )
    var counted = parse_query(
        "SELECT '?', a -- is this one? no\n"
        " FROM t WHERE b = ? /* ? */ AND a = ? OFFSET ? ",
        [values[0].copy(), values[1].copy(), values[2].copy()],
    )
    assert_equal(
        _query(counted, counted.root),
        "select '?' a from t where (and (= b 'it's') (= a (- 5))) offset 3",
    )
    # The literal is where the parameter was, and remembers its number.
    ref where_ = numbered.exprs[numbered.queries[numbered.root].where_]
    ref last = numbered.exprs[where_.args[1]]
    assert_equal(numbered.source(where_.args[1]), "d > $2")
    assert_equal(numbered.exprs[last.args[1]].parameter, 2)
    assert_equal(numbered.exprs[last.args[0]].parameter, 0)


def test_parameters_and_values_must_match() raises:
    _fails("SELECT a FROM t WHERE a = ?", 1, 27, "parameter 1 has no value")
    _fails("SELECT a FROM t WHERE a = $1", 1, 27, "no values were passed")
    _fails("SELECT a FROM t WHERE a = ? AND b = $1", 1, 37, "not both")
    _fails("SELECT a FROM t WHERE a = $1 AND b = ?", 1, 38, "not both")
    _fails("SELECT a FROM t WHERE a = $name", 1, 27, "named parameters")
    _fails("SELECT a FROM t WHERE a = $0", 1, 27, "numbered from $1")
    _fails("SELECT a FROM t WHERE a = $1x", 1, 27, "followed by a letter")
    var one: List[SqlParameter] = [
        SqlParameter(NUMBER_LITERAL, "1", False, False)
    ]
    var two: List[SqlParameter] = [one[0].copy(), one[0].copy()]
    _fails_with(
        "SELECT a FROM t WHERE a = ? AND b = ?", one, 37, "parameter 2 has no"
    )
    _fails_with("SELECT a FROM t WHERE a = $3", one, 27, "1 value was passed")
    _fails_with("SELECT a FROM t", one, 1, "the query has no parameters")
    _fails_with(
        "SELECT a + INTERVAL ? DAY FROM t", one, 21, "not supported yet"
    )
    _fails_with(
        "SELECT a FROM t WHERE a = ?",
        two,
        27,
        "2 values were passed to sql(), but the query has 1 parameter",
    )
    _fails_with(
        "SELECT a FROM t WHERE a = $2",
        two,
        27,
        "value 1 is not used: the query has no $1",
    )
    # LIMIT takes the value itself, so it must be a count of rows.
    _fails_with(
        "SELECT a FROM t LIMIT ?",
        [SqlParameter(STRING_LITERAL, "3", False, False)],
        23,
        "LIMIT takes a whole number",
    )
    _fails_with(
        "SELECT a FROM t LIMIT ?",
        [SqlParameter(NUMBER_LITERAL, "3", False, True)],
        23,
        "LIMIT takes a whole number",
    )


def _fails_with(
    query: String, values: List[SqlParameter], column: Int, message: String
) raises:
    var found = String("no error")
    try:
        _ = parse_query(query, values.copy())
    except error:
        found = String(error)
    var place = "SQL error at line 1, column " + String(column) + ": "
    assert_true(place in found and message in found, query + "\n" + found)


def test_deep_queries_raise_instead_of_overflowing() raises:
    var open = String("")
    var chain = String("SELECT a")
    for _ in range(300):
        open += "("
    for _ in range(1200):
        chain += " + a"
    _fails("SELECT " + open + "a", 1, 135, "nested too deeply")
    _fails(chain, 1, 8, "more than 1000 operators")
