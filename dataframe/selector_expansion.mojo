"""Selector expansion: one bound expression per matched column."""
from std.collections import Optional
from .dtype import DataType
from .enum_order import order_enums, orders_values
from .expr import (
    split_names,
    node_children,
    _set_node_children,
    COL,
    H_ALL,
    H_ANY,
    HORIZONTAL,
    HORIZONTAL_ARGS,
    LIT_BOOL,
    horizontal_name,
    subtree,
    Node,
    _append_shifted,
    SELECT_ALL,
    SELECT_COLS,
    SELECT_REGEX,
    SELECT_DTYPE,
    SELECT_EXCLUDE,
    SELECT_SET,
    SELECTOR,
    STRUCT_FIELD,
    STRUCT_UNNEST,
    apply_name_ops,
    Expr,
    _node,
)
from .series import Series
from .binding import bind
from regex_mojo import Regex, Matcher


def _split(text: String) -> List[String]:
    var out = List[String]()
    if text.byte_length() == 0:
        return out^
    return split_names(text)


def _regex_names(pattern: String, names: List[String]) raises -> List[String]:
    var matcher = Matcher(Regex(pattern))
    var result = List[String]()
    for name in names:
        var bytes = Span[UInt8, ImmutAnyOrigin](
            unsafe_ptr=name.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin](),
            length=name.byte_length(),
        )
        if matcher.is_match(bytes):
            result.append(name)
    return result^


def _matches(
    kind: Int,
    items: String,
    index: Int64,
    parsed: List[Optional[DataType]],
    columns: List[Series],
) raises -> List[String]:
    var names = List[String]()
    for column in columns:
        names.append(column.name())
    var result = List[String]()
    if kind == SELECT_ALL:
        return names^
    if kind == SELECT_REGEX:
        return _regex_names(items, names)
    if kind == SELECT_SET:
        var spec = split_names(items)
        var at = 0
        for i in _evaluate(spec, at, columns):
            result.append(names[i])
        return result^
    if kind == SELECT_COLS or kind == SELECT_EXCLUDE:
        var listed = List[String]()
        var regex = False
        for item in _split(items):
            if item.startswith("^") and item.endswith("$"):
                regex = True
                listed.extend(_regex_names(item, names))
            else:
                listed.append(item)
        for name in listed:
            var found = False
            for existing in names:
                found = found or existing == name
            if not found:
                raise Error("Unknown selector column: " + name)
        if kind == SELECT_COLS:
            if not regex:
                return listed^
            # Treat a mixed regex/name list as a schema-ordered
            # union, while a list of exact names retains its explicit order.
            for name in names:
                if name in listed:
                    result.append(name)
            return result^
        for name in names:
            var excluded = False
            for skip in listed:
                excluded = excluded or skip == name
            if not excluded:
                result.append(name)
        return result^
    if kind == SELECT_DTYPE:
        var dtypes = List[DataType]()
        var listed = _split(items)
        for i in range(len(listed)):
            if not parsed[i]:
                raise Error("Unknown selector dtype: " + listed[i])
            dtypes.append(parsed[i].value())
        for column in columns:
            for dtype in dtypes:
                if column.dtype() == dtype:
                    result.append(column.name())
                    break
        return result^
    var position = Int(index)
    if position < 0:
        position += len(names)
    if position < 0 or position >= len(names):
        raise Error("nth selector index " + String(index) + " is out of range")
    result.append(names[position])
    return result^


def _kind_matches(kind: String, dtype: DataType) raises -> Bool:
    """Whether a column of `dtype` belongs to the named kind of dtype."""
    if kind == "numeric":
        return dtype.is_numeric()
    if kind == "strings":
        return dtype == DataType.STRING
    if kind == "boolean":
        return dtype == DataType.BOOL
    if kind == "categorical":
        # Enums have their own selector, as in the dtype hierarchy where
        # an enum fixes its categories and a categorical does not.
        return dtype.is_categorical() and not dtype.is_enum()
    if kind == "enum":
        return dtype.is_enum()
    if kind == "integer":
        return dtype.is_integer()
    if kind == "signed_integer":
        return dtype.is_integer() and not dtype.is_unsigned()
    if kind == "unsigned_integer":
        return dtype.is_integer() and dtype.is_unsigned()
    if kind == "float":
        return dtype.is_float()
    if kind == "decimal":
        return dtype.is_decimal()
    if kind == "temporal":
        return dtype.is_temporal()
    if kind == "date":
        return dtype.is_date()
    if kind == "time":
        return dtype.is_time()
    if kind == "nested":
        return dtype.is_nested()
    if kind == "binary":
        return dtype.is_binary()
    raise Error("Unknown selector kind: " + kind)


def _dtype_matches(name: String, dtype: DataType) raises -> Bool:
    """Whether a column of `dtype` is of the dtype `name` names. A family
    name without parameters (`datetime`, `duration`, `decimal`, `enum`,
    `list`, `array`, `struct`) matches every member of the family."""
    if name == "datetime":
        return dtype.is_datetime()
    if name == "duration":
        return dtype.is_duration()
    if name == "decimal":
        return dtype.is_decimal()
    if name == "enum":
        return dtype.is_enum()
    if name == "list":
        return dtype.is_list()
    if name == "array":
        return dtype.is_array()
    if name == "struct":
        return dtype.is_struct()
    if dtype.name() == name:
        return True
    if name.startswith("struct["):
        # A struct's name is not parsed back; it matches by name alone.
        return False
    var parsed: DataType
    try:
        parsed = DataType.parse(name)
    except:
        raise Error("Unknown selector dtype: " + name)
    return dtype == parsed


def _datetime_matches(
    units: List[String], zones: List[String], dtype: DataType
) raises -> Bool:
    """Whether `dtype` is a datetime in one of `units` (any when empty) and
    one of `zones`: "*" for any time zone, "-" for none, "=" + a zone for
    that zone."""
    if not dtype.is_datetime():
        return False
    if len(units) > 0:
        var found = False
        for unit in units:
            if unit != "ns" and unit != "us" and unit != "ms":
                raise Error("Unknown time unit in datetime selector: " + unit)
            found = found or unit == dtype.unit()
        if not found:
            return False
    var zone = dtype.time_zone()
    for wanted in zones:
        if wanted == "*":
            if zone.byte_length() > 0:
                return True
        elif wanted == "-":
            if zone.byte_length() == 0:
                return True
        elif zone.byte_length() > 0:
            # Compare canonical spellings, as the dtype stores them.
            var canonical = DataType.datetime(
                dtype.unit(), String(wanted.removeprefix("="))
            ).time_zone()
            if canonical == zone:
                return True
    return False


def _counted(spec: List[String], mut at: Int) raises -> List[String]:
    """The items after a count item at `at`, advancing past them."""
    var count = Int(atol(spec[at]))
    var out = List[String](capacity=count)
    for k in range(count):
        out.append(spec[at + 1 + k])
    at += 1 + count
    return out^


def _evaluate(
    spec: List[String], mut at: Int, columns: List[Series]
) raises -> List[Int]:
    """The positions of the columns the selector spec starting at `at`
    selects, advancing `at` past it.

    A spec is a tree in prefix order: a set operation item followed by its
    operands, or a predicate item followed by its arguments. Every
    predicate and set operation gives its columns in schema order, so the
    result does not depend on how the selector was written.
    """
    var n = len(columns)
    var op = spec[at]
    at += 1
    var result = List[Int]()
    if op == "|" or op == "&" or op == "-" or op == "^" or op == "~":
        var left = List[Bool](length=n, fill=False)
        for i in _evaluate(spec, at, columns):
            left[i] = True
        var right = List[Bool](length=n, fill=False)
        if op != "~":
            for i in _evaluate(spec, at, columns):
                right[i] = True
        for i in range(n):
            var keep: Bool
            if op == "|":
                keep = left[i] or right[i]
            elif op == "&":
                keep = left[i] and right[i]
            elif op == "-":
                keep = left[i] and not right[i]
            elif op == "^":
                keep = left[i] != right[i]
            else:
                keep = not left[i]
            if keep:
                result.append(i)
        return result^
    if op == "all":
        for i in range(n):
            result.append(i)
        return result^
    if op == "kind":
        var kind = spec[at]
        at += 1
        for i in range(n):
            if _kind_matches(kind, columns[i].dtype()):
                result.append(i)
        return result^
    if op == "dtype":
        var names = _counted(spec, at)
        for i in range(n):
            for name in names:
                if _dtype_matches(name, columns[i].dtype()):
                    result.append(i)
                    break
        if n == 0:
            # Report an unknown dtype name on an empty schema too.
            for name in names:
                _ = _dtype_matches(name, DataType.NULL)
        return result^
    if op == "datetime":
        var units = _counted(spec, at)
        var zones = _counted(spec, at)
        for i in range(n):
            if _datetime_matches(units, zones, columns[i].dtype()):
                result.append(i)
        return result^
    if op == "duration":
        var units = _counted(spec, at)
        for unit in units:
            if unit != "ns" and unit != "us" and unit != "ms":
                raise Error("Unknown time unit in duration selector: " + unit)
        for i in range(n):
            var dtype = columns[i].dtype()
            if dtype.is_duration() and (
                len(units) == 0 or dtype.unit() in units
            ):
                result.append(i)
        return result^
    if op == "starts_with" or op == "ends_with" or op == "contains":
        var parts = _counted(spec, at)
        for i in range(n):
            var name = columns[i].name()
            for part in parts:
                var hit: Bool
                if op == "starts_with":
                    hit = name.startswith(part)
                elif op == "ends_with":
                    hit = name.endswith(part)
                else:
                    hit = part in name
                if hit:
                    result.append(i)
                    break
        return result^
    if op == "names" or op == "index":
        # The listed order is kept, as the caller chose it; a name or
        # position missing from the schema raises unless `require_all` is
        # off, when it is skipped.
        var require = spec[at] == "1"
        at += 1
        var listed = _counted(spec, at)
        for item in listed:
            var found = -1
            if op == "names":
                for i in range(n):
                    if columns[i].name() == item:
                        found = i
                        break
                if found < 0 and require:
                    raise Error("Unknown selector column: " + item)
            else:
                var position = Int(atol(item))
                found = position + n if position < 0 else position
                if found < 0 or found >= n:
                    if require:
                        raise Error(
                            "by_index position " + item + " is out of range"
                        )
                    found = -1
            if found >= 0 and found not in result:
                result.append(found)
        return result^
    if op == "regex":
        var pattern = spec[at]
        at += 1
        var names = List[String](capacity=n)
        for column in columns:
            names.append(column.name())
        var matched = _regex_names(pattern, names)
        for i in range(n):
            if names[i] in matched:
                result.append(i)
        return result^
    raise Error("Unknown selector: " + op)


def _parents(nodes: List[Node]) -> List[Int]:
    var parents = List[Int](length=len(nodes), fill=-1)
    for i in range(len(nodes)):
        ref node = nodes[i]
        for child in node_children(node):
            parents[child] = i
    return parents^


def _emit(
    source: List[Node],
    at: Int,
    target: Int,
    replacement: List[Node],
    mut out: List[Node],
) -> Int:
    """Copy the subtree at `at` into `out`, with the subtree at `target`
    replaced by `replacement`, or dropped when that is empty: a dropped
    horizontal input leaves its sibling in its place. Returns the copy's
    root, or -1 when it was dropped."""
    if at == target:
        if len(replacement) == 0:
            return -1
        _append_shifted(out, replacement, len(out))
        return len(out) - 1
    var node = source[at].copy()
    if node.op == HORIZONTAL_ARGS:
        var left = _emit(source, node.left, target, replacement, out)
        var right = _emit(source, node.right, target, replacement, out)
        if left < 0:
            return right
        if right < 0:
            return left
        node.left = left
        node.right = right
    else:
        var children = node_children(node)
        for k in range(len(children)):
            children[k] = _emit(source, children[k], target, replacement, out)
        _set_node_children(node, children)
    out.append(node^)
    return len(out) - 1


def _replaced(expression: Expr, target: Int, replacement: List[Node]) -> Expr:
    var nodes = List[Node]()
    _ = _emit(
        expression._nodes,
        len(expression._nodes) - 1,
        target,
        replacement,
        nodes,
    )
    return Expr(nodes^, expression._name)


def _expand_inputs(expression: Expr, columns: List[Series]) raises -> Expr:
    """Expand each selector that is (part of) an input of a horizontal
    reduction into one input per matched column while keeping the
    expression as one expression. Other selectors are left alone."""
    var current = expression.copy()
    while True:
        var parents = _parents(current._nodes)
        var selector = -1
        var operand = -1
        var holder = -1
        for i in range(len(current._nodes)):
            if current._nodes[i].op != SELECTOR:
                continue
            var at = i
            while parents[at] >= 0:
                var op = current._nodes[parents[at]].op
                if op == HORIZONTAL or op == HORIZONTAL_ARGS:
                    selector = i
                    operand = at
                    holder = parents[at]
                    break
                at = parents[at]
            if selector >= 0:
                break
        if selector < 0:
            return current^
        ref node = current._nodes[selector]
        var names = _matches(
            node.min_count, node.text2, node.integer, node.dtypes, columns
        )
        var kind = Int(current._nodes[holder].integer)
        if len(names) == 0 and current._nodes[holder].op == HORIZONTAL:
            # The selector was the only input left.
            if kind != H_ANY and kind != H_ALL:
                raise Error(
                    horizontal_name(kind)
                    + " requires at least one input; the selector matched"
                    " no columns"
                )
            var literal = Expr(
                [_node(LIT_BOOL, integer=Int64(kind == H_ALL))],
                horizontal_name(kind),
            )
            var name = current._name
            current = _replaced(current, holder, literal._nodes)
            current._name = name if name.byte_length() > 0 else literal._name
            continue
        var input = subtree(current, operand)
        var at = -1
        for k in range(len(input._nodes)):
            if input._nodes[k].op == SELECTOR:
                if at >= 0:
                    raise Error(
                        "An expression may contain at most one selector"
                    )
                at = k
        var inputs = List[Node]()
        for k in range(len(names)):
            var copied = input._nodes.copy()
            copied[at] = _node(COL, text=names[k])
            var offset = len(inputs)
            _append_shifted(inputs, copied, offset)
            if k > 0:
                inputs.append(
                    _node(
                        HORIZONTAL_ARGS,
                        offset - 1,
                        len(inputs) - 1,
                        integer=Int64(kind),
                    )
                )
        if current._name.byte_length() == 0 and len(names) > 0:
            current._name = apply_name_ops(node.text, names[0])
        current = _replaced(current, operand, inputs)


def expand(expression: Expr, columns: List[Series]) raises -> List[Expr]:
    """Replace a selector leaf with each matched column, then order enum
    values by their categories (`order_enums`), as `columns` types them.

    Output names: an explicit alias wins; otherwise the column name after
    the selector's name operations (`Expr.name()`). At most one selector may appear in an expression, apart from
    selectors among a horizontal reduction's inputs, which expand into
    more inputs of that one expression.
    """
    var horizontal = False
    for node in expression._nodes:
        horizontal = horizontal or node.op == HORIZONTAL
    var selected = _expanded(
        _expand_inputs(expression, columns), columns
    ) if horizontal else _expanded(expression, columns)
    var expanded = List[Expr]()
    for e in selected:
        expanded.extend(_unnested(e, columns))
    for k in range(len(expanded)):
        if orders_values(expanded[k]):
            expanded[k] = order_enums(expanded[k], columns)
    return expanded^


def _unnested(expression: Expr, columns: List[Series]) raises -> List[Expr]:
    """Replace a struct unnest with each field it names, one expression per
    field, named after the field (after the unnest's name operations)
    unless the expression has a name of its own."""
    var at = -1
    for i in range(len(expression._nodes)):
        if expression._nodes[i].op == STRUCT_UNNEST:
            if at >= 0:
                raise Error(
                    "An expression may contain at most one struct().unnest()"
                )
            at = i
    var result = List[Expr]()
    if at < 0:
        result.append(expression.copy())
        return result^
    ref node = expression._nodes[at]
    var input = bind(subtree(expression, node.left), columns)
    var dtype = input.dtypes[len(input.dtypes) - 1]
    if not dtype.is_struct():
        raise Error(
            "struct().unnest() requires a struct expression, found "
            + dtype.name()
        )
    var names = dtype.field_names()
    if node.text2.byte_length() > 0:
        # The named fields, in the struct's order.
        var wanted = split_names(node.text2)
        for name in wanted:
            _ = dtype.field_index(name)
        var kept = List[String]()
        for name in names:
            if name in wanted:
                kept.append(name)
        names = kept^
    for name in names:
        var nodes = expression._nodes.copy()
        nodes[at] = _node(STRUCT_FIELD, node.left, text=name)
        var output = expression._name
        if output.byte_length() == 0:
            output = apply_name_ops(node.text, name)
        result.append(Expr(nodes^, output))
    return result^


def _expanded(expression: Expr, columns: List[Series]) raises -> List[Expr]:
    var selector = -1
    for i in range(len(expression._nodes)):
        if expression._nodes[i].op == SELECTOR:
            if selector >= 0:
                raise Error("An expression may contain at most one selector")
            selector = i
    var result = List[Expr]()
    if selector < 0:
        result.append(expression.copy())
        return result^
    ref node = expression._nodes[selector]
    for name in _matches(
        node.min_count, node.text2, node.integer, node.dtypes, columns
    ):
        var nodes = expression._nodes.copy()
        nodes[selector] = _node(COL, text=name)
        var output = expression._name
        if output.byte_length() == 0:
            output = apply_name_ops(node.text, name)
        result.append(Expr(nodes^, output))
    return result^


def expand_all(
    expressions: List[Expr], columns: List[Series]
) raises -> List[Expr]:
    var result = List[Expr]()
    for expression in expressions:
        for expanded in expand(expression, columns):
            result.append(expanded.copy())
    return result^


def selected_names(
    selector: Expr, columns: List[Series]
) raises -> List[String]:
    """The columns `selector` names among `columns`, for methods that take
    column names (drop, cast, fill_null, unpivot): a column, a list of
    columns, or any selector. Raises for an expression that computes
    something rather than naming columns."""
    var names = List[String]()
    for expanded in expand(selector, columns):
        if len(expanded._nodes) != 1 or expanded._nodes[0].op != COL:
            raise Error(
                "Expected column names or a selector, not an expression"
            )
        names.append(expanded._nodes[0].text)
    return names^
