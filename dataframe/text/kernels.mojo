"""String kernels over code points. Nulls propagate; payloads of null rows
are never read."""
from dataframe.text.bytes import _Bytes, _find_bytes, _same_bytes
from unicode_mojo.transform import slice_codepoints
from dataframe.storage.boolean import BoolColumn
from regex_mojo import Matcher, Regex, Template, escape
from dataframe.storage.string import StringColumn, StringBuilder
from dataframe.text.transform import transform_strings
from dataframe.expr import (
    Node,
    STR_LEN_CHARS,
    STR_LEN_BYTES,
    STR_UPPER,
    STR_LOWER,
    STR_STRIP,
    STR_STARTS_WITH,
    STR_ENDS_WITH,
    STR_CONTAINS,
    STR_EXTRACT,
    STR_ESCAPE_REGEX,
    STR_IS_IN,
    STR_LIKE,
    STR_REPLACE,
    STR_SLICE,
    STR_REVERSE,
    STR_PAD,
)
from dataframe.text.regex_adapter import (
    compile_pattern,
    is_literal_pattern,
    regex_contains,
    regex_extract,
    regex_replace,
)
from dataframe.series import Series
from dataframe.kernels.physical_input import _has_physical_storage
from dataframe.text.lengths import string_lengths
from dataframe.text.predicates import (
    decode_values,
    is_in_literals,
    slice_strings,
    string_contains,
    string_ends_with,
    string_like,
    string_starts_with,
)


def string_op(
    node: Node, input: Series, compiled: Optional[Regex] = None
) raises -> Series:
    if node.op == STR_LEN_BYTES:
        return string_lengths[False](input)
    if node.op == STR_LEN_CHARS:
        return string_lengths[True](input)
    if input.is_chunked():
        # Keep unsupported storage on the old error path before decoding.
        if node.op == STR_IS_IN and _has_physical_storage[StringColumn](input):
            return is_in_literals(input, decode_values(node.text))
        if node.op == STR_STARTS_WITH:
            return string_starts_with(input, node.text)
        if node.op == STR_ENDS_WITH:
            return string_ends_with(input, node.text)
        if node.op == STR_CONTAINS and node.integer == 0:
            return string_contains(input, node.text)
        return string_op(node, input.rechunk(), compiled)
    ref column = input._data[StringColumn]
    if node.op == STR_STRIP:
        return transform_strings[STR_STRIP](node, column)
    if node.op == STR_REVERSE:
        return transform_strings[STR_REVERSE](node, column)
    if node.op == STR_PAD:
        return transform_strings[STR_PAD](node, column)
    if node.op == STR_IS_IN:
        return is_in_literals(column, decode_values(node.text))
    # Predicates and slices over the raw bytes, on every worker (#374).
    if node.op == STR_STARTS_WITH:
        return string_starts_with(column, node.text)
    if node.op == STR_ENDS_WITH:
        return string_ends_with(column, node.text)
    if node.op == STR_CONTAINS:
        if node.integer == 0:
            return string_contains(column, node.text)
        var regex: Regex
        try:
            regex = compiled.value().copy() if compiled else compile_pattern(
                node.text, False
            )
        except e:
            if node.integer == 1:
                raise e^
            # strict=False: an invalid pattern gives null.
            var n = len(column)
            return Series(
                "",
                BoolColumn(
                    List[Bool](length=n, fill=False),
                    List[Bool](length=n, fill=False),
                ),
            )
        return regex_contains(column, regex)
    if node.op == STR_EXTRACT:
        return regex_extract(
            column,
            compiled.value().copy() if compiled else compile_pattern(
                node.text, False
            ),
            Int(node.integer),
        )
    if node.op == STR_REPLACE:
        # Replace a pattern without ASCII punctuation literally, and
        # then does not expand `$` references in the value.
        var literal = node.min_count == 1 or is_literal_pattern(node.text)
        var limit = Int(node.integer)
        if not literal and limit == 0:
            # The regex path treats n=0 as a request to replace the first match.
            limit = 1
        var regex = compiled.value().copy() if compiled else compile_pattern(
            node.text, literal
        )
        return regex_replace(
            column, regex, regex.template(node.text2, not literal), limit
        )
    if node.op == STR_LIKE:
        return string_like(column, node.text)
    if node.op == STR_SLICE and (
        column._is_view_storage() or len(column._bytes[]) <= 4_294_967_295
    ):
        return Series(
            "", slice_strings(column, Int(node.integer), node.min_count)
        )
    var n = len(column)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        valid.append(column._valid(i))
    var op = node.op
    if op == STR_STARTS_WITH or op == STR_ENDS_WITH or op == STR_CONTAINS:
        var flags = List[Bool](length=n, fill=False)
        for i in range(n):
            if valid[i]:
                var text = column._get(i)
                if op == STR_STARTS_WITH:
                    flags[i] = text.startswith(node.text)
                elif op == STR_ENDS_WITH:
                    flags[i] = text.endswith(node.text)
                else:
                    flags[i] = node.text in text
        return Series("", BoolColumn(flags, valid))
    var out = StringBuilder(n, column._value_bytes())
    for i in range(n):
        if not valid[i]:
            out.append_null()
            continue
        var text = String(column._get(i))
        if op == STR_ESCAPE_REGEX:
            out.append(escape(text))
        elif op == STR_UPPER:
            out.append(text.upper())
        elif op == STR_LOWER:
            out.append(text.lower())
        elif op == STR_SLICE:
            out.append(
                slice_codepoints(text, Int(node.integer), node.min_count)
            )
        else:
            raise Error("Unsupported string operation")
    return Series("", out^.finish())


def concat_strings(
    left: Series, right: Series, separator: String, skip_nulls: Bool = False
) raises -> Series:
    """Rows joined with the separator; a null side makes the row null, or
    with skip_nulls is left out (null only when both sides are)."""
    if left.is_chunked() or right.is_chunked():
        return concat_strings(
            left.rechunk(), right.rechunk(), separator, skip_nulls
        )
    ref a = left._data[StringColumn]
    ref b = right._data[StringColumn]
    if len(a) != len(b) and len(a) != 1 and len(b) != 1:
        raise Error("Incompatible expression lengths")
    var n = 0 if len(a) == 0 or len(b) == 0 else max(len(a), len(b))
    var out = StringBuilder(n)
    var a_rows = _Bytes(a)
    var b_rows = _Bytes(b)
    var delimiter = separator.as_bytes()
    for i in range(n):
        var x = 0 if len(a) == 1 else i
        var y = 0 if len(b) == 1 else i
        if a._valid(x) and b._valid(y):
            out._bytes.extend(a_rows.get(x))
            out._bytes.extend(delimiter)
            out._bytes.extend(b_rows.get(y))
            out._offsets.append(Int64(len(out._bytes)))
            out._push_bit(True)
        elif skip_nulls and a._valid(x):
            out.append(a._get(x))
        elif skip_nulls and b._valid(y):
            out.append(b._get(y))
        else:
            out.append_null()
    return Series("", out^.finish())


def _row_count(a: Int, b: Int) raises -> Int:
    """Rows of a two-input string operation: one input of length 1 is
    paired with every row of the other."""
    if a != b and a != 1 and b != 1:
        raise Error("Incompatible expression lengths")
    return 0 if a == 0 or b == 0 else max(a, b)


def string_match_rows(left: Series, right: Series, mode: Int) raises -> Series:
    """Each row's string tested against the same row's argument: mode 0
    starts with it, 1 ends with it, 2 contains it as text, 3 matches it as
    a regular expression (an invalid one raises), 4 likewise but an invalid
    pattern gives null. A null on either side gives null."""
    if left.is_chunked() or right.is_chunked():
        return string_match_rows(left.rechunk(), right.rechunk(), mode)
    ref a = left._data[StringColumn]
    ref b = right._data[StringColumn]
    var n = _row_count(len(a), len(b))
    var a_rows = _Bytes(a)
    var b_rows = _Bytes(b)
    var flags = List[Bool](length=n, fill=False)
    var valid = List[Bool](length=n, fill=False)
    # Patterns repeat across rows (a lookup column holds few distinct
    # values), so each distinct one is compiled once, with its own matcher.
    var compiled = Dict[String, Int]()
    var matchers = List[Matcher]()
    for i in range(n):
        var x = 0 if len(a) == 1 else i
        var y = 0 if len(b) == 1 else i
        if not a._valid(x) or not b._valid(y):
            continue
        var text = a_rows.get(x)
        var arg = b_rows.get(y)
        valid[i] = True
        if mode == 0:
            flags[i] = len(arg) <= len(text) and _same_bytes(
                text[: len(arg)], arg
            )
        elif mode == 1:
            flags[i] = len(arg) <= len(text) and _same_bytes(
                text[len(text) - len(arg) :], arg
            )
        elif mode == 2:
            flags[i] = _find_bytes(text, arg, 0) >= 0
        else:
            var pattern = String(StringSpan(unsafe_from_utf8=arg))
            var slot = compiled.get(pattern)
            if not slot:
                var regex: Regex
                try:
                    regex = Regex(pattern)
                except e:
                    if mode == 3:
                        raise Error("Invalid regular expression: " + String(e))
                    # strict=False: this row's invalid pattern gives null.
                    valid[i] = False
                    continue
                slot = len(matchers)
                compiled[pattern] = slot.value()
                matchers.append(Matcher(regex))
            flags[i] = matchers[slot.value()].is_match(text)
    return Series("", BoolColumn(flags, valid))


def string_replace_rows(
    input: Series, value: Series, pattern: String, literal: Bool, limit: Int
) raises -> Series:
    """Each row with its first `limit` matches of `pattern` (every match
    when negative) replaced by the same row's `value`. The pattern follows
    `str.replace`: plain text without ASCII punctuation, or `literal`, is
    matched as is and the value inserted unchanged; otherwise the value
    may name capture groups (`$1`, `${name}`). A null on either side gives
    null."""
    if input.is_chunked() or value.is_chunked():
        return string_replace_rows(
            input.rechunk(), value.rechunk(), pattern, literal, limit
        )
    ref a = input._data[StringColumn]
    ref b = value._data[StringColumn]
    var n = _row_count(len(a), len(b))
    var plain = literal or is_literal_pattern(pattern)
    var count = limit
    if not plain and count == 0:
        # The regex path treats n=0 as a request to replace the first match.
        count = 1
    var regex = compile_pattern(pattern, plain)
    var matcher = Matcher(regex)
    var a_rows = _Bytes(a)
    var b_rows = _Bytes(b)
    var out = StringBuilder(n, a._value_bytes())
    # A single value (a literal) is parsed once for every row.
    var shared: Optional[Template] = None
    if len(b) == 1 and b._valid(0):
        shared = regex.template(
            String(StringSpan(unsafe_from_utf8=b_rows.get(0))), not plain
        )
    for i in range(n):
        var x = 0 if len(a) == 1 else i
        var y = 0 if len(b) == 1 else i
        if not a._valid(x) or not b._valid(y):
            out.append_null()
            continue
        if shared:
            _ = matcher.replace(
                a_rows.get(x), shared.value(), count, out._bytes
            )
        else:
            var template = regex.template(
                String(StringSpan(unsafe_from_utf8=b_rows.get(y))), not plain
            )
            _ = matcher.replace(a_rows.get(x), template, count, out._bytes)
        out._offsets.append(Int64(len(out._bytes)))
        out._push_bit(True)
    return Series("", out^.finish())
