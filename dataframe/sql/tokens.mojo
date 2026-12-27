# SPDX-License-Identifier: MIT
# Ported from Quixote (https://quixote.sh), src/sql/parser.cc.
# Copyright (c) 2026 Kenn Software, Inc. See THIRD_PARTY_NOTICES.md.
"""Split SQL text into tokens, and report errors by line and column."""

comptime END = 0
comptime WORD = 1
comptime QUOTED = 2
comptime NUMBER = 3
comptime TEXT = 4
comptime SYMBOL = 5
comptime PARAMETER = 6


struct Token(Copyable):
    """One token. `text` is the name, symbol or number as written, or a
    string's value without its quotes, or for a parameter (`?` or `$2`) the
    number of the value it stands for, counted from 1; `word` is an unquoted
    name in lower case, which is how keywords are recognized, and empty
    otherwise."""

    var kind: Int
    var text: String
    var word: String
    var start: Int
    """Offset of the token's first byte in the SQL text."""
    var end: Int

    def __init__(
        out self,
        kind: Int,
        var text: String,
        start: Int,
        end: Int,
        var word: String = "",
    ):
        self.kind = kind
        self.text = text^
        self.word = word^
        self.start = start
        self.end = end


def sql_error(sql: String, at: Int, message: String) -> Error:
    """An error naming the line and column of byte `at`, with that line of the
    query and a mark under the position. Columns count characters from 1."""
    var bytes = sql.as_bytes()
    var line = 1
    var start = 0
    var limit = min(at, len(bytes))
    for i in range(limit):
        if bytes[i] == UInt8(ord("\n")):
            line += 1
            start = i + 1
    var column = 1
    var pad = String("")
    for i in range(start, limit):
        # Continuation bytes belong to the character before them.
        if (bytes[i] & 0xC0) != 0x80:
            column += 1
            pad += "\t" if bytes[i] == UInt8(ord("\t")) else " "
    var stop = start
    while stop < len(bytes) and bytes[stop] != UInt8(ord("\n")):
        stop += 1
    return Error(
        "SQL error at line "
        + String(line)
        + ", column "
        + String(column)
        + ": "
        + message
        + "\n  "
        + String(sql[byte=start:stop])
        + "\n  "
        + pad
        + "^"
    )


def _is_space(c: UInt8) -> Bool:
    return c == 32 or (c >= 9 and c <= 13)


def _is_digit(c: UInt8) -> Bool:
    return c >= 48 and c <= 57


def _starts_name(c: UInt8) -> Bool:
    """Letters, underscore, and every byte of a non-ASCII character."""
    return (
        (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 95 or c >= 128
    )


def _continues_name(c: UInt8) -> Bool:
    return _starts_name(c) or _is_digit(c) or c == UInt8(ord("$"))


def _byte_at(sql: String, at: Int) -> UInt8:
    """The byte at `at`, or 0 past the end."""
    var bytes = sql.as_bytes()
    return bytes[at] if at < len(bytes) else 0


def tokenize(sql: String) raises -> List[Token]:
    """The tokens of `sql`, ending with one END token. Comments and white
    space separate tokens and are dropped."""
    var tokens = List[Token]()
    var bytes = sql.as_bytes()
    var size = len(bytes)
    var i = 0
    # How many `?` have been read, and where the first `?` and the first
    # `$1` are (-1 for none): a query uses one way of writing parameters.
    var unnumbered = 0
    var first_unnumbered = -1
    var first_numbered = -1

    while i < size:
        var c = bytes[i]
        if _is_space(c):
            i += 1
            continue
        if c == UInt8(ord("-")) and _byte_at(sql, i + 1) == c:
            while i < size and bytes[i] != UInt8(ord("\n")):
                i += 1
            continue
        if c == UInt8(ord("/")) and _byte_at(sql, i + 1) == UInt8(ord("*")):
            i = _skip_block_comment(sql, i)
            continue
        var start = i
        if c == UInt8(ord("'")) or c == UInt8(ord('"')):
            var value = String("")
            var run = i + 1
            i += 1
            while True:
                if i >= size:
                    raise sql_error(
                        sql,
                        start,
                        "this string has no closing quote" if c
                        == UInt8(ord("'")) else (
                            "this quoted name has no closing quote"
                        ),
                    )
                if bytes[i] != c:
                    i += 1
                    continue
                # A doubled quote stands for one quote character.
                var doubled = _byte_at(sql, i + 1) == c
                value += String(sql[byte = run : i + Int(doubled)])
                i += 1 + Int(doubled)
                run = i
                if not doubled:
                    break
            if c == UInt8(ord('"')) and value.byte_length() == 0:
                raise sql_error(sql, start, "a quoted name cannot be empty")
            var kind = TEXT if c == UInt8(ord("'")) else QUOTED
            tokens.append(Token(kind, value^, start, i))
            continue
        if _is_digit(c) or (
            c == UInt8(ord(".")) and _is_digit(_byte_at(sql, i + 1))
        ):
            while _is_digit(_byte_at(sql, i)):
                i += 1
            if _byte_at(sql, i) == UInt8(ord(".")):
                i += 1
                while _is_digit(_byte_at(sql, i)):
                    i += 1
            if _byte_at(sql, i) == UInt8(ord("e")) or _byte_at(sql, i) == UInt8(
                ord("E")
            ):
                i += 1
                if _byte_at(sql, i) == UInt8(ord("+")) or _byte_at(
                    sql, i
                ) == UInt8(ord("-")):
                    i += 1
                if not _is_digit(_byte_at(sql, i)):
                    raise sql_error(
                        sql, start, "this number's exponent has no digits"
                    )
                while _is_digit(_byte_at(sql, i)):
                    i += 1
            if _starts_name(_byte_at(sql, i)):
                raise sql_error(
                    sql, start, "a number cannot be followed by a letter"
                )
            tokens.append(Token(NUMBER, String(sql[byte=start:i]), start, i))
            continue
        if _starts_name(c):
            while _continues_name(_byte_at(sql, i)):
                i += 1
            var text = String(sql[byte=start:i])
            var word = text.lower()
            tokens.append(Token(WORD, text^, start, i, word^))
            continue
        var width = _symbol_width(c, _byte_at(sql, i + 1), _byte_at(sql, i + 2))
        if width == 0 and c == UInt8(ord("?")):
            # The n-th `?` in the text stands for the n-th value.
            i += 1
            unnumbered += 1
            if first_unnumbered < 0:
                first_unnumbered = start
            tokens.append(Token(PARAMETER, String(unnumbered), start, i))
            continue
        if width == 0 and c == UInt8(ord("$")):
            i += 1
            while _is_digit(_byte_at(sql, i)):
                i += 1
            if i == start + 1:
                raise sql_error(
                    sql,
                    start,
                    "named parameters such as $name are not supported yet;"
                    " write ? or $1",
                )
            # At most 6 digits, so the number always fits an Int.
            var digits = String(sql[byte = start + 1 : i])
            if i - start > 7 or Int(digits) == 0:
                raise sql_error(
                    sql, start, "parameters are numbered from $1 to $999999"
                )
            if _starts_name(_byte_at(sql, i)):
                raise sql_error(
                    sql,
                    start,
                    "a parameter's number cannot be followed by a letter",
                )
            if first_numbered < 0:
                first_numbered = start
            tokens.append(Token(PARAMETER, String(Int(digits)), start, i))
            continue
        if width == 0:
            raise sql_error(
                sql,
                start,
                "unexpected character '" + String(sql[byte = i : i + 1]) + "'",
            )
        i += width
        tokens.append(Token(SYMBOL, String(sql[byte=start:i]), start, i))
    if first_unnumbered >= 0 and first_numbered >= 0:
        # `?` counts the parameters before it and `$2` names one, so a query
        # with both would leave it unclear which value a `?` takes.
        raise sql_error(
            sql,
            max(first_unnumbered, first_numbered),
            "a query writes its parameters as ? or as $1, $2, not both",
        )
    tokens.append(Token(END, "", size, size))
    return tokens^


def _skip_block_comment(sql: String, start: Int) raises -> Int:
    """The offset after the comment opening at `start`. Comments nest."""
    var bytes = sql.as_bytes()
    var slash = UInt8(ord("/"))
    var star = UInt8(ord("*"))
    var depth = 0
    var i = start
    while i + 1 < len(bytes):
        if bytes[i] == slash and bytes[i + 1] == star:
            depth += 1
            i += 2
        elif bytes[i] == star and bytes[i + 1] == slash:
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    raise sql_error(sql, start, "this comment is never closed")


def _symbol_width(a: UInt8, b: UInt8, c: UInt8) -> Int:
    """Bytes in the operator or punctuation that starts with `a`; 0 if none."""
    if a == UInt8(ord("!")) and b == UInt8(ord("~")):
        return 3 if c == UInt8(ord("*")) else 2
    for pair in ["<=", ">=", "<>", "!=", "||", "::", "~*", "//"]:
        var both = pair.as_bytes()
        if both[0] == a and both[1] == b:
            return 2
    for symbol in "+-*/%<>=~(),.;[]".as_bytes():
        if symbol == a:
            return 1
    return 0
