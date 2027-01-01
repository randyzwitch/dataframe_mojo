"""Compute literal predicates on UTF-8 and binary storage for filters and Boolean features."""
from regex_mojo import escape
from dataframe.text.regex_adapter import is_literal_pattern
from .row_text import _bounded_strings
from .regex_replacement import (
    RegexReplacement,
    ReplacedStrings,
    replacement_template,
)
from dataframe.storage.string import StringBuilder
from dataframe.storage.nested import ListColumn, StructColumn
from dataframe.expr import (
    STR_SPLIT,
    STR_REPLACE,
    STR_REPLACE_ROWS,
    STR_EXTRACT,
    STR_EXTRACT_ALL,
    STR_EXTRACT_GROUPS,
)
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from dataframe import (
    BoolColumn,
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.text.binary_ops import _pattern
from dataframe.expr import (
    BIN_CONTAINS,
    BIN_STARTS_WITH,
    BIN_ENDS_WITH,
    COL,
    NOT,
    LIT_STRING,
    EQ,
    NE,
    LT,
    LE,
    GT,
    GE,
    EQ_MISSING,
    NE_MISSING,
    STR_IS_IN,
    STR_CONTAINS_ANY,
    STR_FIND,
    STR_COUNT_MATCHES,
    STR_CONTAINS,
    STR_STARTS_WITH,
    STR_ENDS_WITH,
)
from dataframe.lazy import FILTER, SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.utf8_literal_predicate import utf8_literal_flags
from .accelerator.gpu.regex_program import (
    regex_flags,
    regex_captures,
    regex_matches,
)
from .regex_program import regex_program_bytes, fixed_regex_bytes
from .accelerator.gpu.regex_program import (
    VARIABLE_ARMS,
    PREFIX_ARMS,
    ARM_COUNT,
    LONG_REPEAT,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection import compact_row_flags, gather_row_tickets
from .row_selection_layout import row_scan_frame, gather_supported
from .text_windows import (
    TextWindow,
    REGEX_MATCHES_WINDOW,
    UTF8_FILTER_WINDOW,
    text_windows,
)


@fieldwise_init
struct LiteralFilter(Copyable, Movable):
    var column: String
    var literal: List[UInt8]
    var binary: Bool
    var options: UInt32
    var project: Bool
    var sources: List[String]
    var outputs: List[String]
    var extraction: Int
    var capture: String
    var regex_program: Bool
    var first_group: Int
    var capture_names: List[String]
    var replacement: Optional[RegexReplacement]

    def all_matches(self) -> Bool:
        return self.regex_program and self.extraction in [
            STR_EXTRACT_ALL,
            STR_SPLIT,
            STR_REPLACE,
        ]

    def result_words(self) -> Int:
        if self.replacement:
            return 1 + 2 * len(self.replacement.value().groups)
        return 2 * len(self.capture_names) if self.capture_names else 1


def _terminal_group(
    pattern: String, start: Int, mut needle: List[UInt8]
) -> Int:
    # Only the entire match matters to find, contains and count. With no
    # suffix a greedy group never needs to give back a partial repetition.
    var raw = pattern.as_bytes()
    var end = len(raw) - 2
    if end <= start + 1 or raw[end] != 41 or raw[end + 1] != 43:
        return -1
    var begin = start + 1
    if begin + 1 < end and raw[begin] == 63 and raw[begin + 1] == 58:
        begin += 2
    if begin == end:
        return -1
    for i in range(begin, end):
        if Int(raw[i]) in [
            94,
            36,
            42,
            63,
            40,
            41,
            91,
            93,
            123,
            125,
            124,
            92,
            46,
            43,
        ]:
            return -1
    var width = end - begin
    needle.append(UInt8(start + width))
    needle.append(UInt8(width))
    for i in range(start):
        needle.append(raw[i])
    for i in range(begin, end):
        needle.append(raw[i])
    return 3


def _put_pair(mut encoded: List[UInt8], value: Int):
    encoded.append(UInt8(value))
    encoded.append(UInt8(value >> 8))


def _character_class(pattern: String, mut needle: List[UInt8]) -> Int:
    """Compile one scalar class between literals with the CPU regex parser."""
    from regex_mojo.syntax import (
        parse,
        NODE_CLASS,
        NODE_CONCAT,
        NODE_LITERAL,
        NODE_LOOK,
        NODE_REPEAT,
        LOOK_START_TEXT,
        LOOK_END_TEXT,
    )
    from unicode_mojo.utf8 import unsafe_append_codepoint

    try:
        var tree = parse(pattern)
        var root = tree.root
        var concat = tree.kind[root] == NODE_CONCAT
        var nodes = tree.count[root] if concat else 1
        var literals = List[UInt8]()
        var flags = UInt8(0)
        var prefix = -1
        var bitmap = List[UInt8](length=16, fill=0)
        var intervals = List[UInt8]()
        var lower = 1
        var upper = 1
        for i in range(nodes):
            var node = tree.kid(root, i) if concat else root
            var kind = tree.kind[node]
            if kind == NODE_LITERAL:
                unsafe_append_codepoint(literals, tree.a[node])
                continue
            if kind == NODE_LOOK:
                if i == 0 and tree.a[node] == Int(LOOK_START_TEXT):
                    flags |= 2
                elif i == nodes - 1 and tree.a[node] == Int(LOOK_END_TEXT):
                    flags |= 4
                else:
                    return -1
                continue
            if prefix >= 0:
                return -1
            if kind == NODE_REPEAT:
                lower = tree.a[node]
                upper = tree.b[node]
                # Every match must advance. Bound finite repeats to cap
                # the work of retrying a suffix from overlapping starts.
                if lower < 1 or lower > 256 or upper > 256:
                    return -1
                if upper < 0:
                    upper = 0
                if upper != 1:
                    flags |= 1
                if not tree.greedy[node]:
                    flags |= 16
                node = tree.kid(node, 0)
            if tree.kind[node] != NODE_CLASS:
                return -1
            prefix = len(literals)
            ref ranges = tree.classes[tree.a[node]]
            if not ranges or len(ranges) > 2 * 4096:
                return -1
            # The parser supplies sorted, disjoint inclusive intervals.
            # Never expand a Unicode property into individual scalars.
            for j in range(0, len(ranges), 2):
                var begin = Int(ranges[j])
                var last = Int(ranges[j + 1])
                for cp in range(begin, min(128, last + 1)):
                    bitmap[cp >> 3] |= UInt8(1) << UInt8(cp & 7)
                if last >= 128:
                    for limit in [max(begin, 128), last]:
                        _put_pair(intervals, limit)
                        intervals.append(UInt8(limit >> 16))
        if prefix < 0 or prefix > 255:
            return -1
        # Mode 3 with zero atom width is distinct from a nonempty group.
        # Leave the 19-byte header unchanged for plain ASCII and +.
        if intervals or lower != 1 or upper > 1 or flags & 16:
            flags |= 8
        needle.append(UInt8(prefix))
        needle.append(0)
        needle.append(flags)
        needle.extend(bitmap^)
        if flags & 8:
            _put_pair(needle, lower)
            _put_pair(needle, upper)
            _put_pair(needle, len(intervals) // 6)
            needle.extend(intervals^)
        needle.extend(literals^)
        return 3
    except:
        # Keep malformed patterns on the CPU for its strict/null handling.
        return -1


def _simple_regex(pattern: String, mut needle: List[UInt8]) -> Int:
    """Literal (0), dot (1), scalar run (2), group run or class (3) or unsupported (-1)."""
    if pattern.byte_length() > 256:
        return -1
    if "[" in pattern or "\\" in pattern:
        return _character_class(pattern, needle)
    var raw = pattern.as_bytes()
    var kind = 0
    var cut = 0
    var atom = 0
    for i in range(len(raw)):
        var byte = Int(raw[i])
        if byte == 40 and kind == 0:
            return _terminal_group(pattern, i, needle)
        if byte == 46 or byte == 43:
            if kind != 0 or (byte == 43 and i == 0):
                return -1
            cut = i
            kind = 1 if byte == 46 else 2
            if byte == 43:
                var begin = i - 1
                while begin > 0 and (raw[begin] & 0xC0) == 0x80:
                    begin -= 1
                atom = i - begin
        elif byte in [94, 36, 42, 63, 40, 41, 91, 93, 123, 125, 124, 92]:
            return -1
    if kind == 0:
        return 0
    # For a+aab the required prefix is aaa, followed by any additional
    # a's and then b. This removes the need to backtrack on the GPU.
    var tail = cut + 1
    if atom:
        while tail + atom <= len(raw):
            var same = True
            for j in range(atom):
                if raw[tail + j] != raw[cut - atom + j]:
                    same = False
                    break
            if not same:
                break
            tail += atom
    needle.append(UInt8(tail - 1))
    needle.append(UInt8(atom))
    for i in range(len(raw)):
        if i != cut:
            needle.append(raw[i])
    return kind


def _literal_capture(
    literal: String, groups: Bool, mut needle: List[UInt8]
) -> Optional[String]:
    """Keep the one-word fast path for identical match bytes."""
    var opened = False
    var closed = False
    var captured = List[UInt8]()
    for byte in literal.as_bytes():
        if groups:
            if byte == 40 and not opened:
                opened = True
                continue
            if byte == 41 and opened and not closed:
                closed = True
                continue
            needle.append(byte)
            if opened and not closed:
                captured.append(byte)
        if Int(byte) in [
            46,
            94,
            36,
            42,
            43,
            63,
            40,
            41,
            91,
            93,
            123,
            125,
            124,
            92,
        ]:
            return None
    if groups:
        if not closed or not captured:
            return None
        return String(unsafe_from_utf8=Span(captured))
    return String()


def plan_utf8_filter(region: LazyFrame) raises -> Optional[LiteralFilter]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) not in [2, 3]
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref selection = nodes[1]
    var project = len(nodes) == 2 and selection.kind == SELECT
    if (
        (not project and selection.kind != FILTER)
        or selection.left != 0
        or len(selection.exprs) != 1
    ):
        return None
    ref expr = selection.exprs[0]._nodes
    if len(expr) < 2 or len(expr) > 4 or expr[0].op != COL:
        return None
    var at = len(expr) - 1
    var invert = expr[at].op == NOT
    if invert:
        if expr[at].left != at - 1:
            return None
        at -= 1
    ref op = expr[at]
    if op.left != 0:
        return None
    var mode: Int
    var missing = False
    # Inspect packed bytes in place before allocating the bounded needle.
    var row_replace = at == 2 and op.op == STR_REPLACE_ROWS
    ref literal = expr[1 if at == 2 and not row_replace else at].text
    var binary = False
    var extraction = 0
    var capture = String()
    var regex_program = False
    var first_group = 0
    var capture_names = List[String]()
    var replacement = Optional[RegexReplacement]()
    var needle = List[UInt8]()
    if at == 2 and not row_replace:
        if (
            op.right != 1
            or expr[1].op != LIT_STRING
            or op.op not in [EQ, NE, LT, LE, GT, GE, EQ_MISSING, NE_MISSING]
        ):
            return None
        missing = op.op == EQ_MISSING or op.op == NE_MISSING
        invert = invert != (op.op == NE or op.op == NE_MISSING)
        mode = (op.op if op.op in [LT, LE, GT, GE] else EQ) << 8
    elif at == 1 and op.op in [BIN_STARTS_WITH, BIN_ENDS_WITH, BIN_CONTAINS]:
        binary = True
        mode = (
            0 if op.op
            == BIN_STARTS_WITH else 1 if op.op
            == BIN_ENDS_WITH else 2
        )
    elif (at == 1 and op.op == STR_REPLACE) or row_replace:
        if row_replace and (op.right != 1 or expr[1].op != COL):
            return None
        if (
            not project
            or invert
            or literal.byte_length() > 256
            or op.text2.byte_length() > 256
        ):
            return None
        var plain = op.min_count == 1 or is_literal_pattern(literal)
        if (plain and literal) or (not plain and op.integer > 1):
            # Keep the existing nonempty literal path and CPU binding errors.
            return None
        needle = regex_program_bytes(literal)
        if not needle:
            return None
        try:
            replacement = replacement_template(
                literal, op.text2, plain, Int(op.integer), needle
            )
        except:
            return None
        extraction = STR_REPLACE
        mode = STR_REPLACE << 8
        regex_program = True
    elif at == 1 and op.op == STR_SPLIT:
        if not project or invert or literal.byte_length() > 256:
            return None
        var is_literal = op.min_count == 0
        if is_literal and (
            not literal or (literal.byte_length() == 1 and not op.integer)
        ):
            # The empty literal is an error. Keep the ASCII delimiter kernel.
            return None
        extraction = STR_SPLIT
        mode = (STR_SPLIT << 8) | Int(op.integer) | (2 * Int(is_literal))
        if not literal:
            # Empty regex splitting returns code points, even for newlines.
            extraction = STR_EXTRACT_ALL
            needle = regex_program_bytes("(?s).")
        else:
            needle = regex_program_bytes(
                escape(literal) if is_literal else literal
            )
        if not needle:
            return None
        regex_program = True
    elif at == 1 and op.op in [
        STR_EXTRACT,
        STR_EXTRACT_ALL,
        STR_EXTRACT_GROUPS,
    ]:
        if not project or invert or literal.byte_length() > 256:
            return None
        var simple = Optional[String]()
        if literal and (op.op != STR_EXTRACT or op.integer == 0):
            simple = _literal_capture(
                literal, op.op == STR_EXTRACT_GROUPS, needle
            )
        if simple:
            capture = simple.take()
        else:
            needle = regex_program_bytes(literal, capture_names)
            if not needle:
                return None
            regex_program = True
            if op.op == STR_EXTRACT_ALL:
                capture_names = List[String]()
            elif op.op == STR_EXTRACT:
                if op.integer < 0 or op.integer > Int64(len(capture_names)):
                    return None
                first_group = Int(op.integer)
                capture_names = [String()]
            else:
                if not capture_names:
                    return None
                first_group = 1
        extraction = op.op
        mode = (
            STR_COUNT_MATCHES if extraction == STR_EXTRACT_ALL else STR_FIND
        ) << 8
    elif at == 1 and (
        op.op in [STR_FIND, STR_COUNT_MATCHES]
        or (op.op == STR_CONTAINS and (op.integer == 1 or op.integer == 2))
    ):
        if op.op != STR_CONTAINS and (not project or invert):
            return None
        mode = op.op << 8
        if op.op == STR_CONTAINS or op.integer == 0:
            var kind = _simple_regex(literal, needle)
            if kind < 0:
                needle = regex_program_bytes(literal)
                if needle:
                    regex_program = True
                else:
                    # A fixed repeat can exceed the program limit yet
                    # still fit the literal kernel. Never fold captures.
                    needle = fixed_regex_bytes(literal, regex_program)
                    if not needle:
                        return None
                    if not regex_program and op.op == STR_CONTAINS:
                        mode = 2
            elif op.op == STR_CONTAINS and kind == 0:
                mode = 2
            else:
                mode |= kind
        elif op.integer != 1:
            return None
    elif at == 1 and op.op == STR_CONTAINS_ANY:
        # An empty set is a binding error. A set containing "" is encoded
        # as "0:" and matches every present row, including an empty row.
        if literal.byte_length() == 0 or (op.integer != 0 and op.integer != 1):
            return None
        mode = (STR_CONTAINS_ANY << 8) | Int(op.integer)
    elif at == 1 and op.op == STR_IS_IN:
        # The CPU stores membership literals as repeated byte lengths
        # and payloads. Bound the complete encoded set, including prefixes.
        mode = STR_IS_IN << 8
    elif (
        at == 1
        and op.op in [STR_STARTS_WITH, STR_ENDS_WITH, STR_CONTAINS]
        and (op.op != STR_CONTAINS or op.integer == 0)
    ):
        mode = 0 if op.op == STR_STARTS_WITH else (
            1 if op.op == STR_ENDS_WITH else 2
        )
    else:
        return None
    # Binary nodes store two hex characters per byte. Bound before
    # decoding and keep the needle as bytes, even for invalid UTF-8.
    if len(literal.as_bytes()) > (512 if binary else 256):
        return None
    var frame = row_scan_frame(region, 0)
    ref name = expr[0].text
    if frame.height() >= Int(Int32.max) or name not in frame.columns():
        return None
    if capture_names and frame.height() > Int(Int32.max) // (
        2 * len(capture_names)
    ):
        return None
    if row_replace:
        ref value_name = expr[1].text
        if value_name not in frame.columns():
            return None
        var values = frame.column(value_name)
        if not _bounded_strings(values, 256):
            return None
        try:
            replacement.value().bind_values(values, value_name, needle)
        except:
            return None
    if replacement and frame.height() > Int(Int32.max) // (
        1 + len(replacement.value().groups)
    ):
        return None
    var source = frame.column(name)
    if source.dtype() != (DataType.BINARY if binary else DataType.STRING):
        return None
    for part in source.chunks():
        if not part._data.isa[StringColumn]():
            return None
        ref text = part._data[StringColumn]
        if (
            text._is_view_storage()
            or text._codes
            or text._offsets.repeats()
            or text._bits.repeats()
            or text._bytes.repeats()
        ):
            return None
        if (extraction or op.op in [STR_FIND, STR_COUNT_MATCHES]) and len(part):
            # A nonempty match starts strictly before the end of the row,
            # reserving UInt32.max for a miss. Empty counts need one extra
            # boundary. Only inspect individual widths for very large spans.
            var limit = Int(UInt32.max)
            if regex_program:
                # A match at the final boundary and an empty-success
                # state must both fit alongside the failure sentinel.
                limit -= 2
            elif op.op == STR_COUNT_MATCHES and len(literal.as_bytes()) == 0:
                limit -= 1
            var offsets = text.unsafe_offsets().unsafe_offset(
                text.validity_offset()
            )
            if offsets[unsafe_offset=len(part)] - offsets[] > Int64(limit):
                for i in range(len(part)):
                    var width = (
                        offsets[unsafe_offset=i + 1] - offsets[unsafe_offset=i]
                    )
                    if width > Int64(limit):
                        return None
    var sources = List[String]()
    var outputs = List[String]()
    if project:
        outputs.append(selection.exprs[0]._name.copy())
    elif len(nodes) == 3:
        ref root = nodes[2]
        if root.kind != SELECT or root.left != 1 or not root.exprs:
            return None
        for item in root.exprs:
            if (
                len(item._nodes) != 1
                or item._nodes[0].op != COL
                or item._name in outputs
            ):
                return None
            sources.append(item._nodes[0].text.copy())
            outputs.append(item._name.copy())
    else:
        sources = frame.columns()
        outputs = sources.copy()
    if not project and not gather_supported(frame, sources):
        return None
    if binary:
        needle = _pattern(literal)
    else:
        if extraction != STR_EXTRACT_GROUPS and not needle:
            needle.extend(literal.as_bytes())
    return LiteralFilter(
        name.copy(),
        needle^,
        binary,
        UInt32(mode + 4 * Int(invert) + 128 * Int(missing)),
        project,
        sources^,
        outputs^,
        extraction,
        capture^,
        regex_program,
        first_group,
        capture_names^,
        replacement^,
    )


def literal_key(plan: LiteralFilter) -> String:
    if plan.replacement:
        return (
            (
                String(
                    "utf8_replace_rows:v1:words="
                ) if plan.replacement.value().value_column else String(
                    "utf8_replace:v1:words="
                )
            )
            + String(plan.result_words())
            + ":states="
            + String(Int(plan.literal[0]))
            + ":bytes="
            + String(len(plan.literal))
            + ":limit="
            + String(plan.replacement.value().limit)
        )
    if plan.capture_names:
        return (
            String("utf8_captures:v1:op=")
            + String(plan.extraction)
            + ":first="
            + String(plan.first_group)
            + ":fields="
            + String(len(plan.capture_names))
            + ":states="
            + String(Int(plan.literal[0]))
            + ":bytes="
            + String(len(plan.literal))
        )
    if plan.regex_program:
        if not plan.literal[0]:
            var mode = Int(plan.literal[1])
            var copies = Int(plan.literal[3]) + 1
            if mode & LONG_REPEAT:
                copies += Int(plan.literal[len(plan.literal) - 1]) << 8
            if mode & VARIABLE_ARMS:
                return (
                    String("utf8_variable_choice:v1:")
                    + String(plan.options)
                    + ":arms="
                    + String(mode & ARM_COUNT)
                    + ":min="
                    + String(Int(plan.literal[4]) + 1)
                    + ":max="
                    + String(Int(plan.literal[2]) + 1)
                    + ":repeat="
                    + String(copies)
                    + ":prefix="
                    + String(Int(Bool(mode & PREFIX_ARMS)))
                    + ":bytes="
                    + String(len(plan.literal))
                    + (":select" if plan.project else ":filter")
                )
            return (
                String("utf8_repeat_choice:v1:")
                + String(plan.options)
                + ":arms="
                + String(mode & ARM_COUNT)
                + ":width="
                + String(1 + Int(plan.literal[2]))
                + ":repeat="
                + String(copies)
                + (":select" if plan.project else ":filter")
            )
        return (
            (
                String("utf8_matches:v1:") if plan.all_matches() else String(
                    "utf8_program:v1:"
                )
            )
            + String(plan.options)
            + ":states="
            + String(Int(plan.literal[0]))
            + ":bytes="
            + String(len(plan.literal))
            + (":select" if plan.project else ":filter")
        )
    if plan.extraction:
        return (
            String("utf8_extract:v1:")
            + String(plan.extraction)
            + ":width="
            + String(len(plan.literal))
        )
    var op = Int(plan.options >> 8)
    if op in [STR_CONTAINS, STR_FIND, STR_COUNT_MATCHES] and (plan.options & 3):
        if (plan.options & 3) == 3 and plan.literal[1] == 0:
            if plan.literal[2] & 8:
                var key = String("utf8_scalar_class:v1:") + String(plan.options)
                # Include the repeat bounds and range count separately
                # from the total size of the encoded pattern.
                for i in range(19, 25, 2):
                    key += ":" + String(
                        Int(plan.literal[i]) + (Int(plan.literal[i + 1]) << 8)
                    )
                return (
                    key
                    + ":flags="
                    + String(Int(plan.literal[2]))
                    + ":prefix="
                    + String(Int(plan.literal[0]))
                    + ":width="
                    + String(len(plan.literal))
                    + (":select" if plan.project else ":filter")
                )
            return (
                String("utf8_class:v1:")
                + String(plan.options)
                + ":flags="
                + String(Int(plan.literal[2]))
                + ":prefix="
                + String(Int(plan.literal[0]))
                + ":width="
                + String(len(plan.literal))
                + (":select" if plan.project else ":filter")
            )
        return (
            (
                String("utf8_group:v1:atom=")
                + String(Int(plan.literal[1]))
                + ":" if (plan.options & 3)
                == 3 else String("utf8_regex:v1:")
            )
            + String(plan.options)
            + ":width="
            + String(len(plan.literal))
            + (":select" if plan.project else ":filter")
        )
    if op in [STR_CONTAINS_ANY, STR_FIND, STR_COUNT_MATCHES]:
        return (
            (
                String("utf8_contains_any:v1:") if op
                == STR_CONTAINS_ANY else String("utf8_occurrences:v1:")
            )
            + String(plan.options)
            + ":width="
            + String(len(plan.literal))
        )
    if plan.binary:
        return (
            (
                "binary_literal_bool:v1:" if plan.project else "binary_literal:v1:"
            )
            + String(plan.options)
            + ":width="
            + String(len(plan.literal))
        )
    return (
        ("utf8_literal_bool:v1:" if plan.project else "utf8_literal:v1:")
        + String(plan.options)
        + ":width="
        + String(len(plan.literal))
    )


@fieldwise_init
struct _TextFlags(Movable):
    # Buffers and the query charge live through the last consumer.
    var starts: DeviceBuffer[DType.int64]
    var data: DeviceBuffer[DType.uint8]
    var valid: DeviceBuffer[DType.uint8]
    var needle: DeviceBuffer[DType.uint8]
    var flags: DeviceBuffer[DType.uint32]
    var reservation: _NativeReservation


def _flag_layout(
    column: StringColumn, plan: LiteralFilter, row_start: Int, rows: Int
) raises -> Tuple[Int, Int, Int, Int, Int]:
    # Preflight and submission must agree on every byte, including
    # placeholders for empty strings and absent validity buffers.
    if row_start < 0 or rows <= 0 or rows > len(column) - row_start:
        raise Error("Invalid text flag window")
    var offset = column.validity_offset() + row_start
    var offsets = column.unsafe_offsets().unsafe_offset(offset)
    var first = Int(offsets[])
    var last = Int(offsets[unsafe_offset=rows])
    if first < 0 or last < first or last > len(column._bytes):
        raise Error("Invalid UTF-8 offset range")
    var count = last - first
    var bit = offset % 8
    var bitmap = (rows + bit + 7) // 8 if len(column._bits) else 0
    var literal = Span(plan.literal)
    var units = checked_add(rows, count) if plan.all_matches() else rows
    var words = checked_mul(units, plan.result_words())
    var total = checked_add(checked_mul(rows + 1, 8), checked_mul(words, 4))
    total = checked_add(
        total,
        checked_add(
            max(1, count), checked_add(max(1, bitmap), max(1, len(literal)))
        ),
    )
    return (first, count, bitmap, words, total)


def _enqueue_flags(
    scope: Scope,
    column: StringColumn,
    plan: LiteralFilter,
    mut times: HandoffTimings,
    row_start: Int,
    row_count: Int,
    *,
    reuse: Optional[DeviceBuffer[DType.uint32]] = None,
) raises -> _TextFlags:
    comptime if not METAL_TARGET:
        raise Error("UTF-8 filtering requires Metal")
    else:
        var rows = row_count
        var started = Int(perf_counter_ns())
        var first, count, bitmap, words, total = _flag_layout(
            column, plan, row_start, rows
        )
        if reuse:
            if len(reuse.value()) != words:
                raise Error("Invalid text flag slot")
            # The caller owns and accounts for the shared flag buffer.
            total -= 4 * words
        var offset = column.validity_offset() + row_start
        var offsets = column.unsafe_offsets().unsafe_offset(offset)
        var bit = offset % 8
        var literal = Span(plan.literal)
        var staging = checked_mul(words, 4) if plan.project else 0
        var reservation = _NativeReservation(
            scope, checked_add(total, staging), owned=total, staging=staging
        )
        var ctx = scope.context()
        var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var data = ctx.enqueue_create_buffer[DType.uint8](max(1, count))
        var valid = ctx.enqueue_create_buffer[DType.uint8](max(1, bitmap))
        var needle = ctx.enqueue_create_buffer[DType.uint8](
            max(1, len(literal))
        )
        var flags = (
            reuse.value().copy() if reuse else ctx.enqueue_create_buffer[
                DType.uint32
            ](words)
        )
        try:
            ctx.enqueue_copy(starts, offsets)
            if count:
                ctx.enqueue_copy(
                    data, column.unsafe_bytes().unsafe_offset(first)
                )
            if bitmap:
                ctx.enqueue_copy(
                    valid, column.unsafe_validity().unsafe_offset(offset // 8)
                )
            if len(literal):
                ctx.enqueue_copy(needle, literal.unsafe_ptr())
            scope.record_upload((rows + 1) * 8 + count + bitmap + len(literal))
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            var options = plan.options | UInt32(8 + bit * 16 if bitmap else 0)
            if plan.capture_names:
                var fields = len(plan.capture_names)
                ctx.enqueue_function[regex_captures](
                    starts,
                    data,
                    valid,
                    needle,
                    UInt32(rows),
                    options,
                    Int64(count),
                    UInt32(plan.first_group),
                    UInt32(fields),
                    flags,
                    grid_dim=(rows * fields + 63) // 64,
                    block_dim=64,
                )
            elif plan.all_matches():
                var groups = plan.result_words() // 2
                ctx.enqueue_function[regex_matches](
                    starts,
                    data,
                    valid,
                    needle,
                    UInt32(rows),
                    options,
                    Int64(count),
                    UInt32(len(literal) - groups),
                    UInt32(1 + groups),
                    flags,
                    grid_dim=(rows * (1 + groups) + 63) // 64,
                    block_dim=64,
                )
            elif plan.regex_program:
                ctx.enqueue_function[regex_flags](
                    starts,
                    data,
                    valid,
                    needle,
                    UInt32(rows),
                    options,
                    Int64(count),
                    flags,
                    grid_dim=(rows + 63) // 64,
                    block_dim=64,
                )
            else:
                ctx.enqueue_function[utf8_literal_flags](
                    starts,
                    data,
                    valid,
                    needle,
                    UInt32(len(literal)),
                    UInt32(rows),
                    options,
                    Int64(count),
                    flags,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            scope.record_launches(1)
            times.kernel_ns += Int(perf_counter_ns()) - started
        except error:
            scope.synchronize()
            _ = (starts^, data^, valid^, needle^, flags^, reservation^)
            raise error^
        return _TextFlags(starts^, data^, valid^, needle^, flags^, reservation^)


def _select(
    scope: Scope,
    column: StringColumn,
    plan: LiteralFilter,
    mut times: HandoffTimings,
    row_start: Int,
    row_count: Int,
) raises -> List[UInt32]:
    comptime if not METAL_TARGET:
        raise Error("UTF-8 filtering requires Metal")
    else:
        if not row_count:
            return List[UInt32]()
        var ctx = scope.context()
        var ids = List[UInt32]()
        var owner = _enqueue_flags(
            scope, column, plan, times, row_start, row_count
        )
        var started = Int(perf_counter_ns())
        try:
            if plan.project:
                ids = List[UInt32](length=len(owner.flags), fill=0)
                scope.enqueue_download(ctx, owner.flags, ids.unsafe_ptr())
                scope.synchronize()
            else:
                ids = compact_row_flags(ctx, scope, owner.flags, row_count)
            times.kernel_ns += Int(perf_counter_ns()) - started
        except error:
            scope.synchronize()
            _ = (owner^, ids^)
            raise error^
        _ = owner^
        return ids^


struct _MatchLists(Movable):
    var items: StringBuilder
    var offsets: List[Int64]
    var validity: List[UInt8]

    def __init__(out self, rows: Int):
        self.items = StringBuilder()
        self.offsets = List[Int64](capacity=rows + 1)
        self.offsets.append(0)
        self.validity = List[UInt8](length=(rows + 7) // 8, fill=0)

    def append(
        mut self,
        text: StringColumn,
        window: TextWindow,
        plan: LiteralFilter,
        ends: List[UInt32],
    ) raises:
        var split = plan.extraction == STR_SPLIT
        var inclusive = Bool(plan.options & 1)
        var literal = Bool(plan.options & 2)
        var at = 0
        for row in range(window.start, window.start + window.rows):
            if text.is_valid(row):
                var data = text._row_bytes(row)
                var absolute = len(self.offsets) - 1
                self.validity[absolute // 8] |= UInt8(1) << UInt8(absolute % 8)
                var last = 0
                var matched = False
                for i in range(len(data) + 1):
                    var end = Int(ends[at + i]) - 1
                    if end < 0:
                        continue
                    if (
                        i < last
                        or end < i
                        or end > len(data)
                        or (i < len(data) and (data[i] & 0xC0) == 0x80)
                        or (end < len(data) and (data[end] & 0xC0) == 0x80)
                    ):
                        raise Error("Invalid Metal regex match boundaries")
                    var begin = last if split else i
                    var stop = i if split and not inclusive else end
                    self.items.append(
                        StringSpan(unsafe_from_utf8=data[begin:stop])
                    )
                    last = end
                    matched = True
                # Inclusive regex split omits the empty suffix after a
                # delimiter. Inclusive literal split keeps that suffix.
                if split and (
                    not inclusive or literal or last < len(data) or not matched
                ):
                    self.items.append(StringSpan(unsafe_from_utf8=data[last:]))
            self.offsets.append(Int64(self.items.__len__()))
            at += text._byte_length(row) + 1

    def finish(deinit self, name: String) raises -> Series:
        var child = Series("item", self.items^.finish())
        return Series(name, ListColumn(self.offsets^, child^, self.validity^))


def _append_captures(
    text: StringColumn,
    window: TextWindow,
    base: Int,
    spans: List[UInt32],
    mut fields: List[StringBuilder],
    mut parents: List[UInt8],
) raises:
    for i in range(window.rows):
        var row = window.start + i
        if not text.is_valid(row):
            for j in range(len(fields)):
                fields[j].append_null()
            continue
        if parents:
            var absolute = base + row
            parents[absolute // 8] |= UInt8(1) << UInt8(absolute % 8)
        var data = text._row_bytes(row)
        for j in range(len(fields)):
            var at = 2 * (i * len(fields) + j)
            var begin = Int(spans[at]) - 1
            var end = Int(spans[at + 1]) - 1
            if spans[at] == UInt32.max and spans[at + 1] == UInt32.max:
                fields[j].append_null()
                continue
            if (
                begin < 0
                or end < begin
                or end > len(data)
                or (begin < len(data) and (data[begin] & 0xC0) == 0x80)
                or (end < len(data) and (data[end] & 0xC0) == 0x80)
            ):
                raise Error("Invalid Metal regex capture boundaries")
            fields[j].append(StringSpan(unsafe_from_utf8=data[begin:end]))


def execute_utf8_filter(
    region: LazyFrame, plan: LiteralFilter
) raises -> Tuple[DataFrame, HandoffTimings]:
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var times = HandoffTimings()
    var frame = row_scan_frame(region, 0)
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var tickets = List[UInt32]()
    var operation = Int(plan.options >> 8)
    var occurrences = operation in [STR_FIND, STR_COUNT_MATCHES]
    var numbers = List[UInt32]()
    var values = List[Bool]()
    var validity = List[Bool]()
    var source = frame.column(plan.column)
    var windows = List[List[TextWindow]]()
    var memory = scope.info()
    var available = max(0, memory[2] - memory[0]) if memory[2] >= 0 else -1
    var literal_bytes = len(plan.literal)
    # Preflight every source chunk before any launch so one impossible row
    # cannot fail after earlier chunks have already submitted work.
    for part in source.chunks():
        windows.append(
            text_windows(
                part._data[StringColumn],
                available,
                REGEX_MATCHES_WINDOW if plan.all_matches() else UTF8_FILTER_WINDOW,
                literal_bytes,
                plan.result_words(),
            )
        )
    var replaced = Optional[ReplacedStrings]()
    if plan.replacement:
        ref spec = plan.replacement.value()
        var replacements = List[Series]()
        if spec.value_column:
            replacements = frame.column(spec.value_column.value()).chunks()
        replaced = ReplacedStrings(spec, len(source), replacements^)
    var matches = _MatchLists(
        len(source) if plan.all_matches() and not plan.replacement else 0
    )
    var captures = List[StringBuilder]()
    var parents = List[UInt8]()
    for _ in range(len(plan.capture_names)):
        captures.append(StringBuilder(len(source)))
    if captures and plan.extraction == STR_EXTRACT_GROUPS:
        parents = List[UInt8](length=(len(source) + 7) // 8, fill=0)
    var base = 0
    var chunk = 0
    for part in source.chunks():
        for window in windows[chunk]:
            var local = _select(
                scope,
                part._data[StringColumn],
                plan,
                times,
                window.start,
                window.rows,
            )
            if replaced:
                var begin = Int(perf_counter_ns())
                replaced.value().append(
                    part._data[StringColumn],
                    window,
                    plan.replacement.value(),
                    local,
                )
                times.finish_ns += Int(perf_counter_ns()) - begin
            elif plan.all_matches():
                var begin = Int(perf_counter_ns())
                matches.append(part._data[StringColumn], window, plan, local)
                times.finish_ns += Int(perf_counter_ns()) - begin
            elif captures:
                var begin = Int(perf_counter_ns())
                _append_captures(
                    part._data[StringColumn],
                    window,
                    base,
                    local,
                    captures,
                    parents,
                )
                times.finish_ns += Int(perf_counter_ns()) - begin
            elif plan.project:
                ref text = part._data[StringColumn]
                for i in range(window.rows):
                    if occurrences:
                        numbers.append(local[i])
                        validity.append(
                            text.is_valid(window.start + i)
                            and (
                                operation != STR_FIND or local[i] != UInt32.max
                            )
                        )
                        continue
                    values.append(local[i] != 0)
                    validity.append(
                        Bool(plan.options & 128)
                        or text.is_valid(window.start + i)
                    )
            else:
                for id in local:
                    tickets.append(UInt32(base + window.start) + id)
        base += len(part)
        chunk += 1
    var start = Int(perf_counter_ns())
    if plan.project:
        var feature: Series
        if replaced:
            var output = replaced.take()
            feature = output^.finish(plan.outputs[0])
        elif plan.all_matches():
            feature = matches^.finish(plan.outputs[0])
        elif captures:
            if plan.extraction == STR_EXTRACT:
                var only = captures.pop()
                feature = Series(plan.outputs[0], only^.finish())
            else:
                var fields = List[Series]()
                for name in plan.capture_names:
                    var field = captures.pop(0)
                    fields.append(Series(name, field^.finish()))
                feature = Series(
                    plan.outputs[0], StructColumn(fields^, parents^)
                )
        elif plan.extraction:
            # Every non-overlapping match has identical bytes. The existing
            # device find position or count fully determines the output.
            var match_text = String(unsafe_from_utf8=Span(plan.literal))
            var builder = StringBuilder(len(numbers))
            if plan.extraction == STR_EXTRACT_GROUPS:
                var parent_bits = List[UInt8](
                    length=(len(numbers) + 7) // 8, fill=0
                )
                var row = 0
                for part in source.chunks():
                    for j in range(len(part)):
                        if part._data[StringColumn].is_valid(j):
                            parent_bits[row // 8] |= UInt8(1) << UInt8(row % 8)
                        if validity[row]:
                            builder.append(plan.capture)
                        else:
                            builder.append_null()
                        row += 1
                var fields = List[Series]()
                fields.append(Series("1", builder^.finish()))
                feature = Series(
                    plan.outputs[0], StructColumn(fields^, parent_bits^)
                )
            elif plan.extraction == STR_EXTRACT:
                for i in range(len(numbers)):
                    if validity[i]:
                        builder.append(match_text)
                    else:
                        builder.append_null()
                feature = Series(plan.outputs[0], builder^.finish())
            else:
                var offsets = List[Int64]()
                offsets.append(0)
                var bits = List[UInt8](length=(len(numbers) + 7) // 8, fill=0)
                var total = Int64(0)
                for i in range(len(numbers)):
                    if validity[i]:
                        bits[i // 8] |= UInt8(1) << UInt8(i % 8)
                        for _ in range(Int(numbers[i])):
                            builder.append(match_text)
                        total += Int64(numbers[i])
                    offsets.append(total)
                var child = Series("item", builder^.finish())
                feature = Series(
                    plan.outputs[0], ListColumn(offsets^, child^, bits^)
                )
        elif occurrences:
            feature = Series(
                plan.outputs[0], Column[UInt32](numbers^, validity)
            )
        else:
            feature = Series(plan.outputs[0], BoolColumn(values, validity))
        times.finish_ns += Int(perf_counter_ns()) - start
        scope.mark_success()
        return (DataFrame([feature^]), times^)
    var columns = List[Series]()
    for i in range(len(plan.sources)):
        columns.append(frame.column(plan.sources[i]).rename(plan.outputs[i]))
    var result = gather_row_tickets(
        DataFrame(columns^, height=frame.height()), tickets, True
    )
    times.finish_ns = Int(perf_counter_ns()) - start
    scope.mark_success()
    return (result^, times^)
