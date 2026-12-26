"""Assemble regex replacement strings from prioritized Metal spans."""
from regex_mojo import Regex, Template, Matcher
from dataframe import Series, StringColumn
from dataframe.storage.string import StringBuilder
from dataframe.text.functions import _end_row
from dataframe.text.regex_adapter import compile_pattern
from .text_windows import TextWindow


@fieldwise_init
struct RegexReplacement(Copyable, Movable):
    var regex: Regex
    var template: Template
    var groups: List[Int]
    var limit: Int


def replacement_template(
    pattern: String,
    value: String,
    literal: Bool,
    limit: Int,
    mut program: List[UInt8],
) raises -> RegexReplacement:
    # Use the CPU parser for names, numbered references and escaped dollars.
    var regex = compile_pattern(pattern, literal)
    var template = regex.template(value, not literal)
    var groups = List[Int]()
    for i in range(0, len(template.pieces), 2):
        var group = template.pieces[i + 1]
        if template.pieces[i] < 0 and group > 0 and group not in groups:
            if group > 255:
                raise Error("Metal regex replacement group exceeds one byte")
            groups.append(group)
            # One byte per distinct referenced group after the alphabet table.
            program.append(UInt8(group))
    return RegexReplacement(
        regex^, template^, groups^, 1 if limit == 0 and not literal else limit
    )


def _boundary(data: Span[UInt8, ImmAnyOrigin], pos: Int) -> Bool:
    return pos >= 0 and (
        pos == len(data) or (pos < len(data) and (data[pos] & 0xC0) != 0x80)
    )


struct ReplacedStrings(Movable):
    var matcher: Matcher
    var strings: StringBuilder

    def __init__(out self, plan: RegexReplacement, rows: Int):
        self.matcher = Matcher(plan.regex)
        self.strings = StringBuilder(rows)

    def append(
        mut self,
        text: StringColumn,
        window: TextWindow,
        plan: RegexReplacement,
        spans: List[UInt32],
    ) raises:
        # The first plane holds whole-match ends. Each additional plane
        # has a pair of words per boundary for one referenced group.
        var units = len(spans) // (1 + 2 * len(plan.groups))
        var at = 0
        for row in range(window.start, window.start + window.rows):
            if not text.is_valid(row):
                self.strings.append_null()
                at += text._byte_length(row) + 1
                continue
            var data = text._row_bytes(row)
            var copied = 0
            var count = 0
            for i in range(len(data) + 1):
                if count == plan.limit:
                    break
                var end = Int(spans[at + i]) - 1
                if end < 0:
                    continue
                if (
                    i < copied
                    or end < i
                    or not _boundary(data, i)
                    or not _boundary(data, end)
                ):
                    raise Error("Invalid Metal replacement match")
                self.matcher.slots[0] = i
                self.matcher.slots[1] = end
                for j in range(len(plan.groups)):
                    var index = (1 + 2 * j) * units + 2 * (at + i)
                    var slot = 2 * plan.groups[j]
                    if (
                        spans[index] == UInt32.max
                        and spans[index + 1] == UInt32.max
                    ):
                        self.matcher.slots[slot] = -1
                        self.matcher.slots[slot + 1] = -1
                        continue
                    var left = Int(spans[index]) - 1
                    var right = Int(spans[index + 1]) - 1
                    if (
                        left < i
                        or right < left
                        or right > end
                        or not _boundary(data, left)
                        or not _boundary(data, right)
                    ):
                        raise Error("Invalid Metal replacement capture")
                    self.matcher.slots[slot] = left
                    self.matcher.slots[slot + 1] = right
                self.strings._bytes.extend(data[copied:i])
                # Only expand the template. All match and capture decisions
                # came from the device, including absent optional groups.
                self.matcher.expand(data, plan.template, self.strings._bytes)
                copied = end
                count += 1
            self.strings._bytes.extend(data[copied:])
            _end_row(self.strings)
            at += len(data) + 1

    def finish(deinit self, name: String) raises -> Series:
        return Series(name, self.strings^.finish())
