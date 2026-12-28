"""Encode the bounded strip operation and its UTF-8 literal once per query."""
from dataframe.expr import STR_STRIP, STR_STRIP_PREFIX, STR_STRIP_SUFFIX
from .accelerator.gpu.text_trim import TRIM_LEFT, TRIM_RIGHT, TRIM_ONCE


def is_text_trim(op: Int) -> Bool:
    return op in [STR_STRIP, STR_STRIP_PREFIX, STR_STRIP_SUFFIX]


def trim_pattern(op: Int, side: Int64, literal: String) -> List[UInt8]:
    # Keep an explicit mode byte so an empty affix is a valid no-op and
    # an empty character set means only the six ASCII whitespace bytes.
    var mode = TRIM_LEFT | TRIM_RIGHT
    if op == STR_STRIP_PREFIX:
        mode = TRIM_ONCE | TRIM_LEFT
    elif op == STR_STRIP_SUFFIX:
        mode = TRIM_ONCE | TRIM_RIGHT
    elif side == 1:
        mode = TRIM_LEFT
    elif side == 2:
        mode = TRIM_RIGHT
    var pattern = List[UInt8](capacity=1 + max(6, literal.byte_length()))
    pattern.append(UInt8(mode))
    if op == STR_STRIP and not literal.byte_length():
        # Space, tab, line feed, carriage return, vertical tab and form feed.
        for byte in [32, 9, 10, 13, 11, 12]:
            pattern.append(UInt8(byte))
    else:
        pattern.extend(literal.as_bytes())
    return pattern^
