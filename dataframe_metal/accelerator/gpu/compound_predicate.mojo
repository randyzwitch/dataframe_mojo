"""Native range leaves and a truth-table lookup inside the reduction scan."""
from std.memory import Pointer, bitcast
from .multi_reduce import Bytes, read_integer
from .filter_sum import _valid
from .float_predicate import float_in_range, _ordered
from dataframe.expr import (
    EQ,
    GT,
    GE,
    LT,
    LE,
    EQ_MISSING,
    IS_NAN,
    IS_NOT_NAN,
    IS_FINITE,
    IS_INFINITE,
)
from ...expression_format import BOOL_COLUMN_COMPARISON
from .null_value import equal_missing_float32, equal_missing_integer

comptime PREDICATE_HEADER_WORDS = 9
comptime PREDICATE_FIELD_WORDS = 6


@always_inline
def _pointer(
    slot: Int,
    a: Bytes,
    b: Bytes,
    c: Bytes,
    d: Bytes,
    e: Bytes,
    f: Bytes,
    g: Bytes,
    h: Bytes,
    ninth: Bytes,
) -> Bytes:
    if slot == 0:
        return a
    if slot == 1:
        return b
    if slot == 2:
        return c
    if slot == 3:
        return d
    if slot == 4:
        return e
    if slot == 5:
        return f
    if slot == 6:
        return g
    if slot == 7:
        return h
    return ninth


@always_inline
def _compare_integer(a: Int64, b: Int64, op: UInt32) -> Bool:
    if op == UInt32(EQ):
        return a == b
    if op == UInt32(GT):
        return a > b
    if op == UInt32(GE):
        return a >= b
    if op == UInt32(LT):
        return a < b
    return a <= b


@always_inline
def _compare_float_bits(a: UInt32, b: UInt32, op: UInt32) -> Bool:
    # Total order: every NaN is one key above +inf (whose key is
    # 0xFF80_0000), so NaN equals NaN and exceeds every number.
    var left = UInt32(0xFFFF_FFFF) if (
        a & 0x7FFF_FFFF
    ) > 0x7F80_0000 else _ordered(a)
    var right = UInt32(0xFFFF_FFFF) if (
        b & 0x7FFF_FFFF
    ) > 0x7F80_0000 else _ordered(b)
    if op == UInt32(EQ):
        return left == right
    if op == UInt32(GT):
        return left > right
    if op == UInt32(GE):
        return left >= right
    if op == UInt32(LT):
        return left < right
    return left <= right


@always_inline
def _in_members(
    members: Pointer[UInt64, UntrackedOrigin[mut=False]],
    count: Int,
    key: UInt64,
) -> Bool:
    if count <= 8:
        var found = False
        for i in range(count):
            found = found | (members[unsafe_offset=i] == key)
        return found
    var low = 0
    var high = count
    while low < high:
        var mid = low + (high - low) // 2
        if members[unsafe_offset=mid] < key:
            low = mid + 1
        else:
            high = mid
    return low < count and members[unsafe_offset=low] == key


@always_inline
def predicate_matches(
    program: Pointer[UInt64, UntrackedOrigin[mut=False]],
    row_base: Int,
    row: Int,
    v0: Bytes,
    v1: Bytes,
    v2: Bytes,
    v3: Bytes,
    v4: Bytes,
    v5: Bytes,
    v6: Bytes,
    v7: Bytes,
    predicate: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    b4: Bytes,
    b5: Bytes,
    b6: Bytes,
    b7: Bytes,
    predicate_bits: Bytes,
) -> Bool:
    var mask = UInt32(0)
    for i in range(Int(program[unsafe_offset=0])):
        var clause = program.unsafe_offset(
            PREDICATE_HEADER_WORDS + i * PREDICATE_FIELD_WORDS
        )
        var slot = Int(clause[unsafe_offset=0])
        var tag = UInt32(clause[unsafe_offset=1] >> 33) & 3
        var nullable = (clause[unsafe_offset=1] >> 32) & 1
        var offset = UInt32(clause[unsafe_offset=1]) + UInt32(row_base)
        var values = _pointer(
            slot, v0, v1, v2, v3, v4, v5, v6, v7, predicate
        ).unsafe_offset(0 if tag == 3 else row_base * (8 if tag == 1 else 4))
        var bits = _pointer(
            slot, b0, b1, b2, b3, b4, b5, b6, b7, predicate_bits
        )
        var valid = True
        if nullable:
            valid = _valid(bits, offset, row)
        var flags = UInt32(clause[unsafe_offset=5])
        var kind = (flags >> 2) & 3
        var inverted = (flags & 16) != 0
        var matched = False
        var kept = False
        if kind == 1:
            var unary = flags >> 5
            var classify = unary >= UInt32(IS_NAN) and unary <= UInt32(
                IS_INFINITE
            )
            if classify:
                # Raw bits preserve subnormals, signed zero and NaN payloads.
                if valid:
                    var magnitude = (
                        values.unsafe_bitcast[UInt32]()[unsafe_offset=row]
                        & 0x7FFF_FFFF
                    )
                    if unary == UInt32(IS_NAN):
                        matched = magnitude > 0x7F80_0000
                    elif unary == UInt32(IS_NOT_NAN):
                        matched = magnitude <= 0x7F80_0000
                    elif unary == UInt32(IS_FINITE):
                        matched = magnitude < 0x7F80_0000
                    else:
                        matched = magnitude == 0x7F80_0000
            elif flags >> 5 == UInt32(BOOL_COLUMN_COMPARISON):
                var value_bit = (
                    Int((clause[unsafe_offset=1] >> 35) & 7) + row_base + row
                )
                matched = valid and Bool(
                    (
                        values[unsafe_offset=value_bit // 8]
                        >> UInt8(value_bit % 8)
                    )
                    & 1
                )
            elif flags >> 5 == UInt32(EQ_MISSING):
                if valid:
                    matched = (
                        values.unsafe_bitcast[UInt32]()[unsafe_offset=row]
                        & 0x7FFF_FFFF
                    ) > 0x7F80_0000
            else:
                matched = not valid
            kept = not matched if inverted else matched
            if classify or unary == UInt32(BOOL_COLUMN_COMPARISON):
                kept = valid and kept
        elif kind == 2:
            var right_slot = Int(clause[unsafe_offset=2])
            var right_meta = clause[unsafe_offset=3]
            var right_tag = UInt32(right_meta >> 33)
            var right_values = _pointer(
                right_slot, v0, v1, v2, v3, v4, v5, v6, v7, predicate
            ).unsafe_offset(row_base * (8 if right_tag == 1 else 4))
            var right_bits = _pointer(
                right_slot, b0, b1, b2, b3, b4, b5, b6, b7, predicate_bits
            )
            var left_valid = valid
            var right_valid = True
            if (right_meta >> 32) & 1:
                right_valid = _valid(
                    right_bits, UInt32(right_meta) + UInt32(row_base), row
                )
            valid = left_valid and right_valid
            var comparison = flags >> 5
            if comparison == UInt32(EQ_MISSING):
                if not valid:
                    matched = left_valid == right_valid
                elif tag == 2:
                    matched = equal_missing_float32(
                        values.unsafe_bitcast[UInt32]()[unsafe_offset=row],
                        True,
                        right_values.unsafe_bitcast[UInt32]()[
                            unsafe_offset=row
                        ],
                        True,
                    )
                else:
                    matched = equal_missing_integer(
                        read_integer(values, tag, row),
                        True,
                        read_integer(right_values, right_tag, row),
                        True,
                    )
                valid = True
            elif tag == 2:
                matched = _compare_float_bits(
                    values.unsafe_bitcast[UInt32]()[unsafe_offset=row],
                    right_values.unsafe_bitcast[UInt32]()[unsafe_offset=row],
                    comparison,
                )
            else:
                matched = _compare_integer(
                    read_integer(values, tag, row),
                    read_integer(right_values, right_tag, row),
                    comparison,
                )
        elif kind == 3:
            if valid:
                var key: UInt64
                var comparable = True
                if tag == 2:
                    var raw = values.unsafe_bitcast[UInt32]()[unsafe_offset=row]
                    comparable = (raw & 0x7FFF_FFFF) <= 0x7F80_0000
                    key = UInt64(_ordered(raw))
                else:
                    key = bitcast[DType.uint64](
                        read_integer(values, tag, row)
                    ) ^ (UInt64(1) << 63)
                if comparable:
                    matched = _in_members(
                        program.unsafe_offset(Int(clause[unsafe_offset=2])),
                        Int(clause[unsafe_offset=3]),
                        key,
                    )
        elif tag == 2:
            var bounds = clause[unsafe_offset=4]
            matched = float_in_range(
                values.unsafe_bitcast[Float32]()[unsafe_offset=row],
                bitcast[DType.float32](UInt32(bounds)),
                bitcast[DType.float32](UInt32(bounds >> 32)),
                flags & 3,
            )
        else:
            var value = read_integer(values, tag, row)
            matched = (
                value >= bitcast[DType.int64](clause[unsafe_offset=2])
            ) & (value <= bitcast[DType.int64](clause[unsafe_offset=3]))
        if kind == 0 and flags >> 5 == UInt32(EQ_MISSING):
            matched = valid and matched
            valid = True
        if kind != 1:
            kept = valid & (not matched if inverted else matched)
        mask |= UInt32(kept) << UInt32(i)
    return Bool(
        UInt32(program[unsafe_offset=1 + Int(mask >> 5)])
        & (UInt32(1) << (mask & 31))
    )
