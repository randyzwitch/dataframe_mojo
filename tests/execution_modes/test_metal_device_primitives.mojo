"""Native value primitives on the actual Metal device against host references.

Each kernel applies one primitive to every row; expected values come from
independent host semantics, and output buffers start from sentinels so a
kernel that did not run cannot pass.
"""
# contract-group: execution.backends
from std.memory import Pointer, bitcast
from std.math import isnan
from std.testing import assert_equal
from max.gpu import global_idx
from dataframe.expr import (
    NEG,
    ABS,
    SIGN,
    FLOOR,
    CEIL,
    TRUNCATE,
    ROUND,
    CLIP_LOW,
    CLIP_HIGH,
    DIV,
    FLOORDIV,
    MOD,
    FILL_NULL,
    FILL_NAN,
)
from dataframe_metal.accelerator.gpu.native_numeric import (
    numeric_unary,
    float32_unary_bits,
    integer_unary_bits,
    native_numeric_binary,
)
from dataframe_metal.accelerator.gpu.null_value import (
    fill_value_bits,
    equal_missing_float32,
    equal_missing_integer,
)
from dataframe_metal.accelerator.gpu.native_fill import native_fill_bits
from dataframe_metal.accelerator.gpu.distinct_value import (
    distinct_same,
    distinct_hash,
)
from dataframe_metal.accelerator.gpu.ordered_value import ordered_better
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from tests.support.metal_outcomes import require_metal


def _numeric_bits_probe(
    left: Pointer[UInt64, MutUntrackedOrigin],
    right: Pointer[UInt64, MutUntrackedOrigin],
    operations: Pointer[Int32, MutUntrackedOrigin],
    tags: Pointer[UInt32, MutUntrackedOrigin],
    result: Pointer[UInt64, MutUntrackedOrigin],
    present: Pointer[UInt32, MutUntrackedOrigin],
    faults: Pointer[UInt32, MutUntrackedOrigin],
    rows: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var op = Int(operations[unsafe_offset=row])
    var tag = tags[unsafe_offset=row]
    var a = left[unsafe_offset=row]
    var b = right[unsafe_offset=row]
    var answer = (UInt64(0), True, UInt32(0))
    if numeric_unary(op):
        if tag == 2:
            answer = (
                UInt64(float32_unary_bits(UInt32(a), op)),
                True,
                UInt32(0),
            )
        else:
            var value = integer_unary_bits(a, tag, op)
            answer = (value[0], True, UInt32(value[1]))
    else:
        answer = native_numeric_binary(a, b, tag, op)
    result[unsafe_offset=row] = answer[0]
    present[unsafe_offset=row] = UInt32(answer[1])
    faults[unsafe_offset=row] = answer[2]


def _check_numeric_bits() raises:

    var left = List[UInt64]()
    var right = List[UInt64]()
    var ops = List[Int32]()
    var tags = List[UInt32]()
    var expected = List[UInt64]()
    var validity = List[UInt32]()
    var faults = List[UInt32]()
    var zero_divisors: List[UInt32] = [
        1,
        0x80000001,
        0x007FFFFF,
        0x00800000,
        0x3F800000,
        0xBF800000,
        0x40000000,
        0xC0000000,
        0x7F7FFFFF,
        0xFF7FFFFF,
    ]
    var state = UInt64(41378391)
    for op in [
        NEG,
        ABS,
        SIGN,
        FLOOR,
        CEIL,
        TRUNCATE,
        ROUND,
        CLIP_LOW,
        CLIP_HIGH,
        DIV,
        FLOORDIV,
        MOD,
    ]:
        for tag in range(3):
            if op == DIV and tag != 2:
                continue
            for i in range(512):
                state = state * 6364136223846793005 + 1442695040888963407
                var a = state
                state = state * 6364136223846793005 + 1442695040888963407
                var b = state
                if tag == 0:
                    a = bitcast[DType.uint64](
                        Int64(bitcast[DType.int32](UInt32(a)))
                    )
                    b = bitcast[DType.uint64](
                        Int64(bitcast[DType.int32](UInt32(b)))
                    )
                elif tag == 2:
                    a = UInt64(UInt32(a))
                    b = UInt64(UInt32(b))
                var answer = (UInt64(0), True, UInt32(0))
                if numeric_unary(op):
                    if tag == 2:
                        answer = (
                            UInt64(float32_unary_bits(UInt32(a), op)),
                            True,
                            UInt32(0),
                        )
                    else:
                        var value = integer_unary_bits(a, UInt32(tag), op)
                        answer = (value[0], True, UInt32(value[1]))
                else:
                    answer = native_numeric_binary(a, b, UInt32(tag), op)
                left.append(a)
                right.append(b)
                ops.append(Int32(op))
                tags.append(UInt32(tag))
                expected.append(answer[0])
                validity.append(UInt32(answer[1]))
                faults.append(answer[2])
    # Keep all random cases and add independently expected zero remainders.
    for zero in [UInt32(0), UInt32(0x80000000)]:
        for divisor in zero_divisors:
            left.append(UInt64(zero))
            right.append(UInt64(divisor))
            ops.append(Int32(MOD))
            tags.append(UInt32(2))
            expected.append(UInt64(0))
            validity.append(UInt32(1))
            faults.append(UInt32(0))
    var n = len(left)
    assert_equal(n, 17428)
    var scope = Scope()
    var ctx = scope.context()
    var a = ctx.enqueue_create_buffer[DType.uint64](n)
    var b = ctx.enqueue_create_buffer[DType.uint64](n)
    var operations = ctx.enqueue_create_buffer[DType.int32](n)
    var types = ctx.enqueue_create_buffer[DType.uint32](n)
    var output = ctx.enqueue_create_buffer[DType.uint64](n)
    var present = ctx.enqueue_create_buffer[DType.uint32](n)
    var flags = ctx.enqueue_create_buffer[DType.uint32](n)
    ctx.enqueue_copy(a, left.unsafe_ptr())
    ctx.enqueue_copy(b, right.unsafe_ptr())
    ctx.enqueue_copy(operations, ops.unsafe_ptr())
    ctx.enqueue_copy(types, tags.unsafe_ptr())
    var kernel = ctx.compile_function[_numeric_bits_probe]()
    ctx.enqueue_function(
        kernel,
        a,
        b,
        operations,
        types,
        output,
        present,
        flags,
        UInt32(n),
        grid_dim=(n + 255) // 256,
        block_dim=256,
    )
    var actual = List[UInt64](length=n, fill=0)
    var actual_validity = List[UInt32](length=n, fill=0)
    var actual_faults = List[UInt32](length=n, fill=0)
    ctx.enqueue_copy(actual.unsafe_ptr(), output)
    ctx.enqueue_copy(actual_validity.unsafe_ptr(), present)
    ctx.enqueue_copy(actual_faults.unsafe_ptr(), flags)
    scope.synchronize()
    assert_equal(actual, expected)
    assert_equal(actual_validity, validity)
    assert_equal(actual_faults, faults)


def _divmod_probe(
    left: Pointer[UInt64, MutUntrackedOrigin],
    right: Pointer[UInt64, MutUntrackedOrigin],
    tags: Pointer[UInt32, MutUntrackedOrigin],
    operations: Pointer[Int32, MutUntrackedOrigin],
    output: Pointer[UInt64, MutUntrackedOrigin],
    rows: UInt32,
):
    var row = global_idx.x
    if row < Int(rows):
        var result = native_numeric_binary(
            left[unsafe_offset=row],
            right[unsafe_offset=row],
            tags[unsafe_offset=row],
            Int(operations[unsafe_offset=row]),
        )
        output[unsafe_offset=row * 3] = result[0]
        output[unsafe_offset=row * 3 + 1] = UInt64(result[1])
        output[unsafe_offset=row * 3 + 2] = UInt64(result[2])


def _check_divmod() raises:
    # Float32 division against the exact Fraction oracle stays in
    # scripts/check_metal_float_division_device.mojo; it needs that oracle's
    # generated fixtures.
    var left = List[UInt64]()
    var right = List[UInt64]()
    var tags = List[UInt32]()
    var ops = List[Int32]()
    var expected = List[UInt64]()
    var state = UInt64(70031)
    for tag in range(2):
        var smallest = Int64(Int32.min) if tag == 0 else Int64.min
        var largest = Int64(Int32.max) if tag == 0 else Int64.max
        for i in range(4096):
            state = state * 6364136223846793005 + 1442695040888963407
            var a = bitcast[DType.int64](state)
            state = state * 6364136223846793005 + 1442695040888963407
            var b = bitcast[DType.int64](state)
            if tag == 0:
                a = Int64(bitcast[DType.int32](UInt32(state >> 32)))
                b = Int64(bitcast[DType.int32](UInt32(state)))
            if i % 3 == 0:
                b = Int64(1) << Int64(i % (31 if tag == 0 else 63))
                if i % 2:
                    b = -b
            if i < 12:
                a = smallest if i % 2 == 0 else largest
                b = smallest if i < 4 else Int64(-1 if i < 8 else 0)
            for op in [FLOORDIV, MOD]:
                var present = b != 0
                var fault = a == smallest and b == -1 and op == FLOORDIV
                var value = Int64(0)
                if present and not fault:
                    value = a // b if op == FLOORDIV else (
                        Int64(0) if b == -1 else a % b
                    )
                left.append(bitcast[DType.uint64](a))
                right.append(bitcast[DType.uint64](b))
                tags.append(UInt32(tag))
                ops.append(Int32(op))
                expected.append(bitcast[DType.uint64](value))
                expected.append(UInt64(present))
                expected.append(UInt64(fault))
    var n = len(left)
    var scope = Scope()
    var ctx = scope.context()
    var a = ctx.enqueue_create_buffer[DType.uint64](n)
    var b = ctx.enqueue_create_buffer[DType.uint64](n)
    var types = ctx.enqueue_create_buffer[DType.uint32](n)
    var operations = ctx.enqueue_create_buffer[DType.int32](n)
    var output = ctx.enqueue_create_buffer[DType.uint64](n * 3)
    var actual = List[UInt64](length=n * 3, fill=UInt64.max)
    ctx.enqueue_copy(a, left.unsafe_ptr())
    ctx.enqueue_copy(b, right.unsafe_ptr())
    ctx.enqueue_copy(types, tags.unsafe_ptr())
    ctx.enqueue_copy(operations, ops.unsafe_ptr())
    ctx.enqueue_function[_divmod_probe](
        a,
        b,
        types,
        operations,
        output,
        UInt32(n),
        grid_dim=(n + 255) // 256,
        block_dim=256,
    )
    ctx.enqueue_copy(actual.unsafe_ptr(), output)
    scope.synchronize()
    for row in range(n):
        assert_equal(actual[row * 3 + 1], expected[row * 3 + 1], String(row))
        assert_equal(actual[row * 3 + 2], expected[row * 3 + 2], String(row))
        if expected[row * 3 + 1] and not expected[row * 3 + 2]:
            assert_equal(actual[row * 3], expected[row * 3], String(row))
    scope.mark_success()


def _null_probe(
    left: Pointer[UInt64, MutUntrackedOrigin],
    right: Pointer[UInt64, MutUntrackedOrigin],
    validity: Pointer[UInt32, MutUntrackedOrigin],
    output: Pointer[UInt64, MutUntrackedOrigin],
    rows: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var a = left[unsafe_offset=row]
    var b = right[unsafe_offset=row]
    var flags = validity[unsafe_offset=row]
    var av = Bool(flags & 1)
    var bv = Bool(flags & 2)
    var null = fill_value_bits(a, av, b, bv, FILL_NULL)
    var nan = fill_value_bits(a, av, b, bv, FILL_NAN)
    output[unsafe_offset=row * 5] = null[0]
    output[unsafe_offset=row * 5 + 1] = nan[0]
    output[unsafe_offset=row * 5 + 2] = UInt64(null[1]) | (UInt64(nan[1]) << 1)
    output[unsafe_offset=row * 5 + 3] = UInt64(
        equal_missing_float32(UInt32(a), av, UInt32(b), bv)
    )
    output[unsafe_offset=row * 5 + 4] = UInt64(
        equal_missing_integer(
            bitcast[DType.int64](a), av, bitcast[DType.int64](b), bv
        )
    )


def _check_null_values() raises:

    var edges = List[UInt64](
        [
            UInt64(0),
            UInt64(0x80000000),
            UInt64(1),
            UInt64(0x80000001),
            UInt64(0x3F800000),
            UInt64(0xBF800000),
            UInt64(0x7F800000),
            UInt64(0xFF800000),
            UInt64(0x7F800001),
            UInt64(0x7FC12345),
            UInt64(0xFFC54321),
            UInt64(0x8000000000000000),
            UInt64.max,
        ]
    )
    var left = List[UInt64]()
    var right = List[UInt64]()
    var validity = List[UInt32]()
    var expected = List[UInt64]()
    var state = UInt64(41378391)
    for i in range(len(edges) * len(edges) + 4096):
        state = state * 6364136223846793005 + 1442695040888963407
        var a = state
        state = state * 6364136223846793005 + 1442695040888963407
        var b = state
        if i < len(edges) * len(edges):
            a = edges[i // len(edges)]
            b = edges[i % len(edges)]
        for flags in range(4):
            var av = Bool(flags & 1)
            var bv = Bool(flags & 2)
            var x = bitcast[DType.float32](UInt32(a))
            var y = bitcast[DType.float32](UInt32(b))
            var replace_nan = av and isnan(x)
            left.append(a)
            right.append(b)
            validity.append(UInt32(flags))
            expected.append(a if av else b)
            expected.append(b if replace_nan else a)
            expected.append(
                UInt64(av or bv) | (UInt64(bv if replace_nan else av) << 1)
            )
            expected.append(
                UInt64(
                    av == bv if not av
                    or not bv else x == y
                    or (isnan(x) and isnan(y))
                )
            )
            expected.append(UInt64(av == bv if not av or not bv else a == b))
    var n = len(left)
    var scope = Scope()
    var ctx = scope.context()
    var a = ctx.enqueue_create_buffer[DType.uint64](n)
    var b = ctx.enqueue_create_buffer[DType.uint64](n)
    var flags = ctx.enqueue_create_buffer[DType.uint32](n)
    var output = ctx.enqueue_create_buffer[DType.uint64](n * 5)
    ctx.enqueue_copy(a, left.unsafe_ptr())
    ctx.enqueue_copy(b, right.unsafe_ptr())
    ctx.enqueue_copy(flags, validity.unsafe_ptr())
    var kernel = ctx.compile_function[_null_probe]()
    ctx.enqueue_function(
        kernel,
        a,
        b,
        flags,
        output,
        UInt32(n),
        grid_dim=(n + 255) // 256,
        block_dim=256,
    )
    var actual = List[UInt64](length=n * 5, fill=0)
    ctx.enqueue_copy(actual.unsafe_ptr(), output)
    scope.synchronize()
    assert_equal(actual, expected)


def _leaf_fill_probe(
    left: Pointer[UInt64, MutUntrackedOrigin],
    right: Pointer[UInt64, MutUntrackedOrigin],
    flags: Pointer[UInt32, MutUntrackedOrigin],
    output: Pointer[UInt64, MutUntrackedOrigin],
    rows: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var bits = flags.unsafe_offset(row).unsafe_bitcast[UInt8]()
    var a = left.unsafe_offset(row).unsafe_bitcast[UInt8]()
    var b = right.unsafe_offset(row).unsafe_bitcast[UInt8]()
    var at = row * 80
    for tag in range(3):
        for op in range(2 if tag == 2 else 1):
            for choice in range(5):
                var side = choice if choice < 3 else choice + 2
                for requested in range(2):
                    var want = Bool(requested)
                    var literal = (
                        left[unsafe_offset=row] if side & 3
                        == 1 else right[unsafe_offset=row]
                    )
                    if tag == 0:
                        literal = bitcast[DType.uint64](
                            Int64(bitcast[DType.int32](UInt32(literal)))
                        )
                    elif tag == 2:
                        literal = UInt64(UInt32(literal))
                    var raw = UInt32(left[unsafe_offset=row])
                    var reused = tag == 2 and side & 3 != 1
                    var result = native_fill_bits(
                        a,
                        b,
                        bits,
                        bits,
                        0,
                        1,
                        0,
                        UInt32(tag),
                        UInt32(FILL_NAN if op else FILL_NULL),
                        3,
                        UInt32(side),
                        literal,
                        want,
                        reused,
                        raw,
                        Bool(flags[unsafe_offset=row] & 1),
                    )
                    output[unsafe_offset=at] = result[0]
                    output[unsafe_offset=at + 1] = UInt64(result[1])
                    at += 2


def _check_leaf_fill() raises:

    var edges = List[UInt64](
        [
            UInt64(0),
            UInt64(0x80000000),
            UInt64(1),
            UInt64(0x80000001),
            UInt64(0x3F800000),
            UInt64(0xBF800000),
            UInt64(0x7F800000),
            UInt64(0xFF800000),
            UInt64(0x7F800001),
            UInt64(0x7FC12345),
            UInt64(0xFFC54321),
            UInt64(0x8000000000000000),
            UInt64.max,
        ]
    )
    var left = List[UInt64]()
    var right = List[UInt64]()
    var flags = List[UInt32]()
    for a in edges:
        for b in edges:
            for mask in range(4):
                left.append(a)
                right.append(b)
                flags.append(UInt32(mask))
    var n = len(left)
    var scope = Scope()
    var ctx = scope.context()
    var a = ctx.enqueue_create_buffer[DType.uint64](n)
    var b = ctx.enqueue_create_buffer[DType.uint64](n)
    var masks = ctx.enqueue_create_buffer[DType.uint32](n)
    var result = ctx.enqueue_create_buffer[DType.uint64](n * 80)
    var actual = List[UInt64](length=n * 80, fill=UInt64.max)
    ctx.enqueue_copy(a, left.unsafe_ptr())
    ctx.enqueue_copy(b, right.unsafe_ptr())
    ctx.enqueue_copy(masks, flags.unsafe_ptr())
    ctx.enqueue_function[_leaf_fill_probe](
        a, b, masks, result, UInt32(n), grid_dim=(n + 255) // 256, block_dim=256
    )
    ctx.enqueue_copy(actual.unsafe_ptr(), result)
    scope.synchronize()
    var checked = 0
    for row in range(n):
        var at = row * 80
        for tag in range(3):
            for op in range(2 if tag == 2 else 1):
                for side in [0, 1, 2, 5, 6]:
                    for want in [False, True]:
                        var av = not Bool(side & 4) if side & 3 == 1 else Bool(
                            flags[row] & 1
                        )
                        var bv = not Bool(side & 4) if side & 3 == 2 else Bool(
                            flags[row] & 2
                        )
                        var x = left[row]
                        var y = right[row]
                        if tag == 0:
                            x = bitcast[DType.uint64](
                                Int64(bitcast[DType.int32](UInt32(x)))
                            )
                            y = bitcast[DType.uint64](
                                Int64(bitcast[DType.int32](UInt32(y)))
                            )
                        elif tag == 2:
                            x = UInt64(UInt32(x))
                            y = UInt64(UInt32(y))
                        var replace = (
                            av
                            and (UInt32(x) & 0x7FFFFFFF)
                            > 0x7F800000 if op else not av
                        )
                        var valid = bv if replace else av
                        var expected = y if replace else x
                        assert_equal(actual[at + 1], UInt64(valid))
                        if valid and want:
                            assert_equal(actual[at], expected)
                        at += 2
                        checked += 1
    scope.mark_success()


def _distinct_probe(
    left: Pointer[UInt64, MutUntrackedOrigin],
    right: Pointer[UInt64, MutUntrackedOrigin],
    output: Pointer[UInt32, MutUntrackedOrigin],
    rows: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var a = left[unsafe_offset=row]
    var b = right[unsafe_offset=row]
    for tag in range(4):
        for flags in range(4):
            var av = Bool(flags & 1)
            var bv = Bool(flags & 2)
            var equal = distinct_same(a, av, b, bv, UInt32(tag))
            var consistent = not equal or distinct_hash(
                a, av, UInt32(tag), 127
            ) == distinct_hash(b, bv, UInt32(tag), 127)
            output[unsafe_offset=row * 32 + tag * 8 + flags * 2] = UInt32(equal)
            output[unsafe_offset=row * 32 + tag * 8 + flags * 2 + 1] = UInt32(
                consistent
            )


def _check_distinct() raises:

    var edges: List[UInt64] = [
        0,
        0x80000000,
        1,
        0x80000001,
        0x3F800000,
        0xBF800000,
        0x7F800000,
        0xFF800000,
        0x7F800001,
        0x7FC12345,
        0xFFC54321,
        0x8000000000000000,
        0x7FFFFFFFFFFFFFFF,
        UInt64(1 << 60),
        UInt64(1 << 60) + 1,
        UInt64.max,
    ]
    var left = List[UInt64]()
    var right = List[UInt64]()
    var expected = List[UInt32]()
    var state = UInt64(41378391)
    for i in range(len(edges) * len(edges) + 4096):
        state = state * 6364136223846793005 + 1442695040888963407
        var a = state
        state = state * 6364136223846793005 + 1442695040888963407
        var b = state
        if i < len(edges) * len(edges):
            a = edges[i // len(edges)]
            b = edges[i % len(edges)]
        left.append(a)
        right.append(b)
        for tag in range(4):
            for flags in range(4):
                var av = Bool(flags & 1)
                var bv = Bool(flags & 2)
                var equal = av == bv
                if av and bv:
                    if tag == 2:
                        var x = bitcast[DType.float32](UInt32(a))
                        var y = bitcast[DType.float32](UInt32(b))
                        equal = x == y or (isnan(x) and isnan(y))
                    elif tag == 3:
                        equal = Bool(a) == Bool(b)
                    elif tag == 0:
                        equal = UInt32(a) == UInt32(b)
                    else:
                        equal = a == b
                elif av or bv:
                    equal = False
                expected.append(UInt32(equal))
                expected.append(1)
    var n = len(left)
    var scope = Scope()
    var ctx = scope.context()
    var a = ctx.enqueue_create_buffer[DType.uint64](n)
    var b = ctx.enqueue_create_buffer[DType.uint64](n)
    var output = ctx.enqueue_create_buffer[DType.uint32](n * 32)
    ctx.enqueue_copy(a, left.unsafe_ptr())
    ctx.enqueue_copy(b, right.unsafe_ptr())
    var kernel = ctx.compile_function[_distinct_probe]()
    ctx.enqueue_function(
        kernel,
        a,
        b,
        output,
        UInt32(n),
        grid_dim=(n + 255) // 256,
        block_dim=256,
    )
    var actual = List[UInt32](length=n * 32, fill=0)
    ctx.enqueue_copy(actual.unsafe_ptr(), output)
    scope.synchronize()
    assert_equal(actual, expected)


def _ordered_probe(
    left: Pointer[UInt64, MutUntrackedOrigin],
    right: Pointer[UInt64, MutUntrackedOrigin],
    output: Pointer[UInt32, MutUntrackedOrigin],
    rows: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var a = left[unsafe_offset=row]
    var b = right[unsafe_offset=row]
    for tag in range(4):
        for minimum in range(2):
            for tie in range(2):
                var candidate_row = UInt32(1 if tie == 0 else 128)
                output[
                    unsafe_offset=row * 16 + tag * 4 + minimum * 2 + tie
                ] = UInt32(
                    ordered_better(
                        a, candidate_row, b, 64, UInt32(tag), Bool(minimum)
                    )
                )


def _check_ordered() raises:

    var edges: List[UInt64] = [
        0,
        0x80000000,
        1,
        0x80000001,
        0x3F800000,
        0xBF800000,
        0x7F800000,
        0xFF800000,
        0x7F800001,
        0x7FC12345,
        0xFFC54321,
        0x8000000000000000,
        0x7FFFFFFFFFFFFFFF,
        UInt64(1 << 60),
        UInt64(1 << 60) + 1,
        UInt64.max,
    ]
    var left = List[UInt64]()
    var right = List[UInt64]()
    var expected = List[UInt32]()
    var state = UInt64(41378391)
    for i in range(len(edges) * len(edges) + 4096):
        state = state * 6364136223846793005 + 1442695040888963407
        var a = state
        state = state * 6364136223846793005 + 1442695040888963407
        var b = state
        if i < len(edges) * len(edges):
            a = edges[i // len(edges)]
            b = edges[i % len(edges)]
        left.append(a)
        right.append(b)
        for tag in range(4):
            for minimum in range(2):
                for tie in range(2):
                    var equal = False
                    var less = False
                    var greater = False
                    var forced = False
                    var answer = False
                    if tag == 2:
                        var x = bitcast[DType.float32](UInt32(a))
                        var y = bitcast[DType.float32](UInt32(b))
                        if isnan(x) or isnan(y):
                            forced = True
                            answer = tie == 0 if isnan(x) and isnan(
                                y
                            ) else not isnan(x)
                        else:
                            equal = x == y
                            less = x < y
                            greater = x > y
                    elif tag == 3:
                        equal = Bool(a) == Bool(b)
                        less = not Bool(a) and Bool(b)
                        greater = Bool(a) and not Bool(b)
                    else:
                        var x = bitcast[DType.int64](a)
                        var y = bitcast[DType.int64](b)
                        if tag == 0:
                            x = Int64(bitcast[DType.int32](UInt32(a)))
                            y = Int64(bitcast[DType.int32](UInt32(b)))
                        equal = x == y
                        less = x < y
                        greater = x > y
                    if not forced:
                        answer = (
                            tie == 0 if equal else less if minimum else greater
                        )
                    expected.append(UInt32(answer))
    var n = len(left)
    var scope = Scope()
    var ctx = scope.context()
    var a = ctx.enqueue_create_buffer[DType.uint64](n)
    var b = ctx.enqueue_create_buffer[DType.uint64](n)
    var output = ctx.enqueue_create_buffer[DType.uint32](n * 16)
    ctx.enqueue_copy(a, left.unsafe_ptr())
    ctx.enqueue_copy(b, right.unsafe_ptr())
    var kernel = ctx.compile_function[_ordered_probe]()
    ctx.enqueue_function(
        kernel,
        a,
        b,
        output,
        UInt32(n),
        grid_dim=(n + 255) // 256,
        block_dim=256,
    )
    var actual = List[UInt32](length=n * 16, fill=0)
    ctx.enqueue_copy(actual.unsafe_ptr(), output)
    scope.synchronize()
    assert_equal(actual, expected)


# requires: metal
def test_metal_device_numeric_bits_validity_and_faults() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_numeric_bits()


# requires: metal
def test_metal_device_integer_floordiv_and_mod() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_divmod()


# requires: metal
def test_metal_device_null_nan_fill_and_equality() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_null_values()


# requires: metal
def test_metal_device_leaf_fill_validity_and_payloads() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_leaf_fill()


# requires: metal
def test_metal_device_distinct_equality_and_hash() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_distinct()


# requires: metal
def test_metal_device_ordered_comparisons_and_ties() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_ordered()
