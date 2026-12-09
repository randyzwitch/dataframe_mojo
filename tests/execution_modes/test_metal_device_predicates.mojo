"""Packed Boolean counts, predicates and ballots on the actual Metal device.

Expected counts and masks are computed on the host from the logical inputs;
offsets, tails and null bitmaps vary independently.
"""
# contract-group: execution.backends
from std.memory import Pointer, bitcast
from std.sys import size_of
from std.testing import assert_equal
from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.primitives import block
from max.gpu.host import DeviceContext
from dataframe import DataFrame, Series
from dataframe.expr import LIT_INT
from dataframe.storage.boolean import BoolColumn
from dataframe_metal.expression_format import (
    CASE_HEADER,
    CASE_TEST,
    CASE_JUMP,
    CASE_NULL,
    BOOL_COLUMN_COMPARISON,
)
from dataframe_metal.accelerator.gpu.logical_words import logical_word_partials
from dataframe_metal.accelerator.gpu.logical_predicates import (
    predicate_logical_partials,
)
from dataframe_metal.accelerator.gpu.compound_predicate import predicate_matches
from dataframe_metal.accelerator.gpu.typed_expression_value import (
    typed_expression_value,
)
from dataframe_metal.accelerator.gpu.multi_reduce import Bytes
from dataframe_metal.accelerator.gpu.typed_storage import NativeColumnAny
from dataframe_metal.accelerator.gpu.erased_input import (
    numeric_views,
    single_native_span,
)
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from tests.support.float_order import total_gt
from tests.support.metal_outcomes import require_metal


def _check_logical_words() raises:
    var ctx = DeviceContext(0, api="metal")
    comptime BYTES = 8192
    var values = List[UInt8]()
    var bits = List[UInt8]()
    for pattern in range(5):
        for byte in range(BYTES):
            values.append(
                UInt8(
                    0 if pattern
                    == 1 else 255 if pattern
                    == 2 else (byte * 37 + 7) % 256
                )
            )
            bits.append(
                UInt8(
                    0 if pattern
                    == 3 else 255 if pattern
                    == 4 else (byte * 53 + 11) % 256
                )
            )
    var expected_valid = List[UInt32]()
    var expected_true = List[UInt32]()
    var descriptors = List[List[Int]]()
    for pattern in range(5):
        for vo in [0, 1, 3, 7]:
            for bo in [0, 1, 3, 7, 4095]:
                for rows in [
                    0,
                    1,
                    7,
                    8,
                    31,
                    32,
                    33,
                    63,
                    64,
                    65,
                    255,
                    256,
                    257,
                    8193,
                    32769,
                ]:
                    for flags in range(4):
                        var n = UInt32(0)
                        var t = UInt32(0)
                        for row in range(rows):
                            var valid = flags & 2 == 0 or Bool(
                                (
                                    bits[pattern * BYTES + (bo + row) // 8]
                                    >> UInt8((bo + row) % 8)
                                )
                                & 1
                            )
                            var value = Bool(
                                (
                                    values[pattern * BYTES + (vo + row) // 8]
                                    >> UInt8((vo + row) % 8)
                                )
                                & 1
                            )
                            n += UInt32(valid)
                            t += UInt32(valid and value and flags & 1 != 0)
                        expected_valid.append(n)
                        expected_true.append(t)
                        descriptors.append([pattern, vo, bo, rows, flags])
    var dv = ctx.enqueue_create_buffer[DType.uint8](len(values))
    var db = ctx.enqueue_create_buffer[DType.uint8](len(bits))
    var output = ctx.enqueue_create_buffer[DType.uint32](len(descriptors) * 4)
    var actual = List[UInt32](length=len(descriptors) * 4, fill=UInt32.max)
    ctx.enqueue_copy(dv, values.unsafe_ptr())
    ctx.enqueue_copy(db, bits.unsafe_ptr())
    var kernel = ctx.compile_function[logical_word_partials]()
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    for index in range(len(descriptors)):
        ref d = descriptors[index]
        var v = dv.create_sub_buffer[DType.uint8](d[0] * BYTES, BYTES)
        var b = db.create_sub_buffer[DType.uint8](d[0] * BYTES, BYTES)
        var value_buffer = v.copy() if d[4] & 1 else empty.copy()
        var validity_buffer = b.copy() if d[4] & 2 else empty.copy()
        ctx.enqueue_function(
            kernel,
            value_buffer,
            validity_buffer,
            UInt32(d[1]),
            UInt32(d[2]),
            UInt32(d[3]),
            UInt32(d[4]),
            UInt32(512),
            output,
            UInt32(index * 4),
            grid_dim=2,
            block_dim=256,
        )
    ctx.enqueue_copy(actual.unsafe_ptr(), output)
    ctx.synchronize()
    for index in range(len(descriptors)):
        assert_equal(
            actual[index * 4] + actual[index * 4 + 2], expected_valid[index]
        )
        assert_equal(
            actual[index * 4 + 1] + actual[index * 4 + 3], expected_true[index]
        )
    _ = (dv^, db^, output^, actual^, values^, bits^, empty^)


def _logical_probe(
    program: Pointer[UInt64, MutUntrackedOrigin],
    boolean: Pointer[UInt8, MutUntrackedOrigin],
    integers: Pointer[Int32, MutUntrackedOrigin],
    boolean_bits: Pointer[UInt8, MutUntrackedOrigin],
    integer_bits: Pointer[UInt8, MutUntrackedOrigin],
    output: Pointer[UInt32, MutUntrackedOrigin],
    rows: UInt32,
    base: UInt32,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var mask = UInt32(0)
    var numbers = integers.unsafe_bitcast[UInt8]()
    for scenario in range(8):
        var selected = predicate_matches(
            program.unsafe_offset(scenario * 21),
            Int(base),
            row,
            boolean,
            numbers,
            boolean,
            boolean,
            boolean,
            boolean,
            boolean,
            boolean,
            boolean,
            boolean_bits,
            integer_bits,
            boolean_bits,
            boolean_bits,
            boolean_bits,
            boolean_bits,
            boolean_bits,
            boolean_bits,
            boolean_bits,
        )
        mask |= UInt32(selected) << UInt32(scenario)
    output[unsafe_offset=row] = mask


def _check_bool_predicates() raises:

    var rows = 4096
    var capacity = rows + 128
    var booleans = List[UInt8](length=(capacity + 15) // 8, fill=0)
    var numbers = List[Int32]()
    var bool_bits = List[UInt8](length=(capacity + 15) // 8, fill=0)
    var int_bits = List[UInt8](length=(capacity + 15) // 8, fill=0)
    for i in range(capacity):
        if i % 5 < 2:
            booleans[(i + 5) // 8] |= UInt8(1 << ((i + 5) % 8))
        numbers.append(Int32(i % 7 - 3))
        if i % 11 != 0:
            bool_bits[(i + 3) // 8] |= UInt8(1 << ((i + 3) % 8))
        if i % 13 != 0:
            int_bits[(i + 7) // 8] |= UInt8(1 << ((i + 7) % 8))
    var program = List[UInt64](length=8 * 21, fill=0)
    for scenario in range(8):
        var at = scenario * 21
        program[at] = UInt64(1 if scenario < 4 else 2)
        # Cases: b, ~b, is_null(b), is_not_null(b), b&n, b|n,
        # b|~n, ~(b&n). Each leaf carries its own SQL validity.
        program[at + 1] = UInt64(
            2 if scenario < 4 else 8 if scenario == 4 else 14
        )
        var inverted = scenario == 1 or scenario == 3 or scenario == 7
        var comparison = (
            BOOL_COLUMN_COMPARISON if scenario != 2 and scenario != 3 else 0
        )
        program[at + 9] = 0
        program[at + 10] = (
            UInt64(3)
            | (UInt64(1) << 32)
            | (UInt64(3) << 33)
            | (UInt64(5) << 35)
        )
        program[at + 14] = UInt64(
            3 | (1 << 2) | (Int(inverted) << 4) | (comparison << 5)
        )
        if scenario >= 4:
            program[at + 15] = 1
            program[at + 16] = UInt64(7) | (UInt64(1) << 32)
            program[at + 17] = 1
            program[at + 18] = UInt64(Int32.max)
            program[at + 20] = UInt64(
                3 | (Int(scenario == 6 or scenario == 7) << 4)
            )
    var scope = Scope()
    var ctx = scope.context()
    var metadata = ctx.enqueue_create_buffer[DType.uint64](len(program))
    var boolean = ctx.enqueue_create_buffer[DType.uint8](len(booleans))
    var integer = ctx.enqueue_create_buffer[DType.int32](capacity)
    var bbits = ctx.enqueue_create_buffer[DType.uint8](len(bool_bits))
    var nbits = ctx.enqueue_create_buffer[DType.uint8](len(int_bits))
    var output = ctx.enqueue_create_buffer[DType.uint32](rows)
    ctx.enqueue_copy(metadata, program.unsafe_ptr())
    ctx.enqueue_copy(boolean, booleans.unsafe_ptr())
    ctx.enqueue_copy(integer, numbers.unsafe_ptr())
    ctx.enqueue_copy(bbits, bool_bits.unsafe_ptr())
    ctx.enqueue_copy(nbits, int_bits.unsafe_ptr())
    var kernel = ctx.compile_function[_logical_probe]()
    for base in [0, 1, 5, 127]:
        ctx.enqueue_function(
            kernel,
            metadata,
            boolean,
            integer,
            bbits,
            nbits,
            output,
            UInt32(rows),
            UInt32(base),
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        var actual = List[UInt32](length=rows, fill=0)
        ctx.enqueue_copy(actual.unsafe_ptr(), output)
        scope.synchronize()
        for row in range(rows):
            var i = base + row
            var bv = i % 11 != 0
            var nv = i % 13 != 0
            var b = i % 5 < 2
            var n = i % 7 - 3 > 0
            var expected = UInt32(0)
            var answers = [
                bv and b,
                bv and not b,
                not bv,
                bv,
                bv and b and nv and n,
                (bv and b) or (nv and n),
                (bv and b) or (nv and not n),
                (bv and not b) or (nv and not n),
            ]
            for scenario in range(8):
                expected |= UInt32(answers[scenario]) << UInt32(scenario)
            assert_equal(actual[row], expected)


def _storage_probe(
    values: Pointer[UInt8, MutUntrackedOrigin],
    bits: Pointer[UInt8, MutUntrackedOrigin],
    program: Pointer[UInt64, MutUntrackedOrigin],
    output: Pointer[UInt32, MutUntrackedOrigin],
    rows: UInt32,
):
    var row = global_idx.x
    if row < Int(rows):
        output[unsafe_offset=row] = UInt32(
            predicate_matches(
                program,
                0,
                row,
                values,
                values,
                values,
                values,
                values,
                values,
                values,
                values,
                values,
                bits,
                bits,
                bits,
                bits,
                bits,
                bits,
                bits,
                bits,
                bits,
            )
        )


def _check_bool_storage() raises:

    var checks = 0
    var values = List[Bool]()
    var valid = List[Bool]()
    for row in range(1024):
        values.append(row % 5 < 2)
        valid.append(row % 11 != 0)
    var original = Series("b", BoolColumn(values, valid))
    var scope = Scope()
    var ctx = scope.context()
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var kernel = ctx.compile_function[_storage_probe]()
    for offset in range(8):
        var sliced = original.slice(offset, 513)
        var shared = Series._from_chunks(
            [sliced.slice(0, 129), sliced.slice(129, 384)]
        )
        # Independently owned chunks exercise packed bitmap concatenation.
        var left_values = List[Bool]()
        var right_values = List[Bool]()
        var left_valid = List[Bool]()
        var right_valid = List[Bool]()
        for i in range(513):
            if i < 129:
                left_values.append((i + offset) % 5 < 2)
                left_valid.append((i + offset) % 11 != 0)
            else:
                right_values.append((i + offset) % 5 < 2)
                right_valid.append((i + offset) % 11 != 0)
        var independent = Series._from_chunks(
            [
                Series("b", BoolColumn(left_values, left_valid)),
                Series("b", BoolColumn(right_values, right_valid)),
            ]
        )
        assert_equal(single_native_span(shared), True)
        assert_equal(single_native_span(independent), False)
        for layout in range(3):
            var source = (
                sliced.copy() if layout
                == 0 else shared.copy() if layout
                == 1 else independent.copy()
            )
            var frame = DataFrame([source^])
            for zero_copy in [False, True]:
                for coalesce in [False, True]:
                    var owners = List[NativeColumnAny]()
                    var views = numeric_views(
                        frame,
                        "b",
                        scope,
                        zero_copy,
                        empty,
                        owners,
                        coalesce=coalesce,
                    )
                    var base = offset
                    for original_view in views:
                        for skip in [0, 3]:
                            var view = original_view.view(
                                skip, original_view.rows - skip
                            )
                            var program = List[UInt64](length=15, fill=0)
                            program[0] = 1
                            program[1] = 2
                            program[10] = (
                                UInt64(view.bit_offset)
                                | (UInt64(view.nullable) << 32)
                                | (UInt64(3) << 33)
                                | (UInt64(view.value_bit_offset) << 35)
                            )
                            program[14] = UInt64(
                                3 | (1 << 2) | (BOOL_COLUMN_COMPARISON << 5)
                            )
                            var metadata = ctx.enqueue_create_buffer[
                                DType.uint64
                            ](15)
                            var output = ctx.enqueue_create_buffer[
                                DType.uint32
                            ](view.rows)
                            ctx.enqueue_copy(metadata, program.unsafe_ptr())
                            ctx.enqueue_function(
                                kernel,
                                view.values,
                                view.bits,
                                metadata,
                                output,
                                UInt32(view.rows),
                                grid_dim=(view.rows + 255) // 256,
                                block_dim=256,
                            )
                            var actual = List[UInt32](length=view.rows, fill=0)
                            ctx.enqueue_copy(actual.unsafe_ptr(), output)
                            scope.synchronize()
                            for i in range(view.rows):
                                var row = base + skip + i
                                assert_equal(
                                    actual[i],
                                    UInt32(row % 5 < 2 and row % 11 != 0),
                                )
                                checks += 1
                        base += original_view.rows


def _ballots_case_partials(
    n: Bytes,
    b: Bytes,
    nb: Bytes,
    bb: Bytes,
    empty: Bytes,
    meta: Pointer[UInt64, UntrackedOrigin[mut=False]],
    rows: UInt32,
    stride: UInt32,
    case_at: UInt32,
    output: Pointer[UInt32, MutUntrackedOrigin],
):
    var row = global_idx.x
    var nk = UInt32(0)
    var nt = UInt32(0)
    var nf = UInt32(0)
    while row < Int(rows):
        if predicate_matches(
            meta.unsafe_offset(Int(meta[unsafe_offset=1])),
            0,
            row,
            n,
            b,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            nb,
            bb,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
        ):
            var answer = typed_expression_value(
                meta.unsafe_offset(Int(case_at)),
                8,
                0,
                row,
                True,
                n,
                b,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                nb,
                bb,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                UInt32(1),
                empty,
                empty,
            )
            nk += 1
            nt += UInt32(answer[1] and answer[0] != 0)
            nf += UInt32(answer[1] and answer[0] == 0)
        row += Int(stride)
    var k = block.sum[block_size=256, broadcast=False](nk)
    var t = block.sum[block_size=256, broadcast=False](nt)
    var f = block.sum[block_size=256, broadcast=False](nf)
    if thread_idx.x == 0:
        output[unsafe_offset=block_idx.x * 3] = k
        output[unsafe_offset=block_idx.x * 3 + 1] = t
        output[unsafe_offset=block_idx.x * 3 + 2] = f


def _ballots_numeric_clause(
    mut words: List[UInt64],
    at: Int,
    tag: Int,
    nullable: Bool,
    selection: Bool,
    inverted: Bool = False,
):
    words[at + 1] = 8 | (UInt64(nullable) << 32) | (UInt64(tag) << 33)
    words[at + 2] = bitcast[DType.uint64](Int64(-7 if selection else 1))
    words[at + 3] = UInt64(Int64.max)
    words[at + 4] = UInt64(
        bitcast[DType.uint32](Float32(-8 if selection else 0))
    ) | (UInt64(0x7F800000) << 32)
    words[at + 5] = UInt64(2 if tag == 2 else 3) | (UInt64(inverted) << 4)


def _ballots_boolean_clause(
    mut words: List[UInt64], at: Int, nullable: Bool, inverted: Bool = False
):
    words[at] = 1
    words[at + 1] = (
        12 | (UInt64(nullable) << 32) | (UInt64(3) << 33) | (UInt64(2) << 35)
    )
    words[at + 5] = (
        (UInt64(BOOL_COLUMN_COMPARISON) << 5) | 4 | (UInt64(inverted) << 4)
    )


def _ballots_run_check[
    D: DType
](ctx: DeviceContext, rows: Int, nullable: Bool, filtered: Bool,) raises:
    comptime TAG = 0 if D == DType.int32 else 1 if D == DType.int64 else 2
    var values = List[Scalar[D]](capacity=rows + 5)
    var bvalues = List[UInt8](length=(rows + 17) // 8, fill=0)
    var nbits = List[UInt8](length=(rows + 15) // 8, fill=0)
    var bbits = List[UInt8](length=(rows + 19) // 8, fill=0)
    var expected = List[UInt32](length=3, fill=0)
    for physical in range(rows + 5):
        var value = Scalar[D](physical % 32 - 16)
        comptime if D == DType.float32:
            if physical % 8 == 0:
                value = Scalar[D](bitcast[DType.float32](UInt32(0x7FC12345)))
        var nv = not nullable or physical % 16 not in [1, 2]
        var bv = not nullable or physical % 8 != 3
        var b = (physical // 2) % 2 == 0
        values.append(value)
        if b:
            bvalues[(physical + 5) // 8] |= UInt8(1) << UInt8(
                (physical + 5) % 8
            )
        if nv:
            nbits[(physical + 3) // 8] |= UInt8(1) << UInt8((physical + 3) % 8)
        if bv:
            bbits[(physical + 7) // 8] |= UInt8(1) << UInt8((physical + 7) % 8)
        if physical >= 5 and (
            not filtered or (nv and total_gt(value, Scalar[D](-8)))
        ):
            expected[0] += 1
            var positive = total_gt(value, Scalar[D](0))
            if (nv and positive) or (bv and b):
                expected[1] += 1
            if nv and not positive and bv and not b:
                expected[2] += 1
    var selection_words = 15 if filtered else 9
    var pos = 4 + selection_words
    var neg = pos + 21
    var old = neg + 21
    var words = List[UInt64](length=old + 32 + 42, fill=0)
    words[0] = 1
    words[1] = 4
    words[2] = UInt64(pos)
    words[3] = UInt64(neg)
    words[4] = UInt64(filtered)
    words[5] = 2 if filtered else 1
    if filtered:
        _ballots_numeric_clause(words, 13, TAG, nullable, True)
    for offset in [pos, neg]:
        words[offset] = 2
    words[pos + 1] = 14
    words[neg + 1] = 8
    _ballots_boolean_clause(words, pos + 9, nullable)
    _ballots_numeric_clause(words, pos + 15, TAG, nullable, False)
    _ballots_boolean_clause(words, neg + 9, nullable, True)
    _ballots_numeric_clause(words, neg + 15, TAG, nullable, False, True)
    words[old] = UInt64(CASE_HEADER)
    words[old + 4] = UInt64(CASE_TEST)
    words[old + 5] = 32
    words[old + 7] = 4
    words[old + 8] = UInt64(LIT_INT)
    words[old + 11] = 1
    words[old + 12] = UInt64(CASE_JUMP)
    words[old + 15] = 8
    words[old + 16] = UInt64(CASE_TEST)
    words[old + 17] = 53
    words[old + 19] = 7
    words[old + 20] = UInt64(LIT_INT)
    words[old + 24] = UInt64(CASE_JUMP)
    words[old + 27] = 8
    words[old + 28] = UInt64(CASE_NULL)
    for i in range(21):
        words[old + 32 + i] = words[pos + i]
        words[old + 53 + i] = words[neg + i]
    var blocks = 2
    var dv = ctx.enqueue_create_buffer[D](rows + 5)
    var db = ctx.enqueue_create_buffer[DType.uint8](len(bvalues))
    var dn = ctx.enqueue_create_buffer[DType.uint8](len(nbits))
    var dvalid = ctx.enqueue_create_buffer[DType.uint8](len(bbits))
    var dm = ctx.enqueue_create_buffer[DType.uint64](len(words))
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var output = ctx.enqueue_create_buffer[DType.uint32](blocks * 3)
    ctx.enqueue_copy(dv, values.unsafe_ptr())
    ctx.enqueue_copy(db, bvalues.unsafe_ptr())
    ctx.enqueue_copy(dn, nbits.unsafe_ptr())
    ctx.enqueue_copy(dvalid, bbits.unsafe_ptr())
    ctx.enqueue_copy(dm, words.unsafe_ptr())
    ctx.synchronize()
    var nview = dv.create_sub_buffer[DType.uint8](
        5 * size_of[Scalar[D]]() if rows else 0,
        max(1, rows * size_of[Scalar[D]]()),
    )
    var bview = db.create_sub_buffer[DType.uint8](1, (rows + 9) // 8)
    # Zero-row probes still pass valid one-byte argument windows.
    if not rows:
        nview = dv.create_sub_buffer[DType.uint8](0, 1)
    for mode in range(2):
        if mode:
            ctx.enqueue_function[predicate_logical_partials](
                nview,
                bview,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                dn,
                dvalid,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                dm,
                UInt32(rows),
                UInt32(blocks * 256),
                UInt32(0),
                output,
                grid_dim=blocks,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[_ballots_case_partials](
                nview,
                bview,
                dn,
                dvalid,
                empty,
                dm,
                UInt32(rows),
                UInt32(blocks * 256),
                UInt32(old),
                output,
                grid_dim=blocks,
                block_dim=256,
            )
        var host = List[UInt32](length=blocks * 3, fill=UInt32.max)
        ctx.enqueue_copy(host.unsafe_ptr(), output)
        ctx.synchronize()
        for field in range(3):
            var total = UInt32(0)
            for block in range(blocks):
                total += host[block * 3 + field]
            assert_equal(
                total,
                expected[field],
                "tag="
                + String(TAG)
                + " rows="
                + String(rows)
                + " nullable="
                + String(nullable)
                + " filtered="
                + String(filtered)
                + " ballot="
                + String(mode)
                + " field="
                + String(field),
            )
    _ = (
        values^,
        bvalues^,
        nbits^,
        bbits^,
        words^,
        dv^,
        db^,
        dn^,
        dvalid^,
        dm^,
        empty^,
        output^,
        nview^,
        bview^,
    )


def _check_ballots() raises:
    var ctx = DeviceContext(0, api="metal")
    comptime for i in range(3):
        comptime D = DType.int32 if i == 0 else DType.int64 if i == 1 else DType.float32
        for rows in [0, 1, 31, 32, 33, 129, 257, 65536]:
            for nullable in [False, True]:
                for filtered in [False, True]:
                    _ballots_run_check[D](ctx, rows, nullable, filtered)


# requires: metal
def test_metal_device_packed_word_true_and_valid_counts() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_logical_words()


# requires: metal
def test_metal_device_bool_predicate_offsets_and_composition() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_bool_predicates()


# requires: metal
def test_metal_device_packed_bool_storage_views() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_bool_storage()


# requires: metal
def test_metal_device_selection_and_kleene_ballots() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_ballots()
