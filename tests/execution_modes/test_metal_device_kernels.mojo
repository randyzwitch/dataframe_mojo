"""Production value interpreter, composed scan and grouped kernels on Metal.

Metadata is packed by hand, without the CPU planner, and every expected value
is written out or computed from the logical inputs.
"""
# contract-group: execution.backends
from std.math import abs
from std.memory import Pointer, bitcast
from std.sys import size_of
from std.testing import assert_equal
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from dataframe.expr import (
    COL,
    LIT_INT,
    ADD,
    MUL,
    NEG,
    ABS,
    FILL_NULL,
    FLOORDIV,
    DIV,
    CLIP_LOW,
    CLIP_HIGH,
    FILL_NAN,
    CAST,
)
from dataframe_metal.expression_format import (
    TREE_OP,
    TYPED_HEADER,
    TYPED_CHAIN,
    CASE_HEADER,
    CASE_TEST,
    CASE_JUMP,
    CASE_NULL,
    SCALAR_FIELD_SHIFT,
    VALUE_TYPE_SHIFT,
)
from dataframe_metal.accelerator.gpu.typed_expression_value import (
    typed_expression_value,
)
from dataframe_metal.accelerator.gpu.expression_value import expression_value
from dataframe_metal.accelerator.gpu.composed_reduce import (
    mixed_partials,
    INT32_COUNT_SHIFT,
)
from dataframe_metal.accelerator.gpu.group_cached import (
    cached_grouped_partials,
)
from dataframe_metal.accelerator.gpu.group_general import (
    initialize_general_groups,
    general_grouped_partials,
    resolve_general_int64,
)
from dataframe_metal.group_layout import GroupLayout
from dataframe_metal.exact_float import finish_float_bins
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from tests.support.metal_outcomes import require_metal


def _value_stack_probe[
    fast: Bool
](
    programs: Pointer[UInt64, UntrackedOrigin[mut=False]],
    output: Pointer[UInt64, MutUntrackedOrigin],
):
    var index = global_idx.x
    if index >= 6144:
        return
    var scenario = index % 24
    var at = scenario * 64
    var empty = programs.unsafe_offset(24 * 64).unsafe_bitcast[UInt8]()
    var answer: Tuple[UInt64, Bool, UInt32]
    comptime if fast:
        answer = expression_value[False, True](
            programs.unsafe_offset(at + 4),
            Int(programs[unsafe_offset=at]),
            0,
            0,
            UInt32(programs[unsafe_offset=at + 1]),
            Bool(programs[unsafe_offset=at + 2]),
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
        )
    else:
        answer = typed_expression_value(
            programs.unsafe_offset(at + 4),
            Int(programs[unsafe_offset=at]),
            0,
            0,
            Bool(programs[unsafe_offset=at + 2]),
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            UInt32(programs[unsafe_offset=at + 1]),
            empty,
            empty,
        )
    output[unsafe_offset=index * 3] = answer[0]
    output[unsafe_offset=index * 3 + 1] = UInt64(answer[1])
    output[unsafe_offset=index * 3 + 2] = UInt64(answer[2])


def _value_stack_write_node(
    mut words: List[UInt64], at: Int, op: Int, tag: Int, literal: UInt64 = 0
):
    words[at] = UInt64(op)
    words[at + 2] = UInt64(tag + 1) << VALUE_TYPE_SHIFT
    words[at + 3] = literal


def _check_value_stack() raises:
    var words = List[UInt64](length=24 * 64 + 1, fill=0)
    var expected = List[UInt64]()
    var validity = List[UInt64]()
    var faults = List[UInt64]()
    # 0: i32 overflow
    words[0] = 4
    words[1] = 0
    words[2] = 1
    words[4] = UInt64(TYPED_HEADER)
    words[8] = UInt64(LIT_INT)
    words[10] = UInt64(1) << VALUE_TYPE_SHIFT
    words[11] = 2147483647
    words[12] = UInt64(LIT_INT)
    words[14] = UInt64(1) << VALUE_TYPE_SHIFT
    words[15] = 1
    words[16] = UInt64(ADD)
    words[18] = UInt64(1) << VALUE_TYPE_SHIFT
    expected.append(0)
    validity.append(1)
    faults.append(1)
    # 1: i64 neg minimum
    words[64] = 3
    words[65] = 1
    words[66] = 1
    words[68] = UInt64(TYPED_HEADER)
    words[72] = UInt64(LIT_INT)
    words[74] = UInt64(2) << VALUE_TYPE_SHIFT
    words[75] = 9223372036854775808
    words[76] = UInt64(NEG)
    words[78] = UInt64(2) << VALUE_TYPE_SHIFT
    expected.append(0)
    validity.append(1)
    faults.append(1)
    # 2: i64 quotient overflow
    words[128] = 4
    words[129] = 1
    words[130] = 1
    words[132] = UInt64(TYPED_HEADER)
    words[136] = UInt64(LIT_INT)
    words[138] = UInt64(2) << VALUE_TYPE_SHIFT
    words[139] = 9223372036854775808
    words[140] = UInt64(LIT_INT)
    words[142] = UInt64(2) << VALUE_TYPE_SHIFT
    words[143] = 18446744073709551615
    words[144] = UInt64(FLOORDIV)
    words[146] = UInt64(2) << VALUE_TYPE_SHIFT
    expected.append(0)
    validity.append(1)
    faults.append(1)
    # 3: integer zero divisor
    words[192] = 4
    words[193] = 1
    words[194] = 1
    words[196] = UInt64(TYPED_HEADER)
    words[200] = UInt64(LIT_INT)
    words[202] = UInt64(2) << VALUE_TYPE_SHIFT
    words[203] = 3
    words[204] = UInt64(LIT_INT)
    words[206] = UInt64(2) << VALUE_TYPE_SHIFT
    words[208] = UInt64(FLOORDIV)
    words[210] = UInt64(2) << VALUE_TYPE_SHIFT
    expected.append(0)
    validity.append(0)
    faults.append(0)
    # 4: strict narrowing cast
    words[256] = 3
    words[257] = 0
    words[258] = 1
    words[260] = UInt64(TYPED_HEADER)
    words[264] = UInt64(LIT_INT)
    words[266] = UInt64(2) << VALUE_TYPE_SHIFT
    words[267] = 9223372036854775807
    words[268] = UInt64(CAST)
    words[270] = UInt64(1) << VALUE_TYPE_SHIFT
    words[271] = 257
    expected.append(0)
    validity.append(0)
    faults.append(1)
    # 5: nullable narrowing cast
    words[320] = 3
    words[321] = 0
    words[322] = 1
    words[324] = UInt64(TYPED_HEADER)
    words[328] = UInt64(LIT_INT)
    words[330] = UInt64(2) << VALUE_TYPE_SHIFT
    words[331] = 9223372036854775807
    words[332] = UInt64(CAST)
    words[334] = UInt64(1) << VALUE_TYPE_SHIFT
    words[335] = 256
    expected.append(0)
    validity.append(0)
    faults.append(0)
    # 6: float divide count skips arithmetic
    words[384] = 4
    words[385] = 2
    words[386] = 0
    words[388] = UInt64(TYPED_HEADER)
    words[392] = UInt64(LIT_INT)
    words[394] = UInt64(3) << VALUE_TYPE_SHIFT
    words[395] = 1065353216
    words[396] = UInt64(LIT_INT)
    words[398] = UInt64(3) << VALUE_TYPE_SHIFT
    words[400] = UInt64(DIV)
    words[402] = UInt64(3) << VALUE_TYPE_SHIFT
    expected.append(0)
    validity.append(1)
    faults.append(0)
    # 7: float divide requests adjudication
    words[448] = 4
    words[449] = 2
    words[450] = 1
    words[452] = UInt64(TYPED_HEADER)
    words[456] = UInt64(LIT_INT)
    words[458] = UInt64(3) << VALUE_TYPE_SHIFT
    words[459] = 1065353216
    words[460] = UInt64(LIT_INT)
    words[462] = UInt64(3) << VALUE_TYPE_SHIFT
    words[464] = UInt64(DIV)
    words[466] = UInt64(3) << VALUE_TYPE_SHIFT
    expected.append(0)
    validity.append(1)
    faults.append(2)
    # 8: header forces float for count
    words[512] = 4
    words[513] = 2
    words[514] = 0
    words[516] = UInt64(TYPED_HEADER)
    words[519] = 1
    words[520] = UInt64(LIT_INT)
    words[522] = UInt64(3) << VALUE_TYPE_SHIFT
    words[523] = 1065353216
    words[524] = UInt64(LIT_INT)
    words[526] = UInt64(3) << VALUE_TYPE_SHIFT
    words[528] = UInt64(DIV)
    words[530] = UInt64(3) << VALUE_TYPE_SHIFT
    expected.append(0)
    validity.append(1)
    faults.append(2)
    # 9: eager checked fault survives null
    words[576] = 6
    words[577] = 0
    words[578] = 1
    words[580] = UInt64(TYPED_HEADER)
    words[584] = UInt64(LIT_INT)
    words[586] = UInt64(1) << VALUE_TYPE_SHIFT
    words[587] = 2147483647
    words[588] = UInt64(LIT_INT)
    words[590] = UInt64(1) << VALUE_TYPE_SHIFT
    words[591] = 1
    words[592] = UInt64(ADD)
    words[594] = UInt64(1) << VALUE_TYPE_SHIFT
    words[596] = UInt64(CASE_NULL)
    words[600] = UInt64(MUL)
    words[602] = UInt64(1) << VALUE_TYPE_SHIFT
    expected.append(0)
    validity.append(0)
    faults.append(1)
    # 10: untagged integer arithmetic
    words[640] = 3
    words[641] = 1
    words[642] = 1
    words[644] = UInt64(LIT_INT)
    words[647] = 18446744073709551609
    words[648] = UInt64(LIT_INT)
    words[651] = 3
    words[652] = UInt64(FLOORDIV)
    expected.append(18446744073709551613)
    validity.append(1)
    faults.append(0)
    # 11: untagged Float32 clip
    words[704] = 3
    words[705] = 2
    words[706] = 1
    words[708] = UInt64(LIT_INT)
    words[711] = 3221225472
    words[712] = UInt64(LIT_INT)
    words[715] = 3212836864
    words[716] = UInt64(CLIP_LOW)
    expected.append(3212836864)
    validity.append(1)
    faults.append(0)
    # 12: lazy CASE
    words[768] = 8
    words[769] = 0
    words[770] = 1
    words[772] = UInt64(CASE_HEADER)
    words[776] = UInt64(CASE_TEST)
    words[777] = 48
    words[779] = 5
    words[780] = UInt64(LIT_INT)
    words[783] = 7
    words[784] = UInt64(CASE_JUMP)
    words[787] = 8
    words[788] = UInt64(LIT_INT)
    words[792] = UInt64(LIT_INT)
    words[795] = 2147483647
    words[796] = UInt64(LIT_INT)
    words[799] = 1
    words[800] = UInt64(ADD)
    words[820] = 0
    words[821] = 1
    expected.append(7)
    validity.append(1)
    faults.append(0)
    # 13: lazy CASE
    words[832] = 8
    words[833] = 0
    words[834] = 1
    words[836] = UInt64(CASE_HEADER)
    words[840] = UInt64(CASE_TEST)
    words[841] = 48
    words[843] = 5
    words[844] = UInt64(CASE_NULL)
    words[848] = UInt64(CASE_JUMP)
    words[851] = 8
    words[852] = UInt64(LIT_INT)
    words[856] = UInt64(LIT_INT)
    words[859] = 2147483647
    words[860] = UInt64(LIT_INT)
    words[863] = 1
    words[864] = UInt64(ADD)
    words[884] = 0
    words[885] = 1
    expected.append(0)
    validity.append(0)
    faults.append(0)
    # 14: lazy CASE
    words[896] = 8
    words[897] = 0
    words[898] = 1
    words[900] = UInt64(CASE_HEADER)
    words[904] = UInt64(CASE_TEST)
    words[905] = 48
    words[907] = 5
    words[908] = UInt64(LIT_INT)
    words[911] = 7
    words[912] = UInt64(CASE_JUMP)
    words[915] = 8
    words[916] = UInt64(LIT_INT)
    words[920] = UInt64(LIT_INT)
    words[923] = 2147483647
    words[924] = UInt64(LIT_INT)
    words[927] = 1
    words[928] = UInt64(ADD)
    words[948] = 0
    words[949] = 0
    expected.append(0)
    validity.append(1)
    faults.append(1)
    # 15: lazy CASE
    words[960] = 8
    words[961] = 0
    words[962] = 1
    words[964] = UInt64(CASE_HEADER)
    words[968] = UInt64(CASE_TEST)
    words[969] = 48
    words[971] = 5
    words[972] = UInt64(CASE_NULL)
    words[976] = UInt64(CASE_JUMP)
    words[979] = 8
    words[980] = UInt64(LIT_INT)
    words[984] = UInt64(LIT_INT)
    words[987] = 2147483647
    words[988] = UInt64(LIT_INT)
    words[991] = 1
    words[992] = UInt64(ADD)
    words[1012] = 0
    words[1013] = 0
    expected.append(0)
    validity.append(1)
    faults.append(1)
    # COUNT must load the NaN payload when either program header requests it.
    words[24 * 64] = 0x7FC12345
    for scenario in range(16, 18):
        var at = scenario * 64
        words[at] = 4
        words[at + 1] = 2
        words[at + 2] = 0
        words[at + 4] = UInt64(TYPED_HEADER if scenario == 16 else CASE_HEADER)
        words[at + 7] = 1
        words[at + 8] = UInt64(COL)
        words[at + 10] = (
            UInt64(3) << VALUE_TYPE_SHIFT
        ) if scenario == 16 else UInt64(0)
        words[at + 12] = UInt64(CASE_NULL)
        words[at + 16] = UInt64(FILL_NAN)
        words[at + 18] = (
            UInt64(3) << VALUE_TYPE_SHIFT
        ) if scenario == 16 else UInt64(0)
        expected.append(0)
        validity.append(0)
        faults.append(0)
    # Mixed-width unary/unary/binary chain; retain each Float32 boundary.
    var base = 18 * 64
    words[base] = 6
    words[base + 2] = 1
    words[base + 4] = UInt64(TYPED_HEADER)
    _value_stack_write_node(words, base + 8, LIT_INT, 0, 7)
    _value_stack_write_node(words, base + 12, NEG, 0)
    _value_stack_write_node(words, base + 16, CAST, 2, 1)
    _value_stack_write_node(words, base + 20, LIT_INT, 2, 0x40000000)
    _value_stack_write_node(words, base + 24, DIV, 2)
    expected.append(0xC0600000)
    validity.append(1)
    faults.append(0)
    # Four operations exercise the scalar-loop path beyond the short schedule.
    base = 19 * 64
    words[base] = 9
    words[base + 2] = 1
    words[base + 4] = UInt64(TYPED_HEADER)
    _value_stack_write_node(words, base + 8, LIT_INT, 0, 18446744073709551609)
    _value_stack_write_node(words, base + 12, ABS, 0)
    for step in range(3):
        _value_stack_write_node(words, base + 16 + step * 8, LIT_INT, 0, 1)
        _value_stack_write_node(words, base + 20 + step * 8, ADD, 0)
    expected.append(10)
    validity.append(1)
    faults.append(0)
    # A checked right subtree stays on the general path and remains eager.
    base = 20 * 64
    words[base] = 5
    words[base + 2] = 1
    words[base + 4] = UInt64(TYPED_HEADER)
    _value_stack_write_node(words, base + 8, CASE_NULL, 0)
    _value_stack_write_node(words, base + 12, LIT_INT, 1, 9223372036854775807)
    _value_stack_write_node(words, base + 16, CAST, 0, 257)
    _value_stack_write_node(words, base + 20, FILL_NULL, 0)
    expected.append(0)
    validity.append(0)
    faults.append(1)
    words[base + 5] = 72
    words[base + 7] = 4 | (UInt64(2) << 8)
    # COUNT observes the NaN replacement before a second fill restores validity.
    base = 21 * 64
    words[base] = 6
    words[base + 4] = UInt64(TYPED_HEADER)
    words[base + 7] = 1
    _value_stack_write_node(words, base + 8, COL, 2)
    _value_stack_write_node(words, base + 12, CASE_NULL, 0)
    _value_stack_write_node(words, base + 16, FILL_NAN, 2)
    _value_stack_write_node(words, base + 20, LIT_INT, 2, 0x40000000)
    _value_stack_write_node(words, base + 24, FILL_NULL, 2)
    expected.append(0x40000000)
    validity.append(1)
    faults.append(0)
    # Deep right trees cover the four- and eight-register entry points.
    for scenario in range(22, 24):
        base = scenario * 64
        var leaves = 4 if scenario == 22 else 5
        words[base] = UInt64(leaves * 2)
        words[base + 2] = 1
        words[base + 4] = UInt64(TYPED_HEADER)
        words[base + 7] = 4 | (UInt64(leaves) << 8)
        var slots = UInt64(0)
        for i in range(leaves):
            _value_stack_write_node(
                words, base + 8 + i * 4, LIT_INT, 0, UInt64(i + 1)
            )
            slots |= UInt64(i) << UInt64(i * 3)
        for i in range(leaves - 1):
            var index = leaves + i
            _value_stack_write_node(words, base + 8 + index * 4, ADD, 0)
            slots |= UInt64(leaves - i - 2) << UInt64(index * 3)
        words[base + 5] = slots
        expected.append(UInt64(leaves * (leaves + 1) // 2))
        validity.append(1)
        faults.append(0)
    for scenario in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 18, 19, 21]:
        var base = scenario * 64
        var at = 2
        var steps = 0
        var unary_mask = UInt64(0)
        while at < Int(words[base]):
            if words[base + 4 + at * 4] in [UInt64(NEG), UInt64(CAST)]:
                unary_mask |= UInt64(1) << UInt64(steps)
                at += 1
            else:
                at += 2
            steps += 1
        words[base + 7] |= 2 | (UInt64(steps) << 8) | (unary_mask << 16)
    var scope = Scope()
    var ctx = scope.context()
    var programs = ctx.enqueue_create_buffer[DType.uint64](len(words))
    var result = ctx.enqueue_create_buffer[DType.uint64](6144 * 3)
    ctx.enqueue_copy(programs, words.unsafe_ptr())
    var actual = List[UInt64](length=6144 * 3, fill=0)
    comptime for fast in range(2):
        ctx.enqueue_function[_value_stack_probe[Bool(fast)]](
            programs, result, grid_dim=24, block_dim=256
        )
        ctx.enqueue_copy(actual.unsafe_ptr(), result)
        scope.synchronize()
        for i in range(6144):
            assert_equal(actual[i * 3], expected[i % 24])
            assert_equal(actual[i * 3 + 1], validity[i % 24])
            assert_equal(actual[i * 3 + 2], faults[i % 24])
    scope.mark_success()


def _scalar_fields_node(
    mut words: List[UInt64], at: Int, op: Int, literal: UInt64 = 0
):
    words[at] = UInt64(op)
    words[at + 2] = UInt64(1) << VALUE_TYPE_SHIFT
    words[at + 3] = literal


def _scalar_fields_run_check[D: DType](nullable: Bool, direct: Bool) raises:
    comptime ROWS = 65536
    comptime BLOCKS = 2
    var words = List[UInt64](length=100, fill=0)
    words[0] = ROWS
    words[1] = BLOCKS * 256
    words[3] = BLOCKS * 2
    words[14] = 3 | (UInt64(3) << 4) | (UInt64(3) << 8) | (UInt64(2) << 16)
    comptime if D == DType.int32:
        words[14] |= UInt64(2) << UInt64(INT32_COUNT_SHIFT)
    if direct:
        words[14] |= UInt64(1) << SCALAR_FIELD_SHIFT
    words[16] = UInt64(TREE_OP)
    words[22] = 48
    words[23] = 7
    words[24] = UInt64(TREE_OP)
    words[30] = 76
    words[31] = 6
    words[48] = UInt64(TYPED_HEADER)
    words[51] = UInt64(TYPED_CHAIN) | (UInt64(3) << 8) | (UInt64(1) << 16)
    _scalar_fields_node(words, 52, COL)
    _scalar_fields_node(words, 56, ABS)
    _scalar_fields_node(words, 60, LIT_INT)
    _scalar_fields_node(words, 64, CLIP_LOW)
    _scalar_fields_node(
        words, 68, LIT_INT, UInt64(12 if D == DType.int32 else 1 << 44)
    )
    _scalar_fields_node(words, 72, CLIP_HIGH)
    words[76] = UInt64(TYPED_HEADER)
    words[77] = 576
    words[79] = 4 | (UInt64(2) << 8)
    _scalar_fields_node(words, 80, COL)
    _scalar_fields_node(words, 84, ABS)
    _scalar_fields_node(words, 88, COL)
    _scalar_fields_node(words, 92, ABS)
    _scalar_fields_node(words, 96, ADD)
    for at in [54, 58, 62, 66, 70, 74, 82, 86, 90, 94, 98]:
        words[at] = UInt64(1 if D == DType.int32 else 2) << VALUE_TYPE_SHIFT
    for at in [54, 82, 90]:
        words[at] |= UInt64(3) | (UInt64(nullable) << 32)
    var values = List[Scalar[D]](capacity=ROWS)
    var bitmap = List[UInt8](length=(ROWS + 10) // 8, fill=0)
    var sums = List[Int128](length=4, fill=0)
    var counts = List[UInt32](length=4, fill=0)
    var least = List[Int64](length=4, fill=Int64.max)
    var greatest = List[Int64](length=4, fill=Int64.min)
    for row in range(ROWS):
        var value = Int64(row % 32 - 16)
        comptime if D == DType.int64:
            value = value * (Int64(1) << 40) + Int64(row % 8)
        values.append(Scalar[D](value))
        var present = not nullable or row % 16 != 1
        if present:
            bitmap[(row + 3) // 8] |= UInt8(1) << UInt8((row + 3) % 8)
            var block = (row // 256) % BLOCKS
            for field in range(2):
                var result = Int64(
                    min(
                        abs(value), Int64(12 if D == DType.int32 else 1 << 44)
                    ) if field
                    == 0 else abs(value) * 2
                )
                var index = block * 2 + field
                sums[index] += Int128(result)
                counts[index] += 1
                least[index] = min(least[index], result)
                greatest[index] = max(greatest[index], result)
    var ctx = DeviceContext(0, api="metal")
    var dv = ctx.enqueue_create_buffer[D](ROWS)
    var db = ctx.enqueue_create_buffer[DType.uint8](len(bitmap))
    var dm = ctx.enqueue_create_buffer[DType.uint64](len(words))
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var high = ctx.enqueue_create_buffer[DType.int64](20)
    var low = ctx.enqueue_create_buffer[DType.uint64](4)
    var fs = ctx.enqueue_create_buffer[DType.float32](4)
    var fc = ctx.enqueue_create_buffer[DType.float32](4)
    var nc = ctx.enqueue_create_buffer[DType.uint32](4)
    var bins = ctx.enqueue_create_buffer[DType.int64](1)
    var specials = ctx.enqueue_create_buffer[DType.uint32](1)
    var faults = ctx.enqueue_create_buffer[DType.uint32](BLOCKS * 2)
    ctx.enqueue_copy(dv, values.unsafe_ptr())
    ctx.enqueue_copy(db, bitmap.unsafe_ptr())
    ctx.enqueue_copy(dm, words.unsafe_ptr())
    var bytes = dv.create_sub_buffer[DType.uint8](
        0, ROWS * size_of[Scalar[D]]()
    )
    ctx.enqueue_function[
        mixed_partials[
            False,
            False,
            2,
            0,
            trees=True,
            cases=True,
        ]
    ](
        bytes,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        db,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        dm,
        UInt32(0),
        high,
        low,
        fs,
        fc,
        nc,
        bins,
        specials,
        faults,
        grid_dim=BLOCKS * 2,
        block_dim=256,
    )
    var actual = List[Int64](length=20, fill=0)
    var actual_low = List[UInt64](length=4, fill=0)
    var actual_n = List[UInt32](length=4, fill=UInt32.max)
    var actual_f = List[UInt32](length=BLOCKS * 2, fill=UInt32.max)
    ctx.enqueue_copy(actual.unsafe_ptr(), high)
    ctx.enqueue_copy(actual_low.unsafe_ptr(), low)
    ctx.enqueue_copy(actual_n.unsafe_ptr(), nc)
    ctx.enqueue_copy(actual_f.unsafe_ptr(), faults)
    ctx.synchronize()
    for i in range(4):
        var total = Int128(actual[i])
        comptime if D == DType.int64:
            total = (total << 32) + Int128(actual_low[i])
        assert_equal(total, sums[i])
        assert_equal(actual_n[i], counts[i])
        assert_equal(actual[4 + i * 4], least[i])
        assert_equal(actual[5 + i * 4], greatest[i])
        assert_equal(actual[6 + i * 4], Int64(counts[i]))
        assert_equal(actual[7 + i * 4], Int64(0))
    for fault in actual_f:
        assert_equal(fault, UInt32(0))
    _ = (
        dv^,
        db^,
        dm^,
        empty^,
        high^,
        low^,
        fs^,
        fc^,
        nc^,
        bins^,
        specials^,
        faults^,
        bytes^,
        actual^,
        actual_n^,
        actual_f^,
        values^,
        bitmap^,
        words^,
    )


def _check_scalar_fields() raises:
    for nullable in [False, True]:
        for direct in [False, True]:
            _scalar_fields_run_check[DType.int32](nullable, direct)
            _scalar_fields_run_check[DType.int64](nullable, direct)


def _grouped_node(
    mut words: List[UInt64],
    at: Int,
    op: Int,
    tag: Int,
    input: Int = 0,
    literal: UInt64 = 0,
):
    words[at] = UInt64(op)
    words[at + 1] = UInt64(input)
    words[at + 2] = UInt64(tag + 1) << VALUE_TYPE_SHIFT
    words[at + 3] = literal


def _grouped_run_check[
    cached: Bool = False
](nullable: Bool, wide_case: Bool = False, many: Bool = False) raises:
    var rows = 65536
    var blocks = 128
    var layout = GroupLayout(512, 3, blocks, False)
    layout.check()
    var words = List[UInt64](length=144, fill=0)
    words[0] = UInt64(rows)
    words[1] = UInt64(blocks * 256)
    words[2] = UInt64(blocks)
    words[3] = 512
    words[4] = 256
    words[6] = 3
    words[7] = 1
    words[8] = 1
    words[9] = 0x777
    words[10] = 48
    words[11] = 2
    words[13] = 1
    words[49] = 1
    for field in range(3):
        words[16 + field * 8] = UInt64(TREE_OP)
    words[22] = 57
    words[23] = 8
    words[30] = 104
    words[31] = 7
    words[38] = 132
    words[39] = 3
    # Legacy CASE: n>=0 ? f : -clip_low(f,-8), numerically ABS(f).
    words[57] = UInt64(CASE_HEADER)
    words[61] = UInt64(CASE_TEST)
    words[62] = 32
    words[64] = 4
    words[65] = UInt64(COL)
    words[69] = UInt64(CASE_JUMP)
    words[72] = 8
    words[73] = UInt64(COL)
    words[77] = UInt64(LIT_INT)
    words[80] = 0xC1000000
    words[81] = UInt64(CLIP_LOW)
    words[85] = UInt64(NEG)
    # Embedded n>=0 predicate: one range clause, true when its bit is set.
    words[89] = 1
    words[90] = 2
    words[98] = 1
    words[100] = 0
    words[101] = UInt64(Int32.max)
    words[103] = 3
    # Typed Int32 ABS/CLIP.
    words[104] = UInt64(TYPED_HEADER)
    # ABS, CLIP_LOW and CLIP_HIGH use the production scalar schedule.
    words[107] = 2 | (UInt64(3) << 8) | (UInt64(1) << 16)
    _grouped_node(words, 108, COL, 0, 1)
    _grouped_node(words, 112, ABS, 0)
    _grouped_node(words, 116, LIT_INT, 0)
    _grouped_node(words, 120, CLIP_LOW, 0)
    _grouped_node(words, 124, LIT_INT, 0, literal=12)
    _grouped_node(words, 128, CLIP_HIGH, 0)
    # Untagged legacy Int64 arithmetic.
    words[132] = UInt64(COL)
    words[133] = 2
    words[136] = UInt64(LIT_INT)
    words[139] = 3
    words[140] = UInt64(FLOORDIV)
    if nullable:
        # Independent value and validity bit origins, shared by all three
        # input dtypes. Alternate 32-row runs give eight valid rows per
        # group/block, including conditional branches and Int64 extrema.
        for at in [67, 75, 110, 134]:
            words[at] |= (UInt64(1) << 32) | UInt64(3)
    var bitmap = List[UInt8](length=(rows + 10) // 8, fill=0)
    for row in range(rows):
        if (row // 32) % 2 == 0:
            bitmap[(row + 3) // 8] |= UInt8(1) << UInt8((row + 3) % 8)
    var floating = List[Float32](capacity=rows)
    var narrow = List[Int32](capacity=rows)
    var wide = List[Int64](capacity=rows)
    var key = List[Int32](capacity=rows)
    var second = List[Int64](capacity=rows)
    for row in range(rows):
        var p = row % 32
        var value = p - 16
        floating.append(Float32(value) * Float32(0.5))
        narrow.append(Int32(value))
        wide.append(
            Int64(value * 257 + p % 8)
            + (Int64(1) << 50 if wide_case else Int64(0))
        )
        key.append(Int32(row % 257 if many else p % 8))
        second.append(Int64(p // 8))
    var scope = Scope()
    var ctx = scope.context()
    var f = ctx.enqueue_create_buffer[DType.float32](rows)
    var n = ctx.enqueue_create_buffer[DType.int32](rows)
    var w = ctx.enqueue_create_buffer[DType.int64](rows)
    var k = ctx.enqueue_create_buffer[DType.int32](rows)
    var j = ctx.enqueue_create_buffer[DType.int64](rows)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var validity = ctx.enqueue_create_buffer[DType.uint8](len(bitmap))
    ctx.enqueue_copy(validity, bitmap.unsafe_ptr())
    var metadata = ctx.enqueue_create_buffer[DType.uint64](len(words))
    var scratch = ctx.enqueue_create_buffer[DType.uint32](layout.words())
    var resolved = ctx.enqueue_create_buffer[DType.int64](layout.entries() * 2)
    ctx.enqueue_copy(f, floating.unsafe_ptr())
    ctx.enqueue_copy(n, narrow.unsafe_ptr())
    ctx.enqueue_copy(w, wide.unsafe_ptr())
    ctx.enqueue_copy(k, key.unsafe_ptr())
    ctx.enqueue_copy(j, second.unsafe_ptr())
    ctx.enqueue_copy(metadata, words.unsafe_ptr())
    ctx.enqueue_memset(resolved, Int64(0))
    var fb = f.create_sub_buffer[DType.uint8](0, rows * 4)
    var nb = n.create_sub_buffer[DType.uint8](0, rows * 4)
    var wb = w.create_sub_buffer[DType.uint8](0, rows * 8)
    var kb = k.create_sub_buffer[DType.uint8](0, rows * 4)
    var jb = j.create_sub_buffer[DType.uint8](0, rows * 8)
    scope.synchronize()
    comptime kernel = cached_grouped_partials[
        True, False, False
    ] if cached else general_grouped_partials[True, False, False, 7]
    var general = ctx.compile_function[kernel]()
    var resolver = ctx.compile_function[
        resolve_general_int64[True, False, False]
    ]()
    ctx.enqueue_function[initialize_general_groups[False]](
        metadata,
        scratch,
        grid_dim=(layout.words() + 255) // 256,
        block_dim=256,
    )
    ctx.enqueue_function(
        general,
        fb,
        nb,
        wb,
        empty,
        empty,
        empty,
        empty,
        empty,
        validity,
        validity,
        validity,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        kb,
        jb,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        metadata,
        scratch,
        grid_dim=blocks,
        block_dim=256,
    )
    ctx.enqueue_function(
        resolver,
        fb,
        nb,
        wb,
        empty,
        empty,
        empty,
        empty,
        empty,
        validity,
        validity,
        validity,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        empty,
        metadata,
        scratch,
        resolved,
        scratch.create_sub_buffer[DType.uint32](0, 4),
        grid_dim=(layout.entries() + 255) // 256,
        block_dim=256,
    )
    var first = List[UInt32](length=512, fill=UInt32.max)
    var counts = List[UInt32](length=512 * blocks, fill=0)
    var states = List[UInt32](length=layout.entries() * 32, fill=0)
    var extrema = List[Int64](length=layout.entries() * 2, fill=0)
    var control = List[UInt32](length=4, fill=0)
    ctx.enqueue_copy(
        first.unsafe_ptr(),
        scratch.create_sub_buffer[DType.uint32](layout.first_offset(), 512),
    )
    ctx.enqueue_copy(
        counts.unsafe_ptr(),
        scratch.create_sub_buffer[DType.uint32](
            layout.rows_offset(), len(counts)
        ),
    )
    ctx.enqueue_copy(
        states.unsafe_ptr(),
        scratch.create_sub_buffer[DType.uint32](
            layout.states_offset(), len(states)
        ),
    )
    ctx.enqueue_copy(extrema.unsafe_ptr(), resolved)
    ctx.enqueue_copy(
        control.unsafe_ptr(), scratch.create_sub_buffer[DType.uint32](0, 4)
    )
    scope.synchronize()
    comptime if cached:
        if many:
            assert_equal(control[1], UInt32(0x80000000))
            scope.mark_success()
            return
    assert_equal(control[0], UInt32(32))
    assert_equal(control[1], UInt32(0))
    assert_equal(control[2], UInt32(blocks))
    assert_equal(control[3], UInt32((layout.entries() + 255) // 256))
    var expected_count = 8 if nullable else 16
    var groups = 0
    for slot in range(512):
        if first[slot] == UInt32.max:
            continue
        groups += 1
        var p = Int(first[slot]) % 32
        var expected_n = Int64(min(abs(p - 16), 12))
        var expected_w = (
            Int64(p - 16) * 257
            + Int64(p % 8)
            + (Int64(1) << 50 if wide_case else Int64(0))
        ) // 3
        var expected_f = Float64(abs(p - 16)) * Float64(0.5)
        for block in range(blocks):
            assert_equal(counts[slot * blocks + block], UInt32(16))
            for field in range(3):
                var index = (slot * blocks + block) * 3 + field
                var at = index * 32
                assert_equal(states[at], UInt32(expected_count))
                if field == 0:
                    var bins = List[Int128](length=9, fill=0)
                    for i in range(9):
                        var raw = UInt64(states[at + 10 + i * 2]) | (
                            UInt64(states[at + 11 + i * 2]) << 32
                        )
                        bins[i] = Int128(bitcast[DType.int64](raw))
                    assert_equal(
                        finish_float_bins(bins, False, False, False),
                        expected_f * Float64(expected_count),
                    )
                    var ordered = bitcast[DType.uint32](
                        Float32(expected_f)
                    ) | UInt32(0x80000000)
                    assert_equal(states[at + 4], ordered)
                    assert_equal(states[at + 5], ~ordered)
                else:
                    var low = UInt64(states[at + 1]) | (
                        UInt64(states[at + 2]) << 32
                    )
                    var total = (
                        Int128(bitcast[DType.int32](states[at + 3])) << 64
                    ) + Int128(low)
                    assert_equal(
                        total,
                        Int128(expected_n if field == 1 else expected_w)
                        * Int128(expected_count),
                    )
                    if field == 1:
                        var ordered = bitcast[DType.uint32](
                            Int32(expected_n)
                        ) ^ UInt32(0x80000000)
                        assert_equal(states[at + 4], ordered)
                        assert_equal(states[at + 5], ~ordered)
                    else:
                        assert_equal(extrema[index * 2], expected_w)
                        assert_equal(extrema[index * 2 + 1], expected_w)
    assert_equal(groups, 32)
    scope.mark_success()


def _check_grouped() raises:
    _grouped_run_check(False)
    _grouped_run_check(True)
    _grouped_run_check[True](False)
    _grouped_run_check[True](True)
    _grouped_run_check[True](False, wide_case=True)
    _grouped_run_check[True](False, many=True)
    _grouped_run_check(False, wide_case=True)
    _grouped_run_check[True](True, wide_case=True)


# requires: metal
def test_metal_device_value_interpreter_control_flow_and_faults() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_value_stack()


# requires: metal
def test_metal_device_composed_scalar_and_general_fields() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_scalar_fields()


# requires: metal
def test_metal_device_grouped_numeric_kernel_states() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        _check_grouped()
