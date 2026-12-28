"""Direct binary64 projections over aligned tiles of native Float64 columns."""
from std.memory import bitcast
from std.math import log
from std.bit import count_trailing_zeros
from dataframe.kernels.binary import _binary_validity
from dataframe.storage.column import _pack_bits
from dataframe.binding import bind, BoundExpr
from std.time import perf_counter_ns
from dataframe import BoolColumn, Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    IS_NAN,
    IS_NOT_NAN,
    IS_FINITE,
    IS_INFINITE,
    IS_CLOSE,
    _bits_float,
    GT,
    GE,
    LT,
    LE,
    EQ,
    NE,
    COL,
    LIT_FLOAT,
    LIT_INT,
    ADD,
    SUB,
    MUL,
    DIV,
    SQRT,
    LOG,
    LOG_BASE,
    LOG1P,
    NEG,
    ABS,
    SIGN,
    ROUND,
    FLOOR,
    CEIL,
    TRUNCATE,
)
from dataframe.lazy import FILTER, SCAN_FRAME, SELECT
from .accelerator.gpu.soft_log import (
    project_log_binary64,
    NATURAL,
    BINARY,
    DECIMAL,
    CHANGE_BASE,
    PLUS_ONE,
)
from .accelerator.gpu.double_projection import (
    project_binary64,
    evaluate_binary64,
)
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .row_rolling_plan import _native_input
from .row_selection_layout import (
    gather_layout,
    gather_supported,
    row_scan_frame,
)


@fieldwise_init
struct _Projection(Copyable, Movable):
    var names: List[String]
    var program: List[UInt64]
    var key: String
    var comparison: Bool
    var log_at: Int
    var input_sign: UInt32
    var output_sign: UInt32


def _log_kind(op: Int, base: Float64) -> UInt32:
    if op == LOG1P:
        return PLUS_ONE
    if op != LOG_BASE:
        return NATURAL
    if base == 2:
        return BINARY
    if base == 10:
        return DECIMAL
    return CHANGE_BASE


def _projection(
    region: LazyFrame, *, reduction: Bool = False
) raises -> Optional[_Projection]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind not in [FILTER, SELECT]
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return None
    ref expr = nodes[1].exprs[0]
    ref tree = expr._nodes
    if len(tree) < (1 if reduction else 2) or len(tree) > 31:
        return None
    var root = tree[len(tree) - 1].op
    var classification = IS_NAN <= root <= IS_INFINITE
    var comparison = classification or root in [
        GT,
        GE,
        LT,
        LE,
        EQ,
        NE,
        IS_CLOSE,
    ]
    # Leave simple comparisons to the existing predicate routes.
    if not reduction and root in [GT, GE, LT, LE, EQ, NE] and len(tree) <= 3:
        return None
    var frame = row_scan_frame(region, 0)
    if nodes[1].kind == FILTER and (
        not comparison or not gather_supported(frame, frame.columns())
    ):
        return None
    var names = List[String]()
    var log_at = -1
    for position in range(len(tree)):
        ref node = tree[position]
        if node.op == COL:
            if node.text in names:
                continue
            if len(names) == 2 or node.text not in frame.columns():
                return None
            var field = frame.column(node.text)
            if field.dtype() != DataType.FLOAT64 or not _native_input[
                DType.float64
            ](field):
                return None
            names.append(node.text.copy())
        elif node.op in [LOG, LOG_BASE, LOG1P]:
            if reduction or comparison or log_at >= 0:
                return None
            log_at = position
        elif node.op not in [
            IS_NAN,
            IS_NOT_NAN,
            IS_FINITE,
            IS_INFINITE,
            IS_CLOSE,
            GT,
            GE,
            LT,
            LE,
            EQ,
            NE,
            LIT_FLOAT,
            LIT_INT,
            ADD,
            SUB,
            MUL,
            DIV,
            ABS,
            SIGN,
            SQRT,
            NEG,
            ROUND,
            FLOOR,
            CEIL,
            TRUNCATE,
        ]:
            return None
    if not names:
        return None
    var input_sign = UInt32(0)
    var output_sign = UInt32(0)
    if log_at >= 0:
        # Fold only chains of sign-bit operations on either side of
        # one logarithm. Arithmetic can amplify approximation error.
        if tree[0].op != COL:
            return None
        for i in range(1, len(tree)):
            if i == log_at:
                continue
            var op = tree[i].op
            if op != ABS and op != NEG:
                return None
            if i < log_at:
                input_sign = 2 if op == ABS else input_sign ^ 1
            else:
                output_sign = 2 if op == ABS else output_sign ^ 1
    # Bind weak literals exactly as the CPU does. A typed or intermediate
    # result of any other precision requires a different evaluator.
    var bound: BoundExpr
    try:
        bound = bind(expr, frame._columns, fuse=False)
    except:
        return None
    if len(bound.expr._nodes) != len(tree):
        return None
    var stack = List[Int]()
    var program = List[UInt64]()
    var key = String("binary64_program:v1")
    var columns = 0
    for i in range(len(tree)):
        ref node = bound.expr._nodes[i]
        var terminal = comparison and i == len(tree) - 1
        var dtype = DataType.BOOL if terminal else DataType.FLOAT64
        if node.extra >= 0 or bound.dtypes[i] != dtype:
            return None
        var op = node.op
        var word = UInt64(0)
        if op == COL or op == LIT_FLOAT:
            if node.left >= 0 or node.right >= 0 or len(stack) == 8:
                return None
            if op == COL:
                if node.text not in names:
                    return None
                word = UInt64(node.text != names[0])
                columns += 1
            else:
                word = bitcast[DType.uint64](node.floating)
        elif op in [ADD, SUB, MUL, DIV] or (terminal and not classification):
            if (
                len(stack) < 2
                or stack.pop() != node.right
                or stack.pop() != node.left
            ):
                return None
        elif op in [
            LOG,
            LOG_BASE,
            LOG1P,
            SQRT,
            NEG,
            ABS,
            SIGN,
            ROUND,
            FLOOR,
            CEIL,
            TRUNCATE,
        ] or (terminal and classification):
            if (
                not stack
                or stack.pop() != node.left
                or node.right >= 0
                or (op == ROUND and node.integer != 0)
            ):
                return None
        else:
            return None
        if op == IS_CLOSE:
            # Binding has checked the tolerances. The two operands are
            # the only live values at the final comparison, so adding
            # two literals always fits the eight-slot device stack.
            program.append(UInt64(LIT_FLOAT))
            program.append(bitcast[DType.uint64](abs(node.floating)))
            program.append(UInt64(LIT_FLOAT))
            program.append(bitcast[DType.uint64](abs(_bits_float(node.text))))
            word = UInt64(Bool(node.integer))
            key += ":nans_equal=" + String(word)
        key += ":" + String(op)
        if op == COL:
            key += "/" + String(word)
        stack.append(i)
        program.append(UInt64(op))
        program.append(word)
    if len(stack) != 1:
        return None
    # A direct unary or two-column operation needs no uploaded program.
    if (
        not reduction
        and not comparison
        and (len(tree) == 2 or (len(tree) == 3 and columns == 2))
    ):
        key = (
            String("binary64_projection:v1:op=")
            + String(tree[len(tree) - 1].op)
            + ":shared="
            + String(Int(len(names) == 1))
        )
        if root == LOG_BASE:
            key += ":kind=" + String(
                _log_kind(root, tree[len(tree) - 1].floating)
            )
        program = List[UInt64]()
    elif log_at >= 0:
        key = (
            String("binary64_log_sign:v1:kind=")
            + String(_log_kind(tree[log_at].op, tree[log_at].floating))
            + ":input="
            + String(input_sign)
            + ":output="
            + String(output_sign)
        )
        program = List[UInt64]()
    return _Projection(
        names^, program^, key^, comparison, log_at, input_sign, output_sign
    )


def plan_double_projection(region: LazyFrame) raises -> Bool:
    return Bool(_projection(region))


def double_projection_key(region: LazyFrame) raises -> String:
    var plan = _projection(region)
    if not plan:
        raise Error("Unsupported Metal binary64 projection")
    if region._plan._nodes[1].kind == FILTER:
        var frame = row_scan_frame(region, 0)
        return (
            String("binary64_filter:v1:")
            + plan.value().key
            + gather_layout(frame, frame.columns())[0]
        )
    return plan.value().key.copy()


def _tile[
    comparison: Bool
](
    scope: Scope,
    a: Series,
    b: Series,
    shared: Bool,
    op: Int,
    log_kind: UInt32,
    denominator: UInt64,
    input_sign: UInt32,
    output_sign: UInt32,
    program: List[UInt64],
    zero_copy: Bool,
    name: String,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var rows = len(a)
    comptime D = DType.uint8 if comparison else DType.uint64
    var size = (1 if comparison else 8) * rows + 8 * len(program)
    var hold = _NativeReservation(scope, 2 * size, owned=size, staging=size)
    var x = _place[DType.float64](scope, a, zero_copy)
    var y = x.copy() if shared else _place[DType.float64](scope, b, zero_copy)
    var left = x.values().create_sub_buffer[DType.uint64](x.value_offset, rows)
    var right = y.values().create_sub_buffer[DType.uint64](y.value_offset, rows)
    var out = ctx.enqueue_create_buffer[D](rows)
    var values = List[Float64](length=0 if comparison else rows, fill=0)
    # The comparison kernel writes one UInt8 of value 0 or 1 per row,
    # matching the one-byte lanes consumed by the storage packer.
    var answers = List[Bool](length=rows if comparison else 0, fill=False)
    var code = ctx.enqueue_create_buffer[DType.uint64](
        len(program)
    ) if program else left.copy()
    try:
        if program:
            scope.enqueue_upload(ctx, code, program.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if comparison or program:
            ctx.enqueue_function[evaluate_binary64[D]](
                left,
                right,
                UInt32(rows),
                code,
                UInt32(len(program) // 2),
                out,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        elif op in [LOG, LOG_BASE, LOG1P]:
            ctx.enqueue_function[project_log_binary64](
                left,
                UInt32(rows),
                log_kind,
                denominator,
                input_sign,
                output_sign,
                out.create_sub_buffer[DType.uint64](0, rows),
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[project_binary64](
                left,
                right,
                UInt32(rows),
                Int32(op),
                out.create_sub_buffer[DType.uint64](0, rows),
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches()
        comptime if comparison:
            scope.enqueue_download(
                ctx,
                out.create_sub_buffer[DType.uint8](0, rows),
                answers.unsafe_ptr().unsafe_bitcast[UInt8](),
            )
        else:
            scope.enqueue_download(
                ctx,
                out.create_sub_buffer[DType.float64](0, rows),
                values.unsafe_ptr(),
            )
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (code^, left^, right^, out^, x^, y^, values^, answers^, hold^)
        raise error^
    _ = (code^, left^, right^, out^, x^, y^, hold^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    ref ac = a._data[Column[Float64]]
    ref bc = b._data[Column[Float64]]
    # Both slices have the same logical row count but may differ in
    # byte alignment. Keep all-valid results free of a validity bitmap.
    var bits = _binary_validity(ac, bc, rows)
    var result: Series
    comptime if comparison:
        var packed = _pack_bits(answers)
        for i in range(len(bits)):
            packed[i] &= bits[i]
        result = Series(
            name, BoolColumn(values=packed^, bits=bits^, length=rows)
        )
    else:
        # A null input can contain any payload. Clear only the invalid
        # lanes, ignoring padding bits beyond the last logical row.
        for i in range(len(bits)):
            var missing = ~bits[i]
            while missing:
                var row = 8 * i + Int(count_trailing_zeros(missing))
                if row >= rows:
                    break
                values[row] = 0
                missing &= missing - 1
        result = Series(name, Column[Float64](values=values^, bits=bits^))
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_double_projection(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal binary64 projection requires Apple silicon")
    else:
        var accepted = _projection(region)
        if not accepted:
            raise Error("Unsupported Metal binary64 projection")
        var plan = accepted.take()
        ref expr = region._plan._nodes[1].exprs[0]
        ref tree = expr._nodes
        var source = row_scan_frame(region, 0)
        var times = HandoffTimings()
        var filtering = region._plan._nodes[1].kind == FILTER
        if not source.height():
            if filtering:
                return (source^, times^)
            var empty = Series(
                expr._name, BoolColumn(List[Bool]())
            ) if plan.comparison else Series(expr._name, Column[Float64]([]))
            return (DataFrame([empty^]), times^)
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var shared = len(plan.names) == 1
        var a = source.column(plan.names[0]).chunks()
        var b = a.copy() if shared else source.column(plan.names[1]).chunks()
        var at = plan.log_at if plan.log_at >= 0 else len(tree) - 1
        var op = tree[at].op
        var base = tree[at].floating
        var log_kind = _log_kind(op, base)
        var denominator = UInt64(0)
        if log_kind == CHANGE_BASE:

            # The CPU evaluates log(x) / log(base) for these bases.
            # Only the scalar divisor is invariant across all tiles.
            denominator = bitcast[DType.uint64](log(base))
        var i = 0
        var j = 0
        var left = 0
        var right = 0
        var done = 0
        # Count output and readback (two bytes for a comparison or 16
        # for a value), one or two 8-byte inputs and sliced validity.
        # The per-row allowance covers a copy. Even a single input's
        # page-aligned mapping may exceed it under an explicit limit.
        var limit = region._plan.device_memory_limit()
        var width = 65536
        if limit >= 0:
            var per_row = (2 if plan.comparison else 16) + (9 if shared else 18)
            width = min(
                width,
                max(
                    1,
                    (limit - 16 * len(plan.program)) // per_row,
                ),
            )
        var parts = List[Series]()
        var columns = List[List[Series]]()
        if filtering:
            for _ in range(source.width()):
                columns.append(List[Series]())
        while done < source.height():
            while i < len(a) and left == len(a[i]):
                i += 1
                left = 0
            while j < len(b) and right == len(b[j]):
                j += 1
                right = 0
            if i == len(a) or j == len(b):
                raise Error("Incomplete binary64 projection inputs")
            var n = min(width, min(len(a[i]) - left, len(b[j]) - right))
            var x = a[i].slice(left, n)
            var y = b[j].slice(right, n)
            var mapped = zero_copy and limit < 0
            if plan.comparison:
                var flags = _tile[True](
                    scope,
                    x,
                    y,
                    shared,
                    op,
                    log_kind,
                    denominator,
                    plan.input_sign,
                    plan.output_sign,
                    plan.program,
                    mapped,
                    expr._name,
                    times,
                )
                if filtering:
                    # Apply this tile's mask before reading the next one.
                    # No full-frame position vector or mask is retained.
                    started = Int(perf_counter_ns())
                    var piece = source.slice(done, n).filter(flags.bool())
                    if piece.height():
                        for k in range(source.width()):
                            columns[k].append(piece._columns[k].copy())
                    times.finish_ns += Int(perf_counter_ns()) - started
                else:
                    parts.append(flags^)
            else:
                parts.append(
                    _tile[False](
                        scope,
                        x,
                        y,
                        shared,
                        op,
                        log_kind,
                        denominator,
                        plan.input_sign,
                        plan.output_sign,
                        plan.program,
                        mapped,
                        expr._name,
                        times,
                    )
                )
            done += n
            left += n
            right += n
        var result: DataFrame
        if filtering:
            started = Int(perf_counter_ns())
            if not columns[0]:
                result = source.slice(0, 0)
            else:
                for pieces in columns:
                    parts.append(Series._from_chunks(pieces))
                result = DataFrame(parts^)
            times.finish_ns += Int(perf_counter_ns()) - started
        else:
            result = DataFrame([Series._from_chunks(parts)])
        scope.mark_success()
        return (result^, times^)
