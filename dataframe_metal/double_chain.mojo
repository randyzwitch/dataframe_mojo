"""Keep Float64 filters and computed measures on Metal until reduction."""

from std.time import perf_counter_ns
from dataframe import DataFrame, LazyFrame
from dataframe.expr import COL, ARG_MIN, ARG_MAX, subtree
from dataframe.lazy import SCAN_FRAME, FILTER, SELECT
from .accelerator.gpu.double_projection import evaluate_binary64
from .accelerator.gpu.double_reduce import chain_partials, ROWS_PER_PARTIAL
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import upload_native, _NativeReservation
from .double_projection import _projection, _Projection
from .double_reduce import (
    _State,
    finish_double_reductions,
    field_mode,
    summary_op,
)
from .multi_plan import MAX_FIELDS, ReductionOutput
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct _Program(Copyable, Movable):
    var start: Int
    var words: Int
    var inputs: UInt32
    var direct: Int


struct DoubleChain(Copyable, Movable):
    var names: List[String]
    var code: List[UInt64]
    var predicate: Optional[_Program]
    var values: List[_Program]
    var outputs: List[ReductionOutput]
    var key: String
    var scratch: Bool

    def __init__(out self):
        self.names = List[String]()
        self.code = List[UInt64]()
        self.predicate = None
        self.values = List[_Program]()
        self.outputs = List[ReductionOutput]()
        self.key = "binary64_summary:v1"
        self.scratch = False

    def add(mut self, var expr: _Projection) -> Int:
        # Rebind each local program to the same two uploaded columns.
        # A predicate on A must not inherit B's validity, or vice versa.
        var inputs = UInt32(0)
        for at in range(0, len(expr.program), 2):
            if expr.program[at] == UInt64(COL):
                ref name = expr.names[Int(expr.program[at + 1])]
                if name not in self.names:
                    if len(self.names) == 2:
                        return -1
                    self.names.append(name.copy())
                var slot = Int(name != self.names[0])
                inputs |= UInt32(1) << UInt32(slot)
                expr.program[at + 1] = UInt64(slot)
        if not expr.comparison:
            for i in range(len(self.values)):
                ref prior = self.values[i]
                if prior.words != len(expr.program):
                    continue
                var same = True
                for j in range(prior.words):
                    if expr.program[j] != self.code[prior.start + j]:
                        same = False
                        break
                if same:
                    return i
            if len(self.values) == MAX_FIELDS:
                return -1
        var direct = Int(expr.program[1]) if len(expr.program) == 2 else -1
        var field = _Program(len(self.code), len(expr.program), inputs, direct)
        self.key += (":where=" if expr.comparison else ":value=") + expr.key
        for at in range(0, len(expr.program), 2):
            if expr.program[at] == UInt64(COL):
                self.key += "/" + String(expr.program[at + 1])
        self.code.extend(expr.program.copy())
        if expr.comparison:
            self.predicate = field^
            return 0
        self.scratch |= direct < 0
        self.values.append(field^)
        return len(self.values) - 1


def plan_double_chain(region: LazyFrame) raises -> Optional[DoubleChain]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) not in [2, 3]
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[len(nodes) - 1]
    if root.kind != SELECT or root.left != len(nodes) - 2 or not root.exprs:
        return None
    var computed = False
    var positions = False
    var names = List[String]()
    for expr in root.exprs:
        if len(expr._nodes) < 2 or len(expr._nodes) > 32 or expr._name in names:
            return None
        names.append(expr._name.copy())
        ref agg = expr._nodes[len(expr._nodes) - 1]
        if (
            not summary_op(agg.op)
            or agg.left != len(expr._nodes) - 2
            or agg.right >= 0
            or agg.extra >= 0
        ):
            return None
        computed |= len(expr._nodes) > 2
        positions |= agg.op in [ARG_MIN, ARG_MAX]
    if len(nodes) == 2 and not computed:
        return None
    var frame = row_scan_frame(region, 0)
    if positions and frame.height() > Int(UInt32.max):
        return None
    var plan = DoubleChain()
    if len(nodes) == 3:
        if (
            nodes[1].kind != FILTER
            or nodes[1].left != 0
            or len(nodes[1].exprs) != 1
        ):
            return None
        var predicate = _projection(
            frame.lazy().select(nodes[1].exprs[0]), reduction=True
        )
        if (
            not predicate
            or not predicate.value().comparison
            or plan.add(predicate.take()) < 0
        ):
            return None
    for expr in root.exprs:
        ref agg = expr._nodes[len(expr._nodes) - 1]
        var value = _projection(
            frame.lazy().select(subtree(expr, agg.left)), reduction=True
        )
        if not value or value.value().comparison:
            return None
        var index = plan.add(value.take())
        if index < 0:
            return None
        plan.outputs.append(
            ReductionOutput(index, expr._name.copy(), agg.op, agg.min_count)
        )
        plan.key += (
            ":out="
            + String(index)
            + "/"
            + String(agg.op)
            + "/"
            + String(agg.min_count)
        )
    return plan^


def _reduce_tile(
    scope: Scope,
    frame: DataFrame,
    plan: DoubleChain,
    first: Int,
    n: Int,
    mut states: List[_State],
    mut times: HandoffTimings,
) raises:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var parts = (n + ROWS_PER_PARTIAL - 1) // ROWS_PER_PARTIAL
    var words = 0
    for state in states:
        words += state.width * parts
    var transfer = (len(plan.code) + words) * 8
    var scratch = (8 * Int(plan.scratch) + Int(Bool(plan.predicate))) * n
    var hold = _NativeReservation(
        scope,
        2 * transfer + scratch,
        owned=transfer + scratch,
        staging=transfer,
    )
    var first_input = upload_native[DType.float64](
        scope, frame.column(plan.names[0]).slice(first, n)
    )
    var second_input = first_input.copy() if len(
        plan.names
    ) == 1 else upload_native[DType.float64](
        scope, frame.column(plan.names[1]).slice(first, n)
    )
    var a = first_input.values().create_sub_buffer[DType.uint64](
        first_input.value_offset, n
    )
    var b = second_input.values().create_sub_buffer[DType.uint64](
        second_input.value_offset, n
    )
    var left = (
        first_input.validity()
        .value()
        .copy() if first_input.has_validity() else a.create_sub_buffer[
            DType.uint8
        ](0, 1)
    )
    var right = (
        second_input.validity()
        .value()
        .copy() if second_input.has_validity() else b.create_sub_buffer[
            DType.uint8
        ](0, 1)
    )
    var nullable = UInt32(first_input.has_validity()) | (
        UInt32(second_input.has_validity()) << 1
    )
    var code = ctx.enqueue_create_buffer[DType.uint64](len(plan.code))
    var computed = ctx.enqueue_create_buffer[DType.uint64](
        n
    ) if plan.scratch else a.copy()
    var keep = ctx.enqueue_create_buffer[DType.uint8](
        n
    ) if plan.predicate else left.copy()
    var result = ctx.enqueue_create_buffer[DType.uint64](words)
    var host = List[UInt64](length=words, fill=0)
    var required = UInt32(0)
    try:
        scope.enqueue_upload(ctx, code, plan.code.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if plan.predicate:
            ref pred = plan.predicate.value()
            required = pred.inputs | 4
            ctx.enqueue_function[evaluate_binary64[DType.uint8]](
                a,
                b,
                UInt32(n),
                code.create_sub_buffer[DType.uint64](pred.start, pred.words),
                UInt32(pred.words // 2),
                keep,
                grid_dim=(n + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
        var offset = 0
        for i in range(len(plan.values)):
            ref field = plan.values[i]
            # The queue consumes a computed tile before the next field
            # overwrites it. Direct measures read the original buffers.
            var source = a.copy() if field.direct == 0 else b.copy()
            if field.direct < 0:
                ctx.enqueue_function[evaluate_binary64[DType.uint64]](
                    a,
                    b,
                    UInt32(n),
                    code.create_sub_buffer[DType.uint64](
                        field.start, field.words
                    ),
                    UInt32(field.words // 2),
                    computed,
                    grid_dim=(n + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches()
                source = computed.copy()
            var size = states[i].width * parts
            ctx.enqueue_function[chain_partials](
                source,
                left,
                right,
                keep,
                states[i].mode,
                required & (nullable | 4),
                field.inputs & nullable,
                UInt32(first_input.validity_bit_offset),
                UInt32(second_input.validity_bit_offset),
                UInt32(n),
                UInt32(parts),
                result.create_sub_buffer[DType.uint64](offset, size),
                grid_dim=(parts + 127) // 128,
                block_dim=128,
            )
            scope.record_launches()
            offset += size
        scope.enqueue_download(ctx, result, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            host^,
            result^,
            computed^,
            keep^,
            code^,
            a^,
            b^,
            left^,
            right^,
            first_input^,
            second_input^,
            hold^,
        )
        raise error^
    _ = (
        result^,
        computed^,
        keep^,
        code^,
        a^,
        b^,
        left^,
        right^,
        first_input^,
        second_input^,
    )
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var start = 0
    for i in range(len(states)):
        var end = start + states[i].width * parts
        states[i].merge(Span(host)[start:end])
        start = end
    _ = (host^, hold^)
    times.finish_ns += Int(perf_counter_ns()) - started


def execute_double_chain(
    region: LazyFrame, plan: DoubleChain
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Binary64 expressions require Metal")
    else:
        var frame = row_scan_frame(region, 0)
        var times = HandoffTimings()
        var limit = region._plan.device_memory_limit()
        var scope = Scope(
            budget=limit,
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var width = 262144
        var fields = len(plan.values)
        var states = List[_State]()
        var words = 0
        for i in range(fields):
            states.append(_State(field_mode(plan.outputs, i)))
            words += states[i].width
        if limit >= 0 and frame.height():
            # Stage program and partials, allow a separate validity bitmap
            # for each uploaded slice, and budget for one scratch tile.
            var fixed = (len(plan.code) + words) * 16
            var per_row = (
                len(plan.names) * 10
                + Int(Bool(plan.predicate))
                + 8 * Int(plan.scratch)
                + fields
            )
            if limit < fixed + per_row:
                _ = scope.check(fixed + per_row)
            width = min(width, (limit - fixed) // per_row)
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        if frame.height():
            var started = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
        for first in range(0, frame.height(), width):
            _reduce_tile(
                scope,
                frame,
                plan,
                first,
                min(width, frame.height() - first),
                states,
                times,
            )
        var started = Int(perf_counter_ns())
        var result = finish_double_reductions(plan.outputs, states)
        times.finish_ns += Int(perf_counter_ns()) - started
        if scope.initialized():
            scope.mark_success()
        return (result^, times^)
