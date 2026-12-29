"""Bounded Float64 totals, counts and stable extrema."""

from std.bit import bit_width
from std.memory import bitcast
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    COUNT,
    MEAN,
    SUM,
    MIN,
    MAX,
    ARG_MIN,
    ARG_MAX,
    NAN_MIN,
    NAN_MAX,
    LEN,
    NULL_COUNT,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.faults import data_fault
from .accelerator.gpu.double_reduce import (
    TOTAL,
    EXTREMA,
    partial_width,
    double_partials,
    NONFINITE,
    ROWS_PER_PARTIAL,
)
from .accelerator.gpu.ordered_value import float64_extreme_code
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .multi_plan import ReductionOutput, MAX_FIELDS
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


def summary_op(op: Int) -> Bool:
    return op in [
        SUM,
        MEAN,
        COUNT,
        LEN,
        NULL_COUNT,
        MIN,
        MAX,
        ARG_MIN,
        ARG_MAX,
        NAN_MIN,
        NAN_MAX,
    ]


def field_mode(outputs: List[ReductionOutput], index: Int) -> UInt32:
    var mode = UInt32(0)
    for output in outputs:
        if output.field == index:
            if output.op in [SUM, MEAN]:
                mode |= TOTAL
            elif output.op not in [COUNT, LEN, NULL_COUNT]:
                mode |= EXTREMA
    return mode


@fieldwise_init
struct DoubleReductions(Copyable, Movable):
    var columns: List[String]
    var outputs: List[ReductionOutput]


def plan_double_reductions(
    region: LazyFrame,
    *,
    resident: Bool = False,
) raises -> Optional[DoubleReductions]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    var columns = List[String]()
    var names = List[String]()
    var outputs = List[ReductionOutput]()
    var needs_summary = False
    var count = False
    var extreme = False
    for expr in nodes[1].exprs:
        ref tree = expr._nodes
        if (
            len(tree) != 2
            or tree[0].op != COL
            or not summary_op(tree[1].op)
            or (
                tree[1].op in [ARG_MIN, ARG_MAX]
                and frame.height() > Int(UInt32.max)
            )
            or tree[1].left != 0
            or tree[1].right >= 0
            or tree[1].extra >= 0
            or expr._name in names
        ):
            return None
        ref name = tree[0].text
        var index = 0
        while index < len(columns) and columns[index] != name:
            index += 1
        if index == len(columns):
            if index >= MAX_FIELDS or name not in frame.columns():
                return None
            var column = frame.column(name)
            if column.dtype() != DataType.FLOAT64 or not _native_input[
                DType.float64
            ](column):
                return None
            columns.append(name.copy())
        names.append(expr._name.copy())
        outputs.append(
            ReductionOutput(
                index, expr._name.copy(), tree[1].op, tree[1].min_count
            )
        )
        needs_summary |= tree[1].op in [
            SUM,
            MEAN,
            LEN,
            NULL_COUNT,
            NAN_MIN,
            NAN_MAX,
        ]
        count |= tree[1].op == COUNT
        extreme |= tree[1].op in [MIN, MAX, ARG_MIN, ARG_MAX]
    # Leave plain positional extrema and standalone counts on their
    # existing specialized paths. Mixed summaries share one field scan.
    if (
        not needs_summary
        and not (count and extreme)
        and not (resident and extreme)
    ):
        return None
    return DoubleReductions(columns^, outputs^)


def double_reduction_key(plan: DoubleReductions) -> String:
    var key = String("binary64_reduce:v1:fields=") + String(len(plan.columns))
    for output in plan.outputs:
        key += ":" + String(output.field) + "/" + String(output.op)
    return key^


struct _State(Copyable, Movable):
    var mode: UInt32
    var width: Int
    var selected: Int
    var minimum: UInt64
    var maximum: UInt64
    var arg_min: Int
    var arg_max: Int
    var special: UInt64
    var total: Float64
    var valid: Int
    var nonzero: Int
    var low: Int
    var high: Int

    def __init__(out self, mode: UInt32):
        self.mode = mode
        self.width = partial_width(mode)
        self.selected = 0
        self.minimum = 0
        self.maximum = 0
        self.arg_min = 0
        self.arg_max = 0
        self.special = 0
        self.total = 0
        self.valid = 0
        self.nonzero = 0
        self.low = NONFINITE
        self.high = 0

    def merge(mut self, words: Span[UInt64, _]):
        for i in range(0, len(words), self.width):
            var info = words[i]
            var valid = Int(info & 255)
            if self.mode & TOTAL:
                self.total += bitcast[DType.float64](words[i + 1])
                self.nonzero += Int((info >> 16) & 65535)
                self.low = min(self.low, Int((info >> 32) & 65535))
                self.high = max(self.high, Int(info >> 48))
            if valid and Bool(self.mode & EXTREMA):
                var end = i + self.width
                var lo = words[end - 3]
                var hi = words[end - 2]
                var ranks = words[end - 1]
                # Partials arrive in input order. Equal codes keep the
                # first value, even for opposite zero signs or all NaNs.
                if not self.valid or float64_extreme_code(
                    lo, True
                ) > float64_extreme_code(self.minimum, True):
                    self.minimum = lo
                    self.arg_min = self.selected + Int(ranks & 255)
                if not self.valid or float64_extreme_code(
                    hi, False
                ) > float64_extreme_code(self.maximum, False):
                    self.maximum = hi
                    self.arg_max = self.selected + Int((ranks >> 8) & 255)
                var flags = ranks >> 16
                if flags & 6:
                    self.special &= 7
                self.special |= flags
            self.valid += valid
            self.selected += Int((info >> 8) & 255)

    def extreme(self, op: Int) -> Float64:
        var low = op in [MIN, NAN_MIN]
        var raw = self.minimum if low else self.maximum
        var value = bitcast[DType.float64](raw)
        if op in [NAN_MIN, NAN_MAX]:
            if self.special & 1:
                return Float64(0) / Float64(0)
            # nan_min/max use the CPU scalar min/max tie rule. Reproduce
            # the first, opposite and last sign when both zeros occurred.
            if value == 0 and (self.special & 6) == 6:
                var last = bitcast[DType.float64]((self.special >> 3) << 63)
                if low:
                    return min(min(value, -value), last)
                return max(max(value, -value), last)
        if not float64_extreme_code(raw, low):
            return Float64(0) / Float64(0)
        return value

    def safe(self) -> Bool:
        if self.high == NONFINITE:
            return False
        if self.nonzero <= 2:
            # At most one addition with two nonzero operands.
            return True
        # Every subset total is a multiple of 2**(low - 1074). The
        # triangle inequality bounds its leading bit independently of
        # signs, CPU worker assignment and the order of GPU partials.
        var top = self.high + Int(bit_width(UInt64(self.nonzero - 1)))
        return top <= 2097 and top - self.low < 53


def _window(
    scope: Scope,
    part: Series,
    mapped: Bool,
    mut state: _State,
    mut times: HandoffTimings,
) raises:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var n = len(part)
    var parts = (n + ROWS_PER_PARTIAL - 1) // ROWS_PER_PARTIAL
    var size = 8 * state.width * parts
    var hold = _NativeReservation(scope, 2 * size, owned=size, staging=size)
    var input = _place[DType.float64](scope, part, mapped)
    var values = input.values().create_sub_buffer[DType.uint64](
        input.value_offset, n
    )
    var nullable = input.has_validity()
    var bits = (
        input.validity()
        .value()
        .copy() if nullable else values.create_sub_buffer[DType.uint8](0, 1)
    )
    var words = List[UInt64](length=state.width * parts, fill=0)
    var output = ctx.enqueue_create_buffer[DType.uint64](len(words))
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[double_partials](
            values,
            bits,
            state.mode,
            UInt32(nullable),
            UInt32(input.validity_bit_offset),
            UInt32(n),
            UInt32(parts),
            output,
            grid_dim=(parts + 127) // 128,
            block_dim=128,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, words.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (words^, output^, bits^, values^, input^, hold^)
        raise error^
    _ = (output^, bits^, values^, input^, hold^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    state.merge(Span(words))
    times.finish_ns += Int(perf_counter_ns()) - started


def finish_double_reductions(
    outputs: List[ReductionOutput], states: List[_State]
) raises -> DataFrame:
    var results = List[Series]()
    for output in outputs:
        ref s = states[output.field]
        if output.op in [COUNT, LEN, NULL_COUNT]:
            var n = s.valid
            if output.op == LEN:
                n = s.selected
            elif output.op == NULL_COUNT:
                n = s.selected - s.valid
            results.append(Series(output.name, Column[Int64]([Int64(n)])))
            continue
        if output.op in [ARG_MIN, ARG_MAX]:
            var pos = s.arg_min if output.op == ARG_MIN else s.arg_max
            results.append(
                Series(
                    output.name, Column[UInt32]([UInt32(pos)], [s.valid > 0])
                )
            )
            continue
        if output.op in [MIN, MAX, NAN_MIN, NAN_MAX]:
            results.append(
                Series(
                    output.name,
                    Column[Float64]([s.extreme(output.op)], [s.valid > 0]),
                )
            )
            continue
        var mean = output.op == MEAN
        var valid = s.valid > 0 if mean else s.valid >= output.min_count
        if valid and not s.safe():
            raise data_fault("Float64 aggregate needs CPU accumulation order")
        var value = s.total / Float64(s.valid) if mean and valid else s.total
        results.append(Series(output.name, Column[Float64]([value], [valid])))
    return DataFrame(results^)


def execute_double_reductions(
    region: LazyFrame, plan: DoubleReductions, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Binary64 reduction requires Metal")
    else:
        var frame = row_scan_frame(region, 0)
        var times = HandoffTimings()
        var limit = region._plan.device_memory_limit()
        var scope = Scope(
            budget=limit,
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        if frame.height():
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
        # Copied values, a possibly unaligned bitmap and two copies of
        # each partial. Page-aligned mappings are for unlimited runs.
        var states = List[_State]()
        var largest = 0
        for index in range(len(plan.columns)):
            states.append(_State(field_mode(plan.outputs, index)))
            largest = max(largest, states[index].width)
        var width = 262144
        if limit >= 0 and frame.height():
            _ = scope.check(16 * largest + 10)
            width = min(width, (limit - 16 * largest) // 10)
        for index in range(len(plan.columns)):
            ref name = plan.columns[index]
            for part in frame.column(name).chunks():
                for i in range(0, len(part), width):
                    _window(
                        scope,
                        part.slice(i, min(width, len(part) - i)),
                        zero_copy and limit < 0,
                        states[index],
                        times,
                    )
        started = Int(perf_counter_ns())
        var result = finish_double_reductions(plan.outputs, states)
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
