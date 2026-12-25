"""Bounded ungrouped Float64 totals with an order-independence check."""

from std.bit import bit_width
from std.memory import bitcast
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, COUNT, MEAN, SUM
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.faults import data_fault
from .accelerator.gpu.double_reduce import (
    double_partials,
    NONFINITE,
    ROWS_PER_PARTIAL,
)
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .multi_plan import ReductionOutput, MAX_FIELDS
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DoubleReductions(Copyable, Movable):
    var columns: List[String]
    var outputs: List[ReductionOutput]


def plan_double_reductions(
    region: LazyFrame,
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
    var needs_sum = False
    for expr in nodes[1].exprs:
        ref tree = expr._nodes
        if (
            len(tree) != 2
            or tree[0].op != COL
            or tree[1].op not in [SUM, MEAN, COUNT]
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
        needs_sum |= tree[1].op != COUNT
    if not needs_sum:
        return None
    return DoubleReductions(columns^, outputs^)


def double_reduction_key(plan: DoubleReductions) -> String:
    var key = String("binary64_reduce:v1:fields=") + String(len(plan.columns))
    for output in plan.outputs:
        key += ":" + String(output.field) + "/" + String(output.op)
    return key^


struct _State(Copyable, Movable):
    var total: Float64
    var valid: Int
    var nonzero: Int
    var low: Int
    var high: Int

    def __init__(out self):
        self.total = 0
        self.valid = 0
        self.nonzero = 0
        self.low = NONFINITE
        self.high = 0

    def merge(mut self, words: List[UInt64]):
        for i in range(0, len(words), 2):
            self.total += bitcast[DType.float64](words[i])
            var info = words[i + 1]
            self.valid += Int(info & 65535)
            self.nonzero += Int((info >> 16) & 65535)
            self.low = min(self.low, Int((info >> 32) & 65535))
            self.high = max(self.high, Int(info >> 48))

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
    var size = 16 * parts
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
    var words = List[UInt64](length=2 * parts, fill=0)
    var output = ctx.enqueue_create_buffer[DType.uint64](len(words))
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[double_partials](
            values,
            bits,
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
    state.merge(words)
    times.finish_ns += Int(perf_counter_ns()) - started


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
        var width = 262144
        if limit >= 0:
            width = min(width, max(1, (limit - 32) // 10))
        var states = List[_State]()
        for name in plan.columns:
            var state = _State()
            for part in frame.column(name).chunks():
                for i in range(0, len(part), width):
                    _window(
                        scope,
                        part.slice(i, min(width, len(part) - i)),
                        zero_copy and limit < 0,
                        state,
                        times,
                    )
            states.append(state^)
        started = Int(perf_counter_ns())
        var results = List[Series]()
        for output in plan.outputs:
            ref s = states[output.field]
            if output.op == COUNT:
                results.append(
                    Series(output.name, Column[Int64]([Int64(s.valid)]))
                )
                continue
            var mean = output.op == MEAN
            var valid = s.valid > 0 if mean else s.valid >= output.min_count
            if valid and not s.safe():
                raise data_fault(
                    "Float64 aggregate needs CPU accumulation order"
                )
            var value = (
                s.total / Float64(s.valid) if mean and valid else s.total
            )
            results.append(
                Series(output.name, Column[Float64]([value], [valid]))
            )
        var result = DataFrame(results^)
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
