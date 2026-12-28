"""Direct higher moments with exact integer tile sums and a Float64 merge."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.aggregation.scalar_states import MomentState
from dataframe.expr import (
    COL,
    SKEW,
    KURTOSIS,
    ROLLING_SKEW,
    ROLLING_KURTOSIS,
    ROLLING_BIAS,
    ROLLING_FISHER,
    rolling_options,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.central_stats import TILE, WORDS, central_int32
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct CentralPlan(Copyable, Movable):
    var source: String
    var output: String
    var skew: Bool
    var fisher: Bool
    var bias: Bool
    var width: Int
    var needed: Int
    var before: Int


def plan_central(region: LazyFrame) raises -> Optional[CentralPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref select = nodes[1]
    if select.kind != SELECT or select.left != 0 or len(select.exprs) != 1:
        return None
    ref expression = select.exprs[0]
    ref tree = expression._nodes
    if len(tree) != 2 or tree[0].op != COL:
        return None
    ref agg = tree[1]
    var moving = agg.op in [ROLLING_SKEW, ROLLING_KURTOSIS]
    if (
        (not moving and agg.op not in [SKEW, KURTOSIS])
        or agg.left != 0
        or agg.right >= 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if tree[0].text not in frame.columns():
        return None
    var source = frame.column(tree[0].text)
    if source.dtype() != DataType.INT32:
        return None
    for part in source.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return None
    if moving:
        if (
            source.n_chunks() > 1
            or agg.integer < 1
            or agg.integer > TILE
            or agg.floating < -1
            or agg.floating > Float64(agg.integer)
        ):
            return None
        var options = rolling_options(agg)
        if options.weights:
            return None
        var width = Int(agg.integer)
        var needed = width if agg.floating < 0 else Int(agg.floating)
        return CentralPlan(
            tree[0].text.copy(),
            expression._name.copy(),
            agg.op == ROLLING_SKEW,
            (agg.min_count & ROLLING_FISHER) != 0,
            (agg.min_count & ROLLING_BIAS) != 0,
            width,
            needed,
            width // 2 if options.center else width - 1,
        )
    return CentralPlan(
        tree[0].text.copy(),
        expression._name.copy(),
        agg.op == SKEW,
        (agg.integer & 2) != 0,
        (agg.integer & 1) != 0,
        0,
        0,
        0,
    )


def _power(words: List[Int64], pos: Int, digits: Int) -> Float64:
    var result = Float64(0)
    for i in range(digits):
        result = result * 4194304.0 + Float64(words[pos + digits - i - 1])
    return result


def _combine(
    mut state: MomentState,
    mut anchor: Int64,
    words: List[Int64],
    start: Int = 0,
    end: Int = -1,
):
    for pos in range(start, len(words) if end < 0 else end, WORDS):
        if not words[pos]:
            continue
        var tile = MomentState()
        tile.count = words[pos]
        if not state.count:
            anchor = words[pos + 1]
        # Keep the origin fixed across windows so nearby large observations
        # do not lose their fractional means when combining states.
        var d = Float64(words[pos + 2]) / Float64(tile.count)
        tile.mean = Float64(words[pos + 1] - anchor) + d
        var s1 = Float64(words[pos + 2])
        var s2 = _power(words, pos + 3, 3)
        var s3 = _power(words, pos + 6, 3)
        var s4 = _power(words, pos + 9, 5)
        tile.m2 = s2 - d * s1
        tile.m3 = s3 - 3 * d * s2 + 2 * d * d * s1
        tile.m4 = s4 - 4 * d * s3 + 6 * d * d * s2 - 3 * d * d * d * s1
        state.merge(tile)


def execute_central(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal moments need an Apple target")
    else:
        var offered = plan_central(region)
        if not offered:
            raise Error("Metal moments require one direct Int32 column")
        var plan = offered.take()
        var source = row_scan_frame(region, 0).column(plan.source)
        var times = HandoffTimings()
        var state = MomentState()
        var anchor = Int64(0)
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var info = scope.info()
        var window = 65536
        if info[2] >= 0:
            window = min(window, max(1, (info[2] - 2 * WORDS * 8 - 4) // 12))
        var values = List[Float64](capacity=len(source) if plan.width else 1)
        var valid = List[Bool](capacity=len(source) if plan.width else 1)
        if plan.width:
            window = 8192
            if info[2] >= 0:
                # Overlap covers the history and lookahead at each boundary.
                window = min(
                    window,
                    max(
                        1, (info[2] - 12 * plan.width - 4) // (12 + 16 * WORDS)
                    ),
                )
        for part in source.chunks():
            for start in range(0, len(part), window):
                started = Int(perf_counter_ns())
                var end = min(start + window, len(part))
                var left = max(0, start - plan.before)
                var right = min(
                    len(part), end + plan.width - plan.before - 1
                ) if plan.width else end
                var chunk = part.slice(left, right - left)
                var tiles = (
                    end
                    - start if plan.width else (len(chunk) + TILE - 1) // TILE
                )
                var size = checked_mul(tiles * WORDS, 8)
                var reserved = _NativeReservation(
                    scope, 2 * size + 1, owned=size + 1, staging=size
                )
                var input = _place[DType.int32](scope, chunk, zero_copy)
                var mask = input.validity()
                var bits = mask.take() if mask else ctx.enqueue_create_buffer[
                    DType.uint8
                ](1)
                var output = ctx.enqueue_create_buffer[DType.int64](
                    tiles * WORDS
                )
                var words = List[Int64](length=tiles * WORDS, fill=0)
                times.upload_ns += Int(perf_counter_ns()) - started
                started = Int(perf_counter_ns())
                try:
                    ctx.enqueue_function[central_int32](
                        input.values(),
                        Int64(input.value_offset),
                        bits,
                        Int64(input.validity_bit_offset),
                        UInt32(input.has_validity()),
                        UInt32(len(chunk)),
                        UInt32(tiles),
                        UInt32(start - left),
                        UInt32(plan.width),
                        UInt32(plan.before),
                        output,
                        grid_dim=(tiles + 63) // 64,
                        block_dim=64,
                    )
                    scope.record_launches()
                    scope.enqueue_download(ctx, output, words.unsafe_ptr())
                    scope.synchronize()
                except error:
                    try:
                        scope.synchronize()
                    except:
                        pass
                    _ = (input^, bits^, output^, words^, reserved^)
                    raise error^
                times.kernel_ns += Int(perf_counter_ns()) - started
                started = Int(perf_counter_ns())
                if plan.width:
                    for pos in range(0, len(words), WORDS):
                        var tile = MomentState()
                        _combine(tile, anchor, words, pos, pos + WORDS)
                        var value = tile.skew(
                            plan.bias
                        ) if plan.skew else tile.kurtosis(
                            plan.fisher, plan.bias
                        )
                        valid.append(
                            Bool(value) and tile.count >= Int64(plan.needed)
                        )
                        values.append(value.value() if value else Float64(0))
                else:
                    _combine(state, anchor, words)
                times.finish_ns += Int(perf_counter_ns()) - started
                _ = (input^, bits^, output^, reserved^)
        started = Int(perf_counter_ns())
        if not plan.width:
            var answer = state.skew(plan.bias) if plan.skew else state.kurtosis(
                plan.fisher, plan.bias
            )
            values.append(answer.value() if answer else Float64(0))
            valid.append(Bool(answer))
        var result = DataFrame(
            [Series(plan.output, Column[Float64](values^, valid))]
        )
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
