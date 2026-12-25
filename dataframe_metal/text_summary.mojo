"""Use a text predicate's device flags directly as a numeric selection."""

from max.gpu.host import DeviceBuffer
from std.sys import size_of
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
    col,
)
from dataframe.expr import COL
from dataframe.planning.model import SCAN_FRAME, FILTER, SELECT
from .row_selection_layout import row_scan_frame
from .selection_plan import SelectionReduction, plan_selection
from .selection_reduce import _Total, _finish, _merge_partials, _field
from .text_windows import (
    TextWindow,
    text_windows,
    TEXT_SUMMARY_WINDOW,
    summary_blocks,
)
from .utf8_literal_predicate import (
    LiteralFilter,
    plan_utf8_filter,
    literal_key,
    _enqueue_flags,
)
from .accelerator.gpu.numeric_view import NumericView
from .accelerator.gpu.selection_inputs import SelectionGroup
from .accelerator.gpu.selection_reduce import (
    SELECTION_STATE_WORDS,
    SELECTION_WORDS,
)
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import _NativeReservation, upload_native
from .accelerator.gpu.target import METAL_TARGET


@fieldwise_init
struct TextSummary(Copyable, Movable):
    var predicate: LiteralFilter
    var reductions: SelectionReduction


def plan_text_summary(region: LazyFrame) raises -> Optional[TextSummary]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 3
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != FILTER
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
        or nodes[2].kind != SELECT
        or nodes[2].left != 1
    ):
        return None
    ref predicate = nodes[1].exprs[0]
    if not predicate._nodes or predicate._nodes[0].op != COL:
        return None
    var frame = row_scan_frame(region, 0)
    ref name = predicate._nodes[0].text
    if (
        frame.height() > Int(Int32.max)
        or name not in frame.columns()
        or frame.column(name).dtype() not in [DataType.STRING, DataType.BINARY]
    ):
        return None
    # Offer just the predicate column for planning. Unrelated payloads
    # never need a gather layout and never cross the device boundary.
    var condition = plan_utf8_filter(
        frame.lazy().filter(predicate).select(col(name))
    )
    if not condition:
        return None
    var summary = frame.lazy().select_exprs(nodes[2].exprs)
    var reductions = plan_selection(summary._plan, masked=True)
    if not reductions:
        return None
    for field in reductions.value().fields:
        for chunk in frame._columns[field.column].chunks():
            comptime for t in range(3):
                comptime D = DType.int32 if t == 0 else (
                    DType.int64 if t == 1 else DType.float32
                )
                if field.dtype == DataType.of(D):
                    if not chunk._data.isa[Column[Scalar[D]]]():
                        return None
                    ref c = chunk._data[Column[Scalar[D]]]
                    if c._data.repeats() or c._bits.repeats():
                        return None
    return TextSummary(condition.take(), reductions.take())


def text_summary_key(plan: TextSummary) -> String:
    var key = String("text_summary:v1:") + literal_key(plan.predicate)
    for field in plan.reductions.fields:
        key += ":" + field.dtype.name() + "/" + String(field.column)
    for output in plan.reductions.outputs:
        key += (
            ":"
            + String(output.field)
            + "/"
            + String(output.op)
            + "/"
            + String(output.min_count)
        )
    return key^


def _reduce_field[
    D: DType
](
    scope: Scope,
    plan: SelectionReduction,
    index: Int,
    source: Series,
    flags: DeviceBuffer[DType.uint32],
    mut total: _Total,
    mut times: HandoffTimings,
) raises:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var rows = len(source)
    var blocks = summary_blocks(rows)
    var exact = D == DType.float32 and plan.fields[index].needs_sum
    var words = blocks * (SELECTION_STATE_WORDS + 1)
    var aux = 9 * blocks if exact else 0
    var special_count = 6 * blocks if exact else 0
    var bytes = (SELECTION_WORDS + words + aux) * 8 + special_count * 4
    var reservation = _NativeReservation(
        scope, 2 * bytes, owned=bytes, staging=bytes
    )
    var input = upload_native[D](scope, source)
    var values = input.values().create_sub_buffer[DType.uint8](
        input.value_offset * size_of[Scalar[D]](), rows * size_of[Scalar[D]]()
    )
    var validity = input.validity()
    var bits = validity.take() if validity else values.copy()
    var view = NumericView(
        values^, bits^, input.validity_bit_offset, rows, 0, input.has_validity()
    )
    # A single identity segment, with flags in place of a ticket vector.
    var group = SelectionGroup(index, 0)
    group.grid = blocks
    group.count = 1
    var meta: List[UInt64] = [0, UInt64(blocks), UInt64(rows), 0, 0, 0]
    var desc = ctx.enqueue_create_buffer[DType.uint64](SELECTION_WORDS)
    var states = ctx.enqueue_create_buffer[DType.int64](words)
    var bins = states.copy()
    var specials = flags.copy()
    if exact:
        bins = ctx.enqueue_create_buffer[DType.int64](aux)
        specials = ctx.enqueue_create_buffer[DType.uint32](special_count)
    var host = List[Int64](length=words, fill=-1)
    var host_bins = List[Int64](length=aux, fill=0)
    var host_specials = List[UInt32](length=special_count, fill=0)
    try:
        ctx.enqueue_copy(desc, meta.unsafe_ptr())
        scope.record_upload(SELECTION_WORDS * 8)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        _field[D, True](
            plan, scope, view, group, flags, desc, states, bins, specials
        )
        scope.enqueue_download(ctx, states, host.unsafe_ptr())
        if exact:
            scope.enqueue_download(ctx, bins, host_bins.unsafe_ptr())
            scope.enqueue_download(ctx, specials, host_specials.unsafe_ptr())
        scope.synchronize()
        times.kernel_ns += Int(perf_counter_ns()) - started
    except error:
        scope.synchronize()
        _ = (input^, view^, meta^, desc^, states^, bins^, specials^)
        _ = (reservation^, host^, host_bins^, host_specials^)
        raise error^
    _ = (input^, view^, meta^, desc^, states^, bins^, specials^)
    started = Int(perf_counter_ns())
    _merge_partials(
        total,
        plan.fields[index],
        group,
        Span(host),
        Span(host_bins),
        Span(host_specials),
    )
    for b in range(blocks):
        total.selected += Int(host[blocks * SELECTION_STATE_WORDS + b])
    _ = (reservation^, host^, host_bins^, host_specials^)
    times.finish_ns += Int(perf_counter_ns()) - started


def execute_text_summary(
    region: LazyFrame, plan: TextSummary
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Text summaries require Metal")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var frame = row_scan_frame(region, 0)
        var times = HandoffTimings()
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var parts = frame.column(plan.predicate.column).chunks()
        var windows = List[List[TextWindow]]()
        var totals = List[_Total]()
        for field in plan.reductions.fields:
            totals.append(_Total())
        var memory = scope.info()
        var available = max(0, memory[2] - memory[0]) if memory[2] >= 0 else -1
        # Preflight every text span before submitting any predicate.
        for part in parts:
            windows.append(
                text_windows(
                    part._data[StringColumn],
                    available,
                    TEXT_SUMMARY_WINDOW,
                    len(plan.predicate.literal),
                )
            )
        if frame.height():
            var started = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
        var base = 0
        for i in range(len(parts)):
            for window in windows[i]:
                var owner = _enqueue_flags(
                    scope,
                    parts[i]._data[StringColumn],
                    plan.predicate,
                    times,
                    window.start,
                    window.rows,
                )
                try:
                    for index in range(len(plan.reductions.fields)):
                        ref field = plan.reductions.fields[index]
                        var source = frame._columns[field.column].slice(
                            base + window.start, window.rows
                        )
                        comptime for t in range(3):
                            comptime D = DType.int32 if t == 0 else (
                                DType.int64 if t == 1 else DType.float32
                            )
                            if field.dtype == DataType.of(D):
                                _reduce_field[D](
                                    scope,
                                    plan.reductions,
                                    index,
                                    source,
                                    owner.flags,
                                    totals[index],
                                    times,
                                )
                except error:
                    scope.synchronize()
                    _ = owner^
                    raise error^
                _ = owner^
            base += len(parts[i])
        var finish = Int(perf_counter_ns())
        var result = _finish(plan.reductions, totals)
        times.finish_ns += Int(perf_counter_ns()) - finish
        if scope.initialized():
            scope.mark_success()
        return (result^, times^)
