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
)
from dataframe.expr import COL, VAR, STD, MEAN
from dataframe.planning.model import SCAN_FRAME, FILTER, SELECT
from .row_selection_layout import row_scan_frame
from .selection_plan import SelectionReduction, plan_selection
from .selection_reduce import _Total, _finish, _merge_partials, _field, _launch
from .moment_plan import MomentOutput
from .moment_reduce import finish_moment_outputs
from .multi_plan import ReductionOutput
from .text_windows import summary_blocks
from .utf8_literal_predicate import literal_key
from .validity_summary import (
    ValiditySummary,
    WindowSink,
    direct_match,
    expand_selection,
    plan_window_filter,
    selected_windows,
    selection_bytes,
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
    var predicate: ValiditySummary
    var signature: String
    var reductions: SelectionReduction
    var outputs: List[MomentOutput]
    var moments: List[Bool]


def plan_text_summary(region: LazyFrame) raises -> Optional[TextSummary]:
    ref nodes = region._plan._nodes
    var last = len(nodes) - 1
    if (
        last < 1
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or (last > 1 and nodes[1].kind != FILTER)
        or nodes[last].kind != SELECT
    ):
        return None
    var limited = region._plan.device_memory_limit() >= 0
    if last == 1 and not limited:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() > Int(Int32.max):
        return None
    # Leave pure native filters to their existing calibrated routes.
    var names = frame.columns()
    var wider = False
    for i in range(1, last):
        if nodes[i].kind != FILTER or len(nodes[i].exprs) != 1:
            return None
        for term in nodes[i].exprs[0]._nodes:
            if (
                term.op == COL
                and term.text in names
                and frame.column(term.text).dtype()
                not in [
                    DataType.INT32,
                    DataType.INT64,
                    DataType.FLOAT32,
                    DataType.BOOL,
                ]
            ):
                wider = True
    if not wider and not limited:
        return None
    var any_moments = False
    for expr in nodes[last].exprs:
        if (
            len(expr._nodes) != 2
            or expr._nodes[0].op != COL
            or expr._nodes[0].text not in names
        ):
            return None
        ref aggregate = expr._nodes[1]
        if aggregate.op in [VAR, STD]:
            if (
                aggregate.integer < 0
                or aggregate.right >= 0
                or aggregate.extra >= 0
            ):
                return None
            any_moments = True
    if not wider and not any_moments:
        return None
    var condition = plan_window_filter(region)
    if not condition or (
        not (limited and any_moments)
        and not condition.value().text
        and not condition.value().inputs
    ):
        return None
    var summary = frame.lazy().select_exprs(nodes[last].exprs)
    # Bind moments to the same field as an ordinary mean, while preserving
    # the requested operation and ddof for the final result.
    if any_moments:
        for i in range(len(nodes[last].exprs)):
            ref op = summary._plan._nodes[1].exprs[i]._nodes[1]
            if op.op in [VAR, STD]:
                op.op = MEAN
                op.integer = 0
                op.min_count = 0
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
    var signature = (
        String("text_summary:v1:")
        + literal_key(condition.value().text[0]) if direct_match(
            condition.value()
        ) else String("mixed_summary:v1:")
        + condition.value().key(frame)
    )
    var outputs = List[MomentOutput]()
    var moments = List[Bool](length=len(reductions.value().fields), fill=False)
    if any_moments:
        signature = String("windowed_moments:v1:") + signature.copy()
        for i in range(len(reductions.value().outputs)):
            ref binding = reductions.value().outputs[i]
            ref op = nodes[last].exprs[i]._nodes[1]
            var parameter = Int64(binding.min_count)
            if op.op in [VAR, STD]:
                moments[binding.field] = True
                parameter = op.integer
            outputs.append(
                MomentOutput(
                    binding.field, binding.name.copy(), op.op, parameter
                )
            )
            signature += ":out" + String(op.op) + "/" + String(parameter)
    return TextSummary(
        condition.take(), signature^, reductions.take(), outputs^, moments^
    )


def text_summary_key(plan: TextSummary) -> String:
    var key = plan.signature.copy()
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
    mut data: List[Int128],
    filtered: Bool,
    mut times: HandoffTimings,
) raises:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var rows = len(source)
    var blocks = summary_blocks(rows)
    var exact = D == DType.float32 and plan.fields[index].needs_sum
    var trailer = (18 if D == DType.float32 else 8) if data else 0
    var words = blocks * (SELECTION_STATE_WORDS + 1 + trailer)
    var aux = 9 * blocks if exact else 0
    var special_count = (7 if data else 6) * blocks if exact else 0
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
    if not filtered:
        meta[4] = UInt64.max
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
        if data:
            _launch[D, True, True, True, True](
                scope, view, group, flags, desc, states, bins, specials
            )
        else:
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
        if data:
            var at = blocks * (SELECTION_STATE_WORDS + 1) + b * trailer
            comptime if D == DType.float32:
                for word in range(18):
                    data[9 + word] += Int128(host[at + word])
                data[27] |= Int128(host_specials[6 * blocks + b])
            else:
                if host[at + 6] != host[b * SELECTION_STATE_WORDS + 2]:
                    raise Error("Window moment and selection counts differ")
                data[0] += Int128(host[at])
                data[1] += Int128(host[at + 1])
                for word in range(4):
                    data[9 + word] += Int128(host[at + 2 + word])
    _ = (reservation^, host^, host_bins^, host_specials^)
    times.finish_ns += Int(perf_counter_ns()) - started


@fieldwise_init
struct _SummarySink(WindowSink):
    var reductions: SelectionReduction
    var totals: List[_Total]
    var data: List[List[Int128]]
    var partial_bytes: Int

    def scratch(self, plan: ValiditySummary, rows: Int) -> Int:
        # Fields run serially. Cover one native column, validity staging,
        # both descriptors and both copies of the largest partial layout.
        return (
            selection_bytes(plan, rows)
            + 10 * rows
            + 96
            + 2 * self.partial_bytes * summary_blocks(rows)
        )

    def consume(
        mut self,
        scope: Scope,
        frame: DataFrame,
        plan: ValiditySummary,
        start: Int,
        rows: Int,
        flags: DeviceBuffer[DType.uint32],
        mut times: HandoffTimings,
    ) raises:
        var selected = expand_selection(
            scope, frame, plan, start, rows, flags, times
        )
        try:
            for index in range(len(self.reductions.fields)):
                ref field = self.reductions.fields[index]
                var source = frame._columns[field.column].slice(start, rows)
                comptime for t in range(3):
                    comptime D = DType.int32 if t == 0 else (
                        DType.int64 if t == 1 else DType.float32
                    )
                    if field.dtype == DataType.of(D):
                        _reduce_field[D](
                            scope,
                            self.reductions,
                            index,
                            source,
                            selected.flags,
                            self.totals[index],
                            self.data[index],
                            Bool(plan.code),
                            times,
                        )
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = selected^
            raise error^
        _ = selected^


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
        var sink = _SummarySink(
            plan.reductions.copy(), List[_Total](), List[List[Int128]](), 0
        )
        for i in range(len(plan.reductions.fields)):
            ref field = plan.reductions.fields[i]
            var floating = field.dtype == DataType.FLOAT32
            var size = 160 if floating and field.needs_sum else 64
            if plan.moments[i]:
                size += 148 if floating else 64
            sink.partial_bytes = max(sink.partial_bytes, size)
            sink.totals.append(_Total())
            sink.data.append(
                List[Int128](length=28 if plan.moments[i] else 0, fill=0)
            )
        if frame.height():
            selected_windows(scope, frame, plan.predicate, sink, times)
        var finish = Int(perf_counter_ns())
        var result: DataFrame
        if plan.outputs:
            # Do not evaluate the surrogate means. A Float32 variance
            # has its own centering and precision checks.
            var ordinary = plan.reductions.copy()
            ordinary.outputs = List[ReductionOutput]()
            for i in range(len(plan.outputs)):
                if plan.outputs[i].op not in [VAR, STD]:
                    ordinary.outputs.append(plan.reductions.outputs[i].copy())
            var counts = List[Int]()
            var floats = List[Bool]()
            for i in range(len(sink.totals)):
                counts.append(sink.totals[i].count)
                var floating = (
                    plan.reductions.fields[i].dtype == DataType.FLOAT32
                )
                floats.append(floating)
                if floating and plan.moments[i]:
                    for b in range(9):
                        sink.data[i][b] = sink.totals[i].bins[b]
            result = finish_moment_outputs(
                plan.outputs,
                _finish(ordinary, sink.totals),
                sink.data,
                counts,
                floats,
                True,
            )
        else:
            result = _finish(plan.reductions, sink.totals)
        times.finish_ns += Int(perf_counter_ns()) - finish
        if scope.initialized():
            scope.mark_success()
        return (result^, times^)
