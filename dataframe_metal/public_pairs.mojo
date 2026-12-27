"""Lazy Pearson correlation and covariance over a shared Int32 pair."""
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from .accelerator.gpu.paired import PAIR_WORDS
from dataframe import DataFrame, DataType, LazyFrame
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place, _partials
from .accelerator.gpu.typed_storage import NativeColumnAny, upload_native
from .resident_pairs import (
    paired_columns,
    resident_pairs,
    accumulate_pair,
    finish_pair,
)
from .row_filter_plan import plan_row_filter, _physical_predicate_buffers
from .row_selection_layout import row_scan_frame
from .validity_summary import (
    ValiditySummary,
    WindowSink,
    SelectionFlags,
    expand_selection,
    plan_window_filter,
    selected_windows,
    selection_bytes,
)


@fieldwise_init
struct PairSelect(Movable):
    var prefix: LazyFrame
    var inputs: List[String]
    var window: Optional[ValiditySummary]
    var key: String


def plan_pair_select(region: LazyFrame) raises -> Optional[PairSelect]:
    ref nodes = region._plan._nodes
    var last = len(nodes) - 1
    if (
        last < 1
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[last].kind != SELECT
        or nodes[last].left != last - 1
    ):
        return None
    var names = paired_columns(nodes[last].exprs)
    if not names:
        return None
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var frame = row_scan_frame(prefix, 0)
    if frame.height() >= Int(Int32.max):
        return None
    var window = Optional[ValiditySummary]()
    var key = String("paired_int32:v1")
    # Retain the mapped single-pass route for unrestricted Int32 inputs.
    # Other predicates and finite budgets use the bounded selection path.
    var bounded = region._plan.device_memory_limit() >= 0
    if last > 1 and not bounded:
        var filter = plan_row_filter(prefix)
        if filter:
            for name in filter.value().inputs:
                if (
                    name not in frame.columns()
                    or frame.column(name).dtype() != DataType.INT32
                ):
                    bounded = True
            if not bounded:
                for name in filter.value().inputs:
                    if name not in names:
                        names.append(name.copy())
        else:
            bounded = True
    if bounded:
        window = plan_window_filter(region)
        if not window:
            return None
        key = String("paired_windows:v1:") + window.value().key(frame)
    for name in names:
        if name not in frame.columns():
            return None
        var source = frame.column(name)
        if source.dtype() != DataType.INT32:
            return None
        for part in source.chunks():
            if len(part) and not _physical_predicate_buffers(part):
                return None
    return PairSelect(prefix^, names^, window^, key^)


@fieldwise_init
struct _PairSink(WindowSink):
    var pair: List[String]
    var totals: List[Int128]

    def scratch(self, plan: ValiditySummary, rows: Int) -> Int:
        # Per input, four value bytes and up to two bytes for the
        # original and repacked validity. A self-pair uploads only once.
        var fields = 1 if self.pair[0] == self.pair[1] else 2
        var selection = selection_bytes(plan, rows) if plan.code else 0
        return (
            selection
            + 6 * rows * fields
            + 5
            + 16 * PAIR_WORDS * _partials(rows)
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
        var owners = Dict[String, NativeColumnAny]()
        var selected = Optional[SelectionFlags]()
        try:
            var mask = Optional[DeviceBuffer[DType.uint32]]()
            if plan.code:
                selected = expand_selection(
                    scope, frame, plan, start, rows, flags, times
                )
                mask = selected.value().flags.copy()
            var begin = Int(perf_counter_ns())
            for name in self.pair:
                if name not in owners:
                    owners[name] = NativeColumnAny(
                        upload_native[DType.int32](
                            scope, frame.column(name).slice(start, rows)
                        )
                    )
            times.upload_ns += Int(perf_counter_ns()) - begin
            begin = Int(perf_counter_ns())
            # The supplied mask already covers the full predicate.
            accumulate_pair(
                scope, owners, frame.lazy(), self.pair, mask, self.totals
            )
            times.kernel_ns += Int(perf_counter_ns()) - begin
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (selected^, owners^)
            raise error^
        _ = (selected^, owners^)


def execute_pair_select(
    region: LazyFrame, plan: PairSelect, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    var started = Int(perf_counter_ns())
    var times = HandoffTimings()
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var frame = row_scan_frame(plan.prefix, 0)
    ref root = region._plan._nodes[len(region._plan._nodes) - 1]
    if plan.window:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var sink = _PairSink(
            plan.inputs.copy(), List[Int128](length=PAIR_WORDS, fill=0)
        )
        if frame.height():
            selected_windows(scope, frame, plan.window.value(), sink, times)
        var finish = Int(perf_counter_ns())
        var answer = finish_pair(sink.totals, root.exprs)
        times.finish_ns += Int(perf_counter_ns()) - finish
        if scope.initialized():
            scope.mark_success()
        return (answer^, times^)
    _ = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var owners = Dict[String, NativeColumnAny]()
    for name in plan.inputs:
        if name not in owners:
            owners[name] = NativeColumnAny(
                _place[DType.int32](scope, frame.column(name), zero_copy)
            )
    times.upload_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var result = resident_pairs(scope, owners, plan.prefix, root.exprs)
    times.kernel_ns = Int(perf_counter_ns()) - started
    scope.mark_success()
    _ = (owners^, frame^)
    return (result^, times^)
