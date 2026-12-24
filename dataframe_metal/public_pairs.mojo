"""Lazy Pearson correlation and covariance over a shared Int32 pair."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import NativeColumnAny
from .resident_pairs import paired_columns, resident_pairs
from .row_filter_plan import plan_row_filter, _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct PairSelect(Movable):
    var prefix: LazyFrame
    var inputs: List[String]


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
    if not frame.height() or frame.height() >= Int(Int32.max):
        return None
    if last > 1:
        var filter = plan_row_filter(prefix)
        if not filter:
            return None
        for name in filter.value().inputs:
            if name not in names:
                names.append(name.copy())
    for name in names:
        if name not in frame.columns():
            return None
        var source = frame.column(name)
        if source.dtype() != DataType.INT32:
            return None
        for part in source.chunks():
            if len(part) and not _physical_predicate_buffers(part):
                return None
    return PairSelect(prefix^, names^)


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
    _ = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var frame = row_scan_frame(plan.prefix, 0)
    var owners = Dict[String, NativeColumnAny]()
    for name in plan.inputs:
        if name not in owners:
            owners[name] = NativeColumnAny(
                _place[DType.int32](scope, frame.column(name), zero_copy)
            )
    times.upload_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    ref root = region._plan._nodes[len(region._plan._nodes) - 1]
    var result = resident_pairs(scope, owners, plan.prefix, root.exprs)
    times.kernel_ns = Int(perf_counter_ns()) - started
    scope.mark_success()
    _ = (owners^, frame^)
    return (result^, times^)
