"""Seeded host tickets for a Metal list child gather."""
from std.collections.string import atol
from dataframe import Column, DataFrame, DataType, LazyFrame, ListColumn, Series
from dataframe.expr import COL, LIST_SAMPLE
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.kernels.list_transforms import _View, _elements, _row_bits
from dataframe.kernels.sampling import sample_indices, sample_size
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .gather_values import _gather_series
from .row_selection_layout import row_scan_frame
from .row_filter_plan import _physical_predicate_buffers

comptime _LIMIT = 1_048_576


def plan_list_sample(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or nodes[1].right >= 0
        or len(nodes[1].exprs) != 1
    ):
        return False
    ref expr = nodes[1].exprs[0]
    if len(expr._nodes) != 2 or expr._nodes[0].op != COL:
        return False
    ref op = expr._nodes[1]
    if (
        op.op != LIST_SAMPLE
        or op.left != 0
        or op.right >= 0
        or not op.text.byte_length()
        or op.floating >= 0
    ):
        return False
    var frame = row_scan_frame(region, 0)
    if expr._nodes[0].text not in frame.columns():
        return False
    var source = frame.column(expr._nodes[0].text)
    if (
        source.is_chunked()
        or len(source) > _LIMIT
        or not source._data.isa[ListColumn]()
        or source.dtype().inner() != DataType.INT32
    ):
        return False
    ref lists = source._data[ListColumn]
    if lists._offsets.repeats() or lists._bits.repeats():
        return False
    var child = _elements(lists)
    if (
        len(child) > _LIMIT
        or child.is_chunked()
        or (len(child) and not _physical_predicate_buffers(child))
    ):
        return False
    var n = Int(op.integer) if op.integer >= 0 else 1
    return n <= _LIMIT // max(1, len(lists))


def execute_list_sample(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("List sampling requires Metal")
    else:
        if not plan_list_sample(region):
            raise Error("Unsupported Metal list sample")
        ref expr = region._plan._nodes[1].exprs[0]
        ref op = expr._nodes[1]
        var frame = row_scan_frame(region, 0)
        var source = frame.column(expr._nodes[0].text)
        ref lists = source._data[ListColumn]
        var view = _View(lists)
        var n: Optional[Int] = None
        if op.integer >= 0:
            n = Int(op.integer)
        var replace = (op.min_count & 1) != 0
        var shuffle = (op.min_count & 2) != 0
        var seed = atol(op.text)
        var offsets = List[Int64](length=len(lists) + 1, fill=0)
        var picks = List[Int32]()
        for i in range(len(lists)):
            if view.valid(i):
                var count = view.count(i)
                var size = sample_size(count, n, None, replace)
                for j in sample_indices(
                    count, size, replace, shuffle, Optional(seed + i)
                ):
                    picks.append(Int32(view.start(i) + j))
            offsets[i + 1] = Int64(len(picks))
        var child = _elements(lists)
        var times = HandoffTimings()
        var result = child.slice(0, 0)
        if picks:
            if region._plan._device_observation:
                region._plan._device_observation.value()[].provider = "metal"
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            _ = scope.context()
            var indices = Series("indices", Column[Int32](picks^))
            result = _gather_series(
                scope,
                child,
                indices,
                child.name(),
                times,
                zero_copy,
                True,
                False,
            )
            scope.mark_success()
        var output = ListColumn(offsets^, result^, _row_bits(lists))
        return (DataFrame([Series(expr._name.copy(), output^)]), times^)
