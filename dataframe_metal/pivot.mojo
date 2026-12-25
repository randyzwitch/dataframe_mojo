"""Resolve first-cell positions in encounter order and gather on Metal."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.planning.model import SCAN_FRAME, PIVOT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .gather_values import _gather_series
from .row_selection_layout import row_scan_frame
from .row_filter_plan import _physical_predicate_buffers


def plan_pivot(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return False
    ref root = nodes[1]
    if root.kind != PIVOT or root.left != 0 or root.right >= 0:
        return False
    if (
        root.pivot_index_count() != 1
        or len(root.names) != 3
        or root.text != "first"
        or root.pivot_found()
        or root.pivot_cells()
        or not root.right_keys
        or len(root.right_keys) > 32
    ):
        return False
    var frame = row_scan_frame(region, 0)
    if frame.height() > 262144:
        return False
    for name in root.names:
        if name not in frame.columns():
            return False
        var source = frame.column(name)
        if source.dtype() != DataType.INT32 or source.n_chunks() > 1:
            return False
        if len(source) and not _physical_predicate_buffers(source):
            return False
    var seen = Dict[String, Bool]()
    seen[root.names[0]] = True
    for label in root.right_keys:
        if label in seen:
            return False
        seen[label] = True
    return True


def execute_pivot(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Pivot requires Metal")
    else:
        if not plan_pivot(region):
            raise Error("Unsupported Metal pivot")
        ref root = region._plan._nodes[1]
        var frame = row_scan_frame(region, 0)
        var keys = frame.column(root.names[0])
        var labels = frame.column(root.names[1])
        var values = frame.column(root.names[2])
        var columns = List[Series]()
        var times = HandoffTimings()
        if not frame.height():
            columns.append(keys^)
            for name in root.right_keys:
                columns.append(values.rename(name))
            return (DataFrame(columns^), times^)
        var tickets = Dict[String, Int]()
        for i in range(len(root.right_keys)):
            tickets[root.right_keys[i]] = i
        var groups = Dict[String, Int]()
        var first = List[Int32]()
        var width = len(root.right_keys)
        var cells = List[Int32]()
        for row in range(frame.height()):
            var key = String(keys.get(row))
            if key not in groups:
                groups[key] = len(first)
                first.append(Int32(row))
                for _ in range(width):
                    cells.append(-1)
            var label = String(labels.get(row))
            if label == root.names[0]:
                raise Error("pivot column name collides: " + label)
            if label in tickets:
                var slot = groups[key] * width + tickets[label]
                # A null first value occupies its cell too.
                if cells[slot] < 0:
                    cells[slot] = Int32(row)
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var rows = len(first)
        columns.append(
            _gather_series(
                scope,
                keys,
                Series("rows", Column[Int32](first^)),
                root.names[0],
                times,
                zero_copy,
                False,
                False,
            )
        )
        for i in range(width):
            var picks = List[Int32]()
            var valid = List[Bool]()
            for group in range(rows):
                var pick = cells[group * width + i]
                valid.append(pick >= 0)
                picks.append(max(Int32(0), pick))
            columns.append(
                _gather_series(
                    scope,
                    values,
                    Series("rows", Column[Int32](picks^, valid)),
                    root.right_keys[i],
                    times,
                    zero_copy,
                    False,
                    False,
                )
            )
        scope.mark_success()
        return (DataFrame(columns^), times^)
