"""Bounded unpivot using Metal index expansion and shared value arrays."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame, Series, StringColumn
from dataframe.planning.model import SCAN_FRAME, UNPIVOT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .cross_join import (
    MAX_CROSS_OUTPUT_BYTES,
    MAX_CROSS_ROWS,
    _gather_i32,
    _i32_storage_supported,
)
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct UnpivotPlan(Copyable, Movable):
    var index: List[String]
    var measures: List[String]
    var variable: String
    var value: String


def plan_unpivot(region: LazyFrame) raises -> Optional[UnpivotPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[1]
    if root.kind != UNPIVOT or root.left != 0 or root.right >= 0:
        return None
    ref index = root.unpivot_index()
    ref output = root.unpivot_output_names()
    if not index or len(index) > 32 or len(output) != 2:
        return None
    var frame = row_scan_frame(region, 0)
    var on: List[String]
    try:
        on = frame._unpivot_on(
            root.unpivot_columns(), index, output[0], output[1]
        )
    except:
        return None
    if len(on) > 256 or frame.height() > MAX_CROSS_ROWS // len(on):
        return None
    # Only the expanded index payloads are copied. The variable labels
    # remain constant runs and the value column retains its source chunks.
    if frame.height() * len(on) * len(index) * 5 > MAX_CROSS_OUTPUT_BYTES:
        return None
    for name in index:
        var source = frame.column(name)
        if (
            source.dtype() != DataType.INT32
            or source.n_chunks() > 1
            or not _i32_storage_supported(source)
        ):
            return None
    var first = frame.column(on[0])
    if first.dtype() not in [
        DataType.INT32,
        DataType.INT64,
        DataType.FLOAT32,
        DataType.FLOAT64,
    ]:
        return None
    for name in on:
        var source = frame.column(name)
        if source.n_chunks() > 1 or name.byte_length() > 4096:
            return None
        try:
            first._check_metadata(source)
        except:
            return None
    return UnpivotPlan(index.copy(), on^, output[0].copy(), output[1].copy())


def execute_unpivot(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Index expansion requires Metal")
    else:
        var offered = plan_unpivot(region)
        if not offered:
            raise Error(
                "Metal unpivot needs Int32 index columns and compatible numeric measures"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var columns = List[Series]()
        for name in plan.index:
            var source = frame.column(name)
            var repeated = _gather_i32(
                scope,
                source,
                len(plan.measures),
                frame.height(),
                False,
                name,
                times,
                zero_copy,
            )
            repeated._field_metadata = source._field_metadata.copy()
            columns.append(repeated^)
        started = Int(perf_counter_ns())
        var labels = List[Series]()
        var values = List[Series]()
        for name in plan.measures:
            labels.append(
                Series(
                    plan.variable,
                    StringColumn._repeated(
                        name.as_bytes(), frame.height(), True
                    ),
                )
            )
            values.append(frame.column(name).rename(plan.value))
        columns.append(Series._from_chunks(labels))
        columns.append(Series._from_chunks(values))
        var result = DataFrame(columns^)
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
