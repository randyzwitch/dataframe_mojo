"""A stable, bounded single-key selection over an in-memory scan."""

from dataframe import DataFrame, DataType, LazyFrame
from dataframe.planning.model import FILTER, SCAN_FRAME, SORT
from .row_filter_plan import (
    RowFilterPlan,
    plan_row_filter,
    row_filter_key,
    _sample_density,
)
from .general_sort_plan import sort_key_span_supported
from .row_selection_layout import gather_layout, gather_supported

comptime MAX_TOPK = 1024


@fieldwise_init
struct TopKPlan(Copyable, Movable):
    var key: String
    var dtype: DataType
    var limit: Int
    var descending: Bool
    var nulls_last: Bool
    var maintain_order: Bool
    var selection: Optional[RowFilterPlan]


def topk_frame(region: LazyFrame) raises -> DataFrame:
    ref scan = region._plan._nodes[0]
    ref frame = region._plan._frames[scan.source_slot()]
    if scan.scan_projection():
        return frame.select(scan.scan_projection())
    return frame.copy()


def plan_topk(region: LazyFrame) raises -> Optional[TopKPlan]:
    var terminal = len(region._plan._nodes) - 1
    if terminal < 1:
        return None
    ref scan = region._plan._nodes[0]
    ref sort = region._plan._nodes[terminal]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or sort.kind != SORT
        or sort.left != terminal - 1
        or len(sort.sort_keys()) != 1
        or len(sort.sort_options()) != 2
        or sort.sort_limit() < 1
        or sort.sort_limit() > MAX_TOPK
    ):
        return None
    var frame = topk_frame(region)
    ref key = sort.sort_keys()[0]
    if (
        frame.height() >= Int(Int32.max)
        or key not in frame.columns()
        or not gather_supported(frame, frame.columns())
    ):
        return None
    var dtype = frame.column(key).dtype()
    if dtype not in [DataType.INT32, DataType.INT64, DataType.FLOAT32]:
        return None
    for chunk in frame.column(key).chunks():
        if dtype == DataType.INT32:
            if not sort_key_span_supported[DType.int32](chunk):
                return None
        elif dtype == DataType.FLOAT32:
            if not sort_key_span_supported[DType.float32](chunk):
                return None
        elif not sort_key_span_supported[DType.int64](chunk):
            return None
    var selection = Optional[RowFilterPlan]()
    if terminal > 1:
        # A selection must preserve every source field, including the sort key.
        if region._plan._nodes[terminal - 1].kind != FILTER:
            return None
        var prefix = region.copy()
        _ = prefix._plan._nodes.pop()
        selection = plan_row_filter(prefix)
        if not selection:
            return None
    return TopKPlan(
        key.copy(),
        dtype,
        sort.sort_limit(),
        sort.sort_descending(0),
        sort.sort_nulls_last(0),
        sort.maintain_order,
        selection^,
    )


def topk_key(region: LazyFrame, plan: TopKPlan) raises -> String:
    var frame = topk_frame(region)
    return (
        "stable_topk:v2:key="
        + String(frame._index(plan.key))
        + ":"
        + plan.dtype.name()
        + ":k="
        + String(plan.limit)
        + ":desc="
        + String(Int(plan.descending))
        + ":nulls_last="
        + String(Int(plan.nulls_last))
        + ":maintain_order="
        + String(Int(plan.maintain_order))
        + (
            ":mask="
            + row_filter_key(
                plan.selection.value()
            ) if plan.selection else String()
        )
    )


def topk_layout_keys(
    region: LazyFrame, plan: TopKPlan
) raises -> Tuple[String, String]:
    var frame = topk_frame(region)
    var layout = gather_layout(frame, frame.columns())
    if not layout[0] or not layout[1]:
        return (String(), String())
    var prefix = topk_key(region, plan)
    if plan.selection:
        prefix += _sample_density(region, frame, plan.selection.value())
    return (
        prefix + ":ranked_gather:" + layout[0],
        prefix + ":ranked_gather:" + layout[1],
    )
