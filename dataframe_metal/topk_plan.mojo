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
# A run entry holds a single 64-bit comparison word and a separate null
# class in its ticket. Packed booleans and 128-bit keys require other layouts.
comptime TOPK_TYPES: Array[DType, 11] = [
    DType.int8,
    DType.int16,
    DType.int32,
    DType.int64,
    DType.uint8,
    DType.uint16,
    DType.uint32,
    DType.uint64,
    DType.float16,
    DType.float32,
    DType.float64,
]


def ranking_type(dtype: DataType) -> DataType:
    # Only temporal types inherit their storage order. Never rank a
    # categorical code or decimal coefficient as an ordinary integer.
    return dtype.physical() if dtype.is_temporal() else dtype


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
    var encoding = ranking_type(dtype)
    var supported = False
    comptime for i in range(len(TOPK_TYPES)):
        comptime D = TOPK_TYPES[i]
        if encoding == DataType.of(D):
            for chunk in frame.column(key).chunks():
                if not sort_key_span_supported[D](chunk):
                    return None
            supported = True
    if not supported:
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
