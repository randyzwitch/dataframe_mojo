"""Lower ungrouped trailing frame windows to bounded Metal projections."""
from dataframe import DataFrame, LazyFrame, Series, Expr, col
from dataframe.expr import COL, SUM, MIN, MAX, MEAN
from dataframe.planning.model import SCAN_FRAME, ROLLING, SELECT
from dataframe.expr import STRUCT_PACK, ROLLING_AGG, split_names, decode_nodes
from dataframe.planning.properties import _same_expr
from dataframe.time.windows import negate_period
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .rolling_by import execute_rolling_by
from .rolling_by_plan import plan_rolling_by
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct TimeAggregate(Copyable, Movable):
    var index: String
    var queries: List[LazyFrame]
    var key: String
    var include_index: Bool


def _rolling_projection(region: LazyFrame) raises -> Optional[TimeAggregate]:
    ref root = region._plan._nodes[1]
    if root.left != 0 or root.right >= 0 or len(root.exprs) != 1:
        return None
    ref expr = root.exprs[0]
    ref tree = expr._nodes
    if (
        len(tree) != 4
        or tree[0].op != COL
        or tree[1].op != COL
        or tree[2].op != STRUCT_PACK
        or tree[3].op != ROLLING_AGG
    ):
        return None
    # Accept only the complete public lowering of a direct trailing window.
    # This excludes window expressions with a computed index or extra fields.
    var settings = split_names(tree[3].text2)
    if len(settings) != 3 or settings[1] != negate_period(settings[0]):
        return None
    var body = decode_nodes(tree[3].text)
    if (
        len(body) != 2
        or body[0].op != COL
        or body[1].op not in [SUM, MIN, MAX, MEAN]
    ):
        return None
    var reduction = Expr(body^, expr._name.copy())
    var expected = reduction.rolling(
        tree[0].text, settings[0], closed=settings[2]
    )
    if not _same_expr(expr, expected):
        return None
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var frame = prefix.rolling(
        tree[0].text, settings[0], closed=settings[2]
    ).agg(reduction)
    var planned = _plan_frame_aggregate(frame)
    if not planned:
        return None
    var result = planned.take()
    var key = String("projection:") + result.key
    result.key = key^
    result.include_index = False
    return result^


def plan_time_aggregate(region: LazyFrame) raises -> Optional[TimeAggregate]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    if nodes[1].kind == SELECT:
        return _rolling_projection(region)
    return _plan_frame_aggregate(region)


def _plan_frame_aggregate(region: LazyFrame) raises -> Optional[TimeAggregate]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[1]
    if (
        root.kind != ROLLING
        or root.left != 0
        or root.right >= 0
        or len(root.window_columns()) != 1
        or len(root.window_settings()) != 5
        or not root.exprs
        or len(root.exprs) > 16
        or root.window_batch_size() < 1
    ):
        return None
    ref index = root.window_columns()[0]
    ref period = root.window_period()
    ref closed = root.window_closed()
    if (
        root.window_offset() != negate_period(period)
        or root.window_label() != "datapoint"
    ):
        return None
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var accepted = List[LazyFrame]()
    var names: List[String] = [index.copy()]
    var key = String("rolling_frame:v1:") + period + ":" + closed
    for expr in root.exprs:
        if (
            len(expr._nodes) != 2
            or expr._nodes[0].op != COL
            or expr._name in names
        ):
            return None
        ref operation = expr._nodes[1]
        if operation.left != 0 or operation.right >= 0:
            return None
        var x = col(expr._nodes[0].text)
        var projection: Expr
        if operation.op == SUM and operation.min_count >= 0:
            projection = x.rolling_sum_by(
                index, period, closed=closed, min_samples=operation.min_count
            )
        elif operation.op == MIN:
            projection = x.rolling_min_by(index, period, closed=closed)
        elif operation.op == MAX:
            projection = x.rolling_max_by(index, period, closed=closed)
        elif operation.op == MEAN:
            projection = x.rolling_mean_by(index, period, closed=closed)
        else:
            return None
        var query = prefix.select(projection.alias(expr._name))
        var offer = plan_rolling_by(query)
        if not offer:
            return None
        key += (
            ":"
            + String(offer.value().op)
            + "/"
            + String(offer.value().min_samples)
        )
        names.append(expr._name.copy())
        accepted.append(query^)
    return TimeAggregate(index.copy(), accepted^, key^, True)


def execute_time_aggregate(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    var offered = plan_time_aggregate(region)
    if not offered:
        raise Error(
            "Metal requires sorted trailing timestamp windows and direct Int32 aggregates"
        )
    var plan = offered.take()
    var times = HandoffTimings()
    var frame = row_scan_frame(region, 0)
    var columns = List[Series]()
    if plan.include_index:
        columns.append(frame.column(plan.index))
    for query in plan.queries:
        var output, elapsed = execute_rolling_by(query, zero_copy)
        columns.append(output._columns[0].copy())
        times.context_ns += elapsed.context_ns
        times.upload_ns += elapsed.upload_ns
        times.kernel_ns += elapsed.kernel_ns
        times.finish_ns += elapsed.finish_ns
    return (DataFrame(columns^), times^)
