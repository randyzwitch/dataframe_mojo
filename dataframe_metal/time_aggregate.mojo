"""Lower ungrouped trailing and tumbling frame windows to bounded Metal projections."""
from dataframe import Column, DataType, DataFrame, LazyFrame, Series, Expr, col
from dataframe.expr import (
    COL,
    SUM,
    MIN,
    MAX,
    ARG_MIN,
    ARG_MAX,
    MEAN,
    ANY,
    ALL,
    COUNT,
    NULL_COUNT,
    LEN,
)
from dataframe.planning.model import (
    SCAN_FRAME,
    ROLLING,
    SELECT,
    GROUP_BY_DYNAMIC,
)
from dataframe.expr import STRUCT_PACK, ROLLING_AGG, split_names, decode_nodes
from dataframe.planning.properties import _same_expr
from dataframe.kernels.temporal import Truncation
from dataframe.time.windows import negate_period, shift_time, truncate_time
from dataframe.time.temporal import parse_interval, zone_of
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .rolling_by import execute_rolling_by
from .dynamic_ranges import (
    DynamicRanges,
    range_integer,
    plan_dynamic_ranges,
    plan_rolling_ranges,
    execute_dynamic_ranges,
)
from .rolling_by_plan import plan_rolling_by
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct TimeAggregate(Copyable, Movable):
    var index: String
    var queries: List[LazyFrame]
    var key: String
    var include_index: Bool
    var buckets: Optional[Series]
    var representatives: List[Int]
    var groups: List[LazyFrame]
    var ranges: Optional[DynamicRanges]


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
    # Accept only the complete public lowering of a direct window.
    # This excludes window expressions with a computed index or extra fields.
    var settings = split_names(tree[3].text2)
    if len(settings) != 3:
        return None
    var body = decode_nodes(tree[3].text)
    if (
        len(body) != 2
        or body[0].op != COL
        or body[1].op
        not in [
            SUM,
            MIN,
            MAX,
            ARG_MIN,
            ARG_MAX,
            MEAN,
            ANY,
            ALL,
            COUNT,
            NULL_COUNT,
            LEN,
        ]
    ):
        return None
    var reduction = Expr(body^, expr._name.copy())
    var expected = reduction.rolling(
        tree[0].text, settings[0], offset=settings[1], closed=settings[2]
    )
    if not _same_expr(expr, expected):
        return None
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var frame = prefix.rolling(
        tree[0].text, settings[0], offset=settings[1], closed=settings[2]
    ).agg(reduction)
    var planned = _plan_frame_aggregate(frame)
    if not planned:
        return None
    var result = planned.take()
    var key = String("projection:") + result.key
    result.key = key^
    if result.ranges:
        # Expr.rolling requires sorted input. Its frame counterpart
        # accepts an unsorted clock and restores source order.
        if result.ranges.value().order:
            return None
        result.queries.append(frame^)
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
    if (
        nodes[1].kind in [ROLLING, GROUP_BY_DYNAMIC]
        and len(nodes[1].window_columns()) == 2
    ):
        return _partition_time(region)
    return _plan_frame_aggregate(region)


def _partition_time(region: LazyFrame) raises -> Optional[TimeAggregate]:
    ref root = region._plan._nodes[1]
    ref name = root.window_columns()[1]
    ref index = root.window_columns()[0]
    var frame = row_scan_frame(region, 0)
    if (
        name == index
        or name not in frame.columns()
        or index not in frame.columns()
    ):
        return None
    var keys = frame.column(name)
    if (
        keys.dtype() != DataType.INT32
        or keys.is_chunked()
        or len(keys) > 65536
        or (len(keys) and keys.null_count())
        or not root.exprs
        or len(root.exprs) > 16
    ):
        return None
    var sources: List[String] = [index.copy()]
    for expr in root.exprs:
        if (
            len(expr._nodes) != 2
            or expr._nodes[0].op != COL
            or expr._name == name
        ):
            return None
        ref source = expr._nodes[0].text
        if source in [name, index] or source not in frame.columns():
            return None
        var values = frame.column(source)
        if values.is_chunked() or (
            values.dtype() != DataType.BOOL
            and not range_integer(values.dtype())
            and not (
                (
                    expr._nodes[1].op in [MIN, MAX, ARG_MIN, ARG_MAX]
                    and values.dtype().is_temporal()
                )
                or (
                    expr._nodes[1].op in [COUNT, NULL_COUNT, LEN]
                    and (
                        values.dtype().is_numeric()
                        or values.dtype().is_temporal()
                    )
                )
            )
        ):
            return None
        if source not in sources:
            sources.append(source.copy())
    var clock = frame.column(index)
    if clock.is_chunked() or not (
        clock.dtype().is_date() or clock.dtype().is_datetime()
    ):
        return None
    # Stable first occurrence order, with bounded host partition storage.
    var distinct = List[Int32]()
    var rows = List[List[Int]]()
    ref codes = keys._data[Column[Int32]]
    for row in range(len(keys)):
        var code = codes._get(row)
        var slot = 0
        while slot < len(distinct) and distinct[slot] != code:
            slot += 1
        if slot == len(distinct):
            if slot == 8:
                return None
            distinct.append(code)
            rows.append(List[Int]())
        rows[slot].append(row)
    # The placement pass first offers a zero-row schema. Validate its
    # aggregate and clock through the same unpartitioned planner.
    if not rows:
        rows.append(List[Int]())
    var groups = List[LazyFrame]()
    var signature = String("partitioned_time:v1")
    for ids in rows:
        var columns = List[Series]()
        for source in sources:
            if not ids:
                columns.append(frame.column(source))
            else:
                columns.append(frame.column(source).take(ids))
        var query = region.copy()
        _ = query._plan._nodes[1].names.pop()
        query._plan._frames.replace(
            region._plan._nodes[0].source_slot(), DataFrame(columns^)
        )
        var offer = _plan_frame_aggregate(query)
        if not offer:
            return None
        signature += ":" + offer.value().key
        groups.append(query^)
    return TimeAggregate(
        name.copy(),
        List[LazyFrame](),
        signature^,
        True,
        Optional[Series](),
        List[Int](),
        groups^,
        None,
    )


def _calendar_peers(
    time: Series, period: String, mut representatives: List[Int]
) raises -> Optional[Tuple[Series, Series]]:
    """Return actual left labels and a dense Date clock for peer reduction.

    Align each boundary to the original start as the CPU sink does. The
    next boundary must coincide with the end of this window. A local
    time adjustment could otherwise introduce a gap or double-count rows.
    """
    var parts = parse_interval(period)
    var elapsed = parts[2] > 0
    if elapsed:
        if parts[0] or parts[1]:
            return None
    elif (parts[0] > 0) == (parts[1] > 0):
        return None
    var stride = max(parts[0], parts[1])
    var unit = String("mo") if parts[0] else String("d")
    var dtype = time.dtype()
    var zone = zone_of(dtype)
    var labels = List[Int64](capacity=len(time))
    var peers = List[Int64](capacity=len(time))
    if len(time):
        ref clock = time._data[Column[Int64]]
        var first = clock._get(0)
        var last = clock._get(len(time) - 1)
        var margin = (
            Int64(0) if dtype.is_date() else dtype.per_second() * 172800
        )
        if first <= Int64.min + margin or last >= Int64.max - margin:
            return None
        for i in range(1, len(time)):
            if clock._get(i) < clock._get(i - 1):
                return None
        var step = Int64(0)
        if elapsed:
            var grid = Truncation(dtype, period)
            step = grid.step
            # Protect the initial local truncation, UTC label distance
            # and the CPU's exclusive upper boundary at the last row.
            if (
                step <= 0
                or Int128(first)
                <= Int128(Int64.min)
                + Int128(margin)
                + Int128(grid.origin)
                + Int128(step)
                or last > Int64.max - step
            ):
                return None
        var origin = truncate_time(first, dtype, period, zone)
        if origin > first:
            return None
        if elapsed and Int128(last) - Int128(origin) > Int128(Int64.max):
            return None
        var start = origin
        var row = 0
        var k = Int64(0)
        while row < len(time):
            var end: Int64
            if elapsed:
                # Only the first boundary is aligned to local time.
                # Jump directly to the occupied window, even across
                # years of empty subsecond intervals.
                var tick = clock._get(row)
                start = tick - (tick - origin) % step
                end = start + step
            else:
                # Bound work on sparse data as well as the number of rows.
                if k >= 65536:
                    return None
                k += 1
                if stride > Int64.max // k:
                    return None
                end = shift_time(start, dtype, period, zone)
                var following = shift_time(
                    origin, dtype, String(k * stride) + unit, zone
                )
                if end != following or end <= start:
                    return None
            if clock._get(row) < end:
                representatives.append(row)
                while row < len(time) and clock._get(row) < end:
                    labels.append(start)
                    peers.append(Int64(len(representatives)))
                    row += 1
            start = end
    return (
        Series(time.name(), Column[Int64](labels^)).with_dtype(dtype),
        Series(time.name(), Column[Int64](peers^)).with_dtype(DataType.DATE),
    )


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
        root.kind not in [ROLLING, GROUP_BY_DYNAMIC]
        or root.left != 0
        or root.right >= 0
        or len(root.window_columns()) != 1
        or len(root.window_settings()) != 5
        or not root.exprs
        or len(root.exprs) > 16
        or root.window_batch_size() < 1
    ):
        return None
    if root.kind == ROLLING:
        var direct = _plan_direct_time(region)
        if direct and region._plan.device_memory_limit() < 0:
            return direct^
        var input = row_scan_frame(region, 0)
        ref name = root.window_columns()[0]
        if name in input.columns():
            try:
                var ranges = plan_rolling_ranges(
                    region, input, input.column(name)
                )
                if ranges:
                    var signature = ranges.value().key.copy()
                    return TimeAggregate(
                        name.copy(),
                        List[LazyFrame](),
                        signature^,
                        True,
                        None,
                        List[Int](),
                        List[LazyFrame](),
                        ranges^,
                    )
            except:
                return direct^
        return direct^
    return _plan_direct_time(region)


def _plan_direct_time(region: LazyFrame) raises -> Optional[TimeAggregate]:
    ref nodes = region._plan._nodes
    ref root = nodes[1]
    ref index = root.window_columns()[0]
    var period = root.window_period().copy()
    var closed = root.window_closed().copy()
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var accepted = List[LazyFrame]()
    var names: List[String] = [index.copy()]
    var key = String("rolling_frame:v1:") + period + ":" + closed
    var buckets = Optional[Series]()
    var peers = Optional[Series]()
    var representatives = List[Int]()
    var frame = row_scan_frame(region, 0)
    if root.kind == GROUP_BY_DYNAMIC:
        if index not in frame.columns():
            return None
        var time = frame.column(index)
        var dtype = time.dtype()
        if (
            not (dtype.is_date() or dtype.is_datetime())
            or time.is_chunked()
            or len(time) > 65536
            or (len(time) and time.null_count() != 0)
        ):
            return None
        # Packed Bool and wide values use the actual time bounds even
        # for a tumbling grid. The peer projection expects Int32 measures.
        var range_measure = False
        for expr in root.exprs:
            if len(expr._nodes) == 2 and expr._nodes[0].op == COL:
                ref field = expr._nodes[0].text
                if field in frame.columns():
                    var kind = frame.column(field).dtype()
                    var op = expr._nodes[1].op
                    if (
                        kind == DataType.BOOL
                        or (range_integer(kind) and kind != DataType.INT32)
                        or op in [ARG_MIN, ARG_MAX, COUNT, NULL_COUNT, LEN]
                        or (op in [MIN, MAX] and kind.is_temporal())
                    ):
                        range_measure = True
                        break
        var needs_ranges = (
            range_measure
            or root.window_every() != period
            or root.window_offset() != "0d"
            or root.window_label() != "left"
            or closed != "left"
        )
        if (
            needs_ranges
            or len(time) > 4096
            or region._plan.device_memory_limit() >= 0
        ):
            try:
                var ranges = plan_dynamic_ranges(region, frame, time)
                if ranges:
                    var range_key = ranges.value().key.copy()
                    return TimeAggregate(
                        index.copy(),
                        accepted^,
                        range_key^,
                        True,
                        None,
                        representatives^,
                        List[LazyFrame](),
                        ranges^,
                    )
            except:
                if needs_ranges:
                    return None
            if needs_ranges:
                return None
        var grid = Truncation(dtype, period)
        if grid.months != 0 or Bool(dtype.time_zone()):
            var calendar = Optional[Tuple[Series, Series]]()
            try:
                calendar = _calendar_peers(time, period, representatives)
            except:
                return None
            if not calendar:
                return None
            var labels, codes = calendar.take()
            buckets = labels^
            peers = codes^
            key = String("dynamic_calendar:v1:") + dtype.name() + ":" + period
            # Every label has a distinct consecutive synthetic day. A
            # right-closed one-day reduction consumes only equal peers.
            period = "1d"
        else:
            if grid.step <= 0:
                return None
            var physical = time.with_dtype(DataType.INT64)
            ref clock = physical._data[Column[Int64]]
            var labels = List[Int64](capacity=len(time))
            for row in range(len(time)):
                var tick = clock._get(row)
                if row and tick < clock._get(row - 1):
                    return None
                if Int128(tick) < Int128(Int64.min) + Int128(
                    grid.step
                ) * 2 + Int128(grid.origin) or Int128(tick) > Int128(
                    Int64.max
                ) - Int128(
                    grid.step
                ):
                    return None
                var label = grid.apply(tick)
                if not row or label != labels[row - 1]:
                    representatives.append(row)
                labels.append(label)
            # Equal labels are peers. The right-closed trailing span at each
            # label excludes the previous bucket and includes every peer.
            buckets = Series(index, Column[Int64](labels^)).with_dtype(dtype)
            key = String("dynamic_frame:v1:") + period
        closed = "right"
    elif (
        root.window_offset() != negate_period(period)
        or root.window_label() != "datapoint"
    ):
        return None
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
        if buckets:
            ref source = expr._nodes[0].text
            if source == index or source not in frame.columns():
                return None
            prefix._plan._frames.replace(
                nodes[0].source_slot(),
                DataFrame(
                    [
                        peers.value()
                        .copy() if peers else buckets.value()
                        .copy(),
                        frame.column(source),
                    ]
                ),
            )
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
    return TimeAggregate(
        index.copy(),
        accepted^,
        key^,
        True,
        buckets^,
        representatives^,
        List[LazyFrame](),
        None,
    )


def execute_time_aggregate(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    var offered = plan_time_aggregate(region)
    if not offered:
        raise Error(
            "Metal requires supported rolling or dynamic time windows and direct aggregates"
        )
    var plan = offered.take()
    var times = HandoffTimings()
    var frame = row_scan_frame(region, 0)
    var columns = List[Series]()
    if plan.groups:
        var chunks = List[List[Series]]()
        ref root = region._plan._nodes[1]
        for _ in range(len(root.exprs) + 2):
            chunks.append(List[Series]())
        var seen = List[Int32]()
        var keys = frame.column(plan.index)
        if not len(keys):
            ref query = plan.groups[0]
            var child = _plan_frame_aggregate(query)
            var part, elapsed = _execute_frame_time(
                query, child.take(), zero_copy
            )
            columns.append(keys^)
            for value in part._columns:
                columns.append(value.copy())
            return (DataFrame(columns^), elapsed^)
        ref codes = keys._data[Column[Int32]]
        for row in range(len(keys)):
            var code = codes._get(row)
            if code in seen:
                continue
            ref query = plan.groups[len(seen)]
            var child = _plan_frame_aggregate(query)
            var part, elapsed = _execute_frame_time(
                query, child.take(), zero_copy
            )
            seen.append(code)
            chunks[0].append(
                Series(
                    plan.index,
                    Column[Int32](List[Int32](length=part.height(), fill=code)),
                )
            )
            for c in range(len(part._columns)):
                chunks[c + 1].append(part._columns[c].copy())
            times.context_ns += elapsed.context_ns
            times.upload_ns += elapsed.upload_ns
            times.kernel_ns += elapsed.kernel_ns
            times.finish_ns += elapsed.finish_ns
        for batch in chunks:
            columns.append(Series._from_chunks(batch).rechunk())
        return (DataFrame(columns^), times^)
    return _execute_frame_time(region, plan^, zero_copy)


def _execute_frame_time(
    region: LazyFrame, var plan: TimeAggregate, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    if plan.ranges:
        if not plan.include_index:
            var projected, elapsed = execute_dynamic_ranges(
                plan.queries[0], plan.ranges.value(), zero_copy
            )
            return (DataFrame([projected._columns[1].copy()]), elapsed^)
        return execute_dynamic_ranges(region, plan.ranges.value(), zero_copy)
    var times = HandoffTimings()
    var frame = row_scan_frame(region, 0)
    var columns = List[Series]()
    if plan.include_index:
        columns.append(frame.column(plan.index))
    if plan.buckets:
        columns[0] = plan.buckets.value().take(plan.representatives)
    for query in plan.queries:
        var output, elapsed = execute_rolling_by(query, zero_copy)
        if plan.buckets:
            columns.append(output._columns[0].take(plan.representatives))
        else:
            columns.append(output._columns[0].copy())
        times.context_ns += elapsed.context_ns
        times.upload_ns += elapsed.upload_ns
        times.kernel_ns += elapsed.kernel_ns
        times.finish_ns += elapsed.finish_ns
    return (DataFrame(columns^), times^)
