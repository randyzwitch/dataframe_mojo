"""Time-based floating sums and means with one shared Metal range tree."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, ROLLING_SUM_BY, ROLLING_MEAN_BY
from dataframe.lazy import SCAN_FRAME, SELECT, WITH_COLUMNS
from dataframe.time.windows import (
    closed_sides,
    negate_period,
    positive_period,
    rolling_bounds,
    sorted_range_bounds,
)
from dataframe.window import _narrow_sum, partitions
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .float_ranges import (
    FLOAT_RANGE_TYPES,
    MAX_FLOAT_RANGE_ROWS,
    floating_ranges,
)
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct FloatClock(Copyable, Movable):
    var source: String
    var index: String
    var period: String
    var closed: String
    var dtype: DataType


def plan_float_clock(region: LazyFrame) raises -> Optional[FloatClock]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind not in [SELECT, WITH_COLUMNS]
        or nodes[1].left != 0
    ):
        return None
    ref root = nodes[1]
    var matched = Optional[FloatClock]()
    var names = List[String]()
    for expr in root.exprs:
        ref tree = expr._nodes
        if (
            len(tree) != 3
            or tree[0].op != COL
            or tree[1].op != COL
            or expr._name in names
        ):
            return None
        ref op = tree[2]
        if (
            op.op not in [ROLLING_SUM_BY, ROLLING_MEAN_BY]
            or op.left != 0
            or op.right != 1
            or not (op.floating >= 0 and op.floating <= Float64(Int.max // 2))
        ):
            return None
        names.append(expr._name.copy())
        if matched:
            ref spec = matched.value()
            if (
                spec.source != tree[0].text
                or spec.index != tree[1].text
                or spec.period != op.text
                or spec.closed != op.text2
            ):
                return None
            continue
        var frame = row_scan_frame(region, 0)
        if (
            frame.height() > MAX_FLOAT_RANGE_ROWS
            or tree[0].text not in frame.columns()
            or tree[1].text not in frame.columns()
        ):
            return None
        var data = frame.column(tree[0].text)
        var native = False
        comptime for k in range(len(FLOAT_RANGE_TYPES)):
            comptime D = FLOAT_RANGE_TYPES[k]
            if data.dtype() == DataType.of(D):
                native = _native_input[D](data)
        if not native:
            return None
        var stamps = frame.column(tree[1].text)
        if (
            not (stamps.dtype().is_date() or stamps.dtype().is_datetime())
            or not _native_input[DType.int64](stamps)
            or stamps.null_count()
        ):
            return None
        positive_period(op.text)
        _ = closed_sides(op.text2)
        matched = FloatClock(
            tree[0].text.copy(),
            tree[1].text.copy(),
            op.text.copy(),
            op.text2.copy(),
            data.dtype(),
        )
    return matched^


def execute_float_clock(
    region: LazyFrame, plan: FloatClock
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal floating clock windows require an Apple target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        var clock = frame.column(plan.index).rechunk()
        var n = len(source)
        var begins = List[Int]()
        var ends = List[Int]()
        var inverse = List[Int]()
        if n:
            # Use the CPU calendar implementation, including local-time
            # transitions, stable ties and the slow path for shuffled rows.
            var direct = sorted_range_bounds(
                clock, [0, n], plan.period, plan.closed
            )
            if direct:
                var left, right = direct.take()
                begins = left^
                ends = right^
            else:
                var groups = partitions(n, List[Int]())
                var bounds = rolling_bounds(
                    clock,
                    groups,
                    plan.period,
                    negate_period(plan.period),
                    plan.closed,
                )
                ref order = groups[0]
                source = source.take(order)
                inverse = List[Int](unsafe_uninit_length=n)
                for i in range(n):
                    var row = order[i]
                    inverse[row] = i
                    begins.append(bounds[0][row])
                    ends.append(bounds[1][row])
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        times.upload_ns = Int(perf_counter_ns()) - started
        var totals = List[Float64]()
        var counts = List[Int]()
        if n:
            started = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            var sums, sizes = floating_ranges(
                source, begins, ends, scope, times
            )
            totals = sums^
            counts = sizes^
        started = Int(perf_counter_ns())
        ref root = region._plan._nodes[1]
        var columns = (
            frame._columns.copy() if root.kind
            == WITH_COLUMNS else List[Series]()
        )
        var names = frame.columns()
        for expr in root.exprs:
            ref op = expr._nodes[2]
            var mean = op.op == ROLLING_MEAN_BY
            var needed = Int(op.floating)
            var values = List[Float64](capacity=n)
            var valid = List[Bool](capacity=n)
            for row in range(n):
                var at = inverse[row] if inverse else row
                var count = counts[at]
                valid.append(count >= needed and (count > 0 or not mean))
                values.append(
                    totals[at] / Float64(count) if mean
                    and count > 0 else totals[at]
                )
            var column = Series(
                expr._name.copy(), Column[Float64](values^, valid)
            )
            if not mean and plan.dtype != DataType.FLOAT64:
                column = _narrow_sum(column, plan.dtype.sum_type()).rename(
                    expr._name.copy()
                )
            if root.kind == WITH_COLUMNS and expr._name in names:
                columns[names.index(expr._name)] = column^
            else:
                columns.append(column^)
        var result = DataFrame(columns^)
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
