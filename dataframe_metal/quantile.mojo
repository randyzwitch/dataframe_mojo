"""Exact ungrouped quantiles from one or two sorted Metal row tickets."""

from std.math import floor, ceil, isfinite
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, Column, Series, LazyFrame, Expr
from dataframe.expr import COL, MEDIAN, QUANTILE, CAST
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.aggregation.reducer import quantile_of, quantile_output
from .general_sort_plan import (
    GeneralSort,
    SortField,
    sort_key_span_supported,
    SORT_DTYPES,
)
from .general_sort_reduce import _sorted_rows
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct QuantilePlan(Copyable, Movable):
    var name: String
    var output: String
    var dtype: DataType
    var q: Float64
    var method: String


def plan_quantile(region: LazyFrame) raises -> Optional[List[QuantilePlan]]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.kind != SELECT
        or root.left != 0
        or not root.exprs
    ):
        return None
    if len(root.exprs[0]._nodes) not in [2, 3] or root.exprs[0]._nodes[
        1
    ].op not in [MEDIAN, QUANTILE]:
        return None
    var frame = row_scan_frame(region, 0)
    var outputs = List[String]()
    var plans = List[QuantilePlan]()
    for expr in root.exprs:
        if expr._name in outputs:
            return None
        var accepted = _column(frame, expr)
        if not accepted:
            return None
        plans.append(accepted.take())
        outputs.append(expr._name.copy())
    return plans^


def _column(frame: DataFrame, expr: Expr) raises -> Optional[QuantilePlan]:
    if len(expr._nodes) not in [2, 3] or expr._nodes[0].op != COL:
        return None
    ref op = expr._nodes[1]
    if (
        op.op not in [MEDIAN, QUANTILE]
        or op.left != 0
        or not isfinite(op.floating)
        or op.floating < 0
        or op.floating > 1
        or op.text not in ["linear", "midpoint", "nearest", "lower", "higher"]
    ):
        return None
    ref name = expr._nodes[0].text
    if frame.height() > Int(Int32.max) or name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    # LazyFrame.median and quantile restore Float32 explicitly.
    if len(expr._nodes) == 3:
        ref final = expr._nodes[2]
        if (
            final.op != CAST
            or final.left != 1
            or dtype != DataType.FLOAT32
            or final.text != dtype.name()
        ):
            return None
    comptime for i in range(len(SORT_DTYPES)):
        comptime D = SORT_DTYPES[i]
        if dtype == DataType.of(D):
            for chunk in source.chunks():
                if not sort_key_span_supported[D](chunk):
                    return None
            return QuantilePlan(
                name.copy(),
                expr._name.copy(),
                dtype,
                op.floating,
                op.text.copy(),
            )
    return None


def quantile_key(plans: List[QuantilePlan]) -> String:
    if len(plans) == 1:
        return _single_key(plans[0])
    var key = String("quantile_bundle:v1")
    for plan in plans:
        key += ":" + _single_key(plan)
    return key^


def _single_key(plan: QuantilePlan) -> String:
    return (
        "quantile_sort:v1:"
        + plan.dtype.name()
        + ":"
        + plan.method
        + ":"
        + String(plan.q)
    )


def execute_quantile(
    region: LazyFrame, plans: List[QuantilePlan], zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var frame = row_scan_frame(region, 0)
    var times = HandoffTimings()
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var outputs = List[Series](capacity=len(plans))
    for plan in plans:
        outputs.append(_select_quantile(frame, plan, scope, zero_copy, times))
    var result = DataFrame(outputs^)
    if scope.initialized():
        scope.mark_success()
    return (result^, times^)


def _select_quantile(
    frame: DataFrame,
    plan: QuantilePlan,
    scope: Scope,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var source = frame.column(plan.name)
    var n = len(source) - source.null_count()
    if not n:
        var dtype = (
            plan.dtype if plan.dtype
            in [DataType.FLOAT16, DataType.FLOAT32] else DataType.FLOAT64
        )
        return Series.full_null(plan.output, dtype, 1)
    var started = Int(perf_counter_ns())
    _ = scope.context()
    times.context_ns += Int(perf_counter_ns()) - started
    var position = plan.q * Float64(n - 1)
    var lo = Int(floor(position))
    var hi = min(Int(ceil(position)), n - 1)
    var fraction = position - Float64(lo)
    if plan.method == "nearest":
        lo = min(Int(floor(position + 0.5)), n - 1)
        hi = lo
    elif plan.method == "lower":
        hi = lo
    elif plan.method == "higher":
        lo = hi
    # Always rank nulls last. Select the shorter end of the order and
    # reverse the two returned tickets before interpolating, if needed.
    var descending = n - lo < hi + 1
    var start = n - 1 - hi if descending else lo
    var limit = n - lo if descending else hi + 1
    var wide = plan.dtype.bit_width() >= 64
    var field = SortField(
        plan.name.copy(), plan.dtype, descending, True, wide, 0
    )
    var sort = GeneralSort(
        [field^],
        1 + Int(wide) + Int(plan.dtype.bit_width() == 128),
        limit,
        True,
        False,
    )
    var ids = _sorted_rows[DType.uint64](
        scope, frame, sort, limit, zero_copy, times, first_rank=start
    )
    started = Int(perf_counter_ns())
    var pair = List[Float64]()
    for i in range(len(ids)):
        var row = Int(ids[len(ids) - 1 - i if descending else i])
        if row >= len(source):
            raise Error("Invalid Metal quantile row ticket")
        var one = source.slice(row, 1).cast(DataType.FLOAT64)
        if one.null_count():
            raise Error("Metal quantile selected a null")
        pair.append(one.float64().value(0))
    # Reuse CPU NaN, equal-infinity and interpolation rules on at most
    # two elements, keeping the original fraction of the complete sample.
    var answer = quantile_of(pair^, fraction, plan.method).value()
    var output = quantile_output(
        Series(plan.output, Column[Float64]([answer])), plan.dtype
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return output^
