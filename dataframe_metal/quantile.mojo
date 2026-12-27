"""Exact order statistics and approximate quantiles from Metal-sorted buffers."""

from dataframe.kernels.tdigest import TDigest, _BUFFER
from .accelerator.gpu.digest import sort_digest_buffers
from .accelerator.gpu.typed_storage import _NativeReservation
from std.math import floor, ceil, fma, isfinite
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, Column, Series, LazyFrame, Expr
from dataframe.expr import COL, MEDIAN, QUANTILE, APPROX_QUANTILE, CAST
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
    ].op not in [MEDIAN, QUANTILE, APPROX_QUANTILE]:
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
        op.op not in [MEDIAN, QUANTILE, APPROX_QUANTILE]
        or op.left != 0
        or not isfinite(op.floating)
        or op.floating < 0
        or op.floating > 1
        or op.op != APPROX_QUANTILE
        and op.text not in ["linear", "midpoint", "nearest", "lower", "higher"]
    ):
        return None
    ref name = expr._nodes[0].text
    if frame.height() > Int(Int32.max) or name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    if op.op == APPROX_QUANTILE:
        # Bound the working set to one default CPU collection batch.
        if (
            dtype != DataType.INT32
            or frame.height() > 65536
            or len(expr._nodes) != 2
        ):
            return None
        for chunk in source.chunks():
            if not sort_key_span_supported[DType.int32](chunk):
                return None
        return QuantilePlan(
            name.copy(), expr._name.copy(), dtype, op.floating, String("digest")
        )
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


def quantile_key(plans: List[QuantilePlan]) raises -> String:
    if len(plans) == 1:
        return _single_key(plans[0])
    var key = String("quantile_bundle:v2")
    var ids = Dict[String, Int]()
    for plan in plans:
        if plan.name not in ids:
            ids[plan.name] = len(ids)
        key += ":" + String(ids[plan.name]) + ":" + _single_key(plan)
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
    var groups = Dict[String, List[Int]]()
    for i in range(len(plans)):
        var key = (
            "digest:" if plans[i].method == "digest" else "exact:"
        ) + plans[i].name
        if key not in groups:
            groups[key] = List[Int]()
        groups[key].append(i)
    var by_name = Dict[String, Series]()
    for name in groups:
        _select_quantiles(
            frame, plans, groups[name], scope, zero_copy, times, by_name
        )
    var outputs = List[Series](capacity=len(plans))
    for plan in plans:
        outputs.append(by_name[plan.output].copy())
    var result = DataFrame(outputs^)
    if scope.initialized():
        scope.mark_success()
    return (result^, times^)


def _ranks(plan: QuantilePlan, n: Int) -> Tuple[Int, Int, Float64]:
    var position = plan.q * Float64(n - 1)
    var lo = Int(floor(position))
    var hi = min(Int(ceil(position)), n - 1)
    # The Apple CPU reducer contracts q * (n - 1) - lower. Splitting
    # selection from interpolation otherwise rounds the product first.
    # If the rounded position is integral, only that one rank is read.
    var fraction = fma(
        plan.q, Float64(n - 1), -Float64(lo)
    ) if lo != hi else Float64(0)
    if plan.method == "nearest":
        lo = min(Int(floor(position + 0.5)), n - 1)
        hi = lo
    elif plan.method == "lower":
        hi = lo
    elif plan.method == "higher":
        lo = hi
    return (lo, hi, fraction)


def _select_quantiles(
    frame: DataFrame,
    plans: List[QuantilePlan],
    group: List[Int],
    scope: Scope,
    zero_copy: Bool,
    mut times: HandoffTimings,
    mut outputs: Dict[String, Series],
) raises:
    ref plan = plans[group[0]]
    var source = frame.column(plan.name)
    if plan.method == "digest":
        _select_digest(source, plans, group, scope, times, outputs)
        return
    var n = len(source) - source.null_count()
    if not n:
        var dtype = (
            plan.dtype if plan.dtype
            in [DataType.FLOAT16, DataType.FLOAT32] else DataType.FLOAT64
        )
        for i in group:
            ref name = plans[i].output
            outputs[name] = Series.full_null(name, dtype, 1)
        return
    var started = Int(perf_counter_ns())
    _ = scope.context()
    times.context_ns += Int(perf_counter_ns()) - started
    # Select the shorter end covering all requested ranks, nulls last.
    var lo = n
    var hi = 0
    var index = Dict[Int, Int]()
    var ranks = List[Int]()
    for i in group:
        var interval = _ranks(plans[i], n)
        lo = min(lo, interval[0])
        hi = max(hi, interval[1])
        for rank in range(interval[0], interval[1] + 1):
            if rank not in index:
                index[rank] = len(ranks)
                ranks.append(rank)
    var descending = n - lo < hi + 1
    if descending:
        for i in range(len(ranks)):
            ranks[i] = n - 1 - ranks[i]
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
        scope, frame, sort, limit, zero_copy, times, ranks=ranks
    )
    started = Int(perf_counter_ns())
    var values = List[Float64](capacity=len(ids))
    for ticket in ids:
        var row = Int(ticket)
        if row >= len(source):
            raise Error("Invalid Metal quantile row ticket")
        var one = source.slice(row, 1).cast(DataType.FLOAT64)
        if one.null_count():
            raise Error("Metal quantile selected a null")
        values.append(one.float64().value(0))
    for i in group:
        ref field = plans[i]
        var interval = _ranks(field, n)
        var pair = List[Float64]()
        for rank in range(interval[0], interval[1] + 1):
            pair.append(values[index[rank]])
        var answer = quantile_of(pair^, interval[2], field.method).value()
        outputs[field.output] = quantile_output(
            Series(field.output, Column[Float64]([answer])), field.dtype
        )
    times.finish_ns += Int(perf_counter_ns()) - started


def _select_digest(
    source: Series,
    plans: List[QuantilePlan],
    group: List[Int],
    scope: Scope,
    mut times: HandoffTimings,
    mut outputs: Dict[String, Series],
) raises:
    var n = len(source) - source.null_count()
    if not n:
        for i in group:
            ref name = plans[i].output
            outputs[name] = Series.full_null(name, DataType.INT32, 1)
        return
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    times.context_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var reservation = _NativeReservation(
        scope, 16 * n, owned=8 * n, staging=8 * n
    )
    # The CPU sketch flushes once per _BUFFER valid rows, even across chunks.
    var compact = List[Int32](capacity=n)
    for part in source.chunks():
        ref col = part._data[Column[Int32]]
        for row in range(len(part)):
            if col._valid(row):
                compact.append(col._get(row))
    if len(compact) != n:
        raise Error("Invalid digest null count")
    var ordered = List[Int32](length=n, fill=0)
    var data = ctx.enqueue_create_buffer[DType.int32](n)
    var sorted_values = ctx.enqueue_create_buffer[DType.int32](n)
    try:
        ctx.enqueue_copy(data, compact.unsafe_ptr())
        scope.record_upload(4 * n)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[sort_digest_buffers](
            data,
            UInt32(n),
            sorted_values,
            grid_dim=(n + _BUFFER - 1) // _BUFFER,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, sorted_values, ordered.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (reservation^, compact^, ordered^, data^, sorted_values^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var sketch = TDigest()
    for start in range(0, n, _BUFFER):
        var end = min(n, start + _BUFFER)
        sketch.low = min(sketch.low, Float64(ordered[start]))
        sketch.high = max(sketch.high, Float64(ordered[end - 1]))
        for j in range(start, end):
            sketch.buffer.append(Float64(ordered[j]))
        # The batch is sorted on device. Use the CPU's Float64 compression
        # and interpolation rules, bypassing only its sort.
        var means = sketch.means.copy()
        var weights = sketch.weights.copy()
        sketch._fold(means, weights)
    for i in group:
        ref field = plans[i]
        var answer = Int32(round(sketch.quantile(field.q)))
        outputs[field.output] = Series(field.output, Column[Int32]([answer]))
    _ = (reservation^, compact^, ordered^, data^, sorted_values^)
    times.finish_ns += Int(perf_counter_ns()) - started
