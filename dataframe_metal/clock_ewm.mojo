"""Single unpartitioned Float32 EWM with bounded serial device work."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, EWM_BY
from dataframe.time.windows import ewm_half_life
from std.math import exp, log
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.clock_ewm import clock_rows
from .general_sort_plan import GeneralSort, plan_general_sort
from .general_sort_reduce import _sorted_rows
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ClockPlan(Copyable, Movable):
    var source: String
    var output: String
    var index: String
    var span: Float32
    var summed: Bool
    var order: Optional[GeneralSort]


def plan_clock_ewm(region: LazyFrame) raises -> Optional[ClockPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return None
    ref expression = nodes[1].exprs[0]
    ref tree = expression._nodes
    if (
        len(tree) != 3
        or tree[0].op != COL
        or tree[1].op != COL
        or tree[2].op != EWM_BY
        or tree[2].left != 0
        or tree[2].right != 1
        or tree[2].text2 not in ["mean", "sum"]
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref name = tree[0].text
    ref index = tree[1].text
    if (
        frame.height() > 16384
        or name not in frame.columns()
        or index not in frame.columns()
    ):
        return None
    var source = frame.column(name)
    var dates = frame.column(index)
    if (
        source.dtype() != DataType.FLOAT32
        or not _native_input[DType.float32](source)
        or not (dates.dtype().is_date() or dates.dtype().is_datetime())
        or not _native_input[DType.int64](dates)
    ):
        return None
    # Use physical ticks for elapsed time, including for zoned instants.
    # Missing values can skip any number of rows. Bound even the largest
    # possible gap before subtracting two signed Int64 ticks.
    var first = Int64.max
    var last = Int64.min
    var previous = Int64.min
    var ordered = True
    for chunk in dates.chunks():
        if not len(chunk):
            continue
        ref stamps = chunk._data[Column[Int64]]
        for i in range(len(stamps)):
            if not stamps._valid(i):
                continue
            var stamp = stamps._get(i)
            if stamp < previous:
                ordered = False
            previous = stamp
            first = min(first, stamp)
            last = max(last, stamp)
    if Int128(last) - Int128(first) > Int128(Int64.max):
        return None
    var order = Optional[GeneralSort]()
    if not ordered:
        order = plan_general_sort(
            frame.lazy().sort(
                [index.copy()], nulls_last=True, maintain_order=True
            )
        )
        if not order:
            return None
    try:
        var span = ewm_half_life(tree[2].text, dates.dtype())
        return ClockPlan(
            name.copy(),
            expression._name.copy(),
            index.copy(),
            Float32(span),
            tree[2].text2 == "sum",
            order^,
        )
    except:
        return None


def _weighted(
    scope: Scope,
    source: Series,
    dates: Series,
    order: List[UInt32],
    plan: ClockPlan,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var n = len(source)
    # Input and output buffers, decay ratios and host validity.
    var staging = n * 23
    if source.is_chunked():
        staging += n * 4 + (n + 7) // 8
    if dates.is_chunked():
        staging += n * 8 + (n + 7) // 8
    staging += 4 * len(order)
    var reservation = _NativeReservation(
        scope, staging + n * 14, owned=n * 14, staging=staging
    )
    var flat = source.rechunk()
    ref column = flat._data[Column[Float32]]
    var values = List[Float32](length=n, fill=0)
    var valid = List[UInt8](length=n, fill=0)
    var clock = dates.rechunk()
    ref stamps = clock._data[Column[Int64]]
    var ratios = List[Float64](length=n, fill=1)
    var dp = ratios.unsafe_ptr()
    var last = Int64(0)
    var started_rows = False
    for i in range(n):
        var row = Int(order[i]) if order else i
        if row >= n:
            raise Error("Metal EWM sort ticket out of range")
        if column._valid(row) and stamps._valid(row):
            var stamp = stamps._get(row)
            dp[unsafe_offset=i] = (Float32(stamp - last) / plan.span).cast[
                DType.float64
            ]() if started_rows else Float64(0)
            last = stamp
            started_rows = True
            values[i] = column._get(row)
            valid[i] = 1
    # Match window_ewm vector and tail rounding before device execution.
    var scale = -log(Float64(2))
    var k = 0
    while k + 8 <= n:
        dp.unsafe_store(k, exp(dp.unsafe_load[width=8](k) * scale))
        k += 8
    while k < n:
        dp[unsafe_offset=k] = exp(dp[unsafe_offset=k] * scale)
        k += 1
    var decay = List[Float32](length=n, fill=0)
    for i in range(n):
        decay[i] = Float32(ratios[i])
    var result = List[Float32](length=n, fill=0)
    var mask = List[UInt8](length=n, fill=0)
    var ctx = scope.context()
    var x = ctx.enqueue_create_buffer[DType.float32](n)
    var factors = ctx.enqueue_create_buffer[DType.float32](n)
    var bits = ctx.enqueue_create_buffer[DType.uint8](n)
    var out = ctx.enqueue_create_buffer[DType.float32](n)
    var ok = ctx.enqueue_create_buffer[DType.uint8](n)
    try:
        scope.enqueue_upload(ctx, x, values.unsafe_ptr())
        scope.enqueue_upload(ctx, factors, decay.unsafe_ptr())
        scope.enqueue_upload(ctx, bits, valid.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[clock_rows](
            x,
            bits,
            out,
            ok,
            UInt32(n),
            factors,
            UInt32(plan.summed),
            grid_dim=1,
            block_dim=1,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, out, result.unsafe_ptr())
        scope.enqueue_download(ctx, ok, mask.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            decay^,
            factors^,
            values^,
            valid^,
            result^,
            mask^,
            x^,
            bits^,
            out^,
            ok^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var live = List[Bool](length=n, fill=False)
    if order:
        # Reuse the upload buffer now that the queue has synchronized.
        for i in range(n):
            var row = Int(order[i])
            values[row] = result[i]
            live[row] = mask[i] != 0
        swap(result, values)
    else:
        for i in range(n):
            live[i] = mask[i] != 0
    var series = Series(plan.output, Column[Float32](result^, live))
    _ = (
        decay^,
        factors^,
        values^,
        valid^,
        mask^,
        x^,
        bits^,
        out^,
        ok^,
        reservation^,
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return series^


def execute_clock_ewm(
    region: LazyFrame, plan: ClockPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal clock_ewm requires an Apple compilation target")
    else:
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        var times = HandoffTimings()
        if not len(source):
            var dtype = DataType.FLOAT32
            return (
                DataFrame([Series.full_null(plan.output, dtype, 0)]),
                times^,
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var order = List[UInt32]()
        if plan.order:
            ref sort = plan.order.value()
            if sort.compact:
                order = _sorted_rows[DType.uint32](
                    scope, frame, sort, len(source), False, times
                )
            else:
                order = _sorted_rows[DType.uint64](
                    scope, frame, sort, len(source), False, times
                )
            if len(order) != len(source):
                raise Error("Incomplete Metal EWM clock order")
        var result = _weighted(
            scope, source, frame.column(plan.index), order, plan, times
        )
        scope.mark_success()
        return (DataFrame([result^]), times^)
