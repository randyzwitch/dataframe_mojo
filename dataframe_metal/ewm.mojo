"""Single unpartitioned Float32 EWM with bounded serial device work."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, EWM, EWM_ADJUST, EWM_BIAS, EWM_IGNORE_NULLS
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.ewm import weighted_rows
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct EwmPlan(Copyable, Movable):
    var source: String
    var output: String
    var alpha: Float32
    var kind: String
    var bias: Bool
    var adjust: Bool
    var ignore: Bool
    var needed: Int


def plan_ewm(region: LazyFrame) raises -> Optional[EwmPlan]:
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
        len(tree) != 2
        or tree[0].op != COL
        or tree[1].op != EWM
        or tree[1].integer < 0
        or tree[1].text2 != ""
        or tree[1].left != 0
        or tree[1].right >= 0
        or tree[1].text not in ["mean", "sum", "var", "std"]
        or not (tree[1].floating > 0 and tree[1].floating <= 1)
        or Float32(tree[1].floating) < Float32(1.17549435e-38)
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref name = tree[0].text
    if frame.height() > 16384 or name not in frame.columns():
        return None
    var source = frame.column(name)
    if source.dtype() != DataType.FLOAT32 or not _native_input[DType.float32](
        source
    ):
        return None
    ref node = tree[1]
    return EwmPlan(
        name.copy(),
        expression._name.copy(),
        Float32(node.floating),
        node.text.copy(),
        (node.min_count & EWM_BIAS) != 0,
        (node.min_count & EWM_ADJUST) != 0,
        (node.min_count & EWM_IGNORE_NULLS) != 0,
        min(max(Int(node.integer), 1), frame.height() + 1),
    )


def _weighted(
    scope: Scope, source: Series, plan: EwmPlan, mut times: HandoffTimings
) raises -> Series:
    var started = Int(perf_counter_ns())
    var n = len(source)
    var staging = n * 10
    if source.is_chunked():
        staging += n * 4 + (n + 7) // 8
    var reservation = _NativeReservation(
        scope, staging + n * 10, owned=n * 10, staging=staging
    )
    var flat = source.rechunk()
    ref column = flat._data[Column[Float32]]
    var values = List[Float32](length=n, fill=0)
    var valid = List[UInt8](length=n, fill=0)
    for i in range(n):
        if column._valid(i):
            values[i] = column._get(i)
            valid[i] = 1
    var result = List[Float32](length=n, fill=0)
    var mask = List[UInt8](length=n, fill=0)
    var ctx = scope.context()
    var x = ctx.enqueue_create_buffer[DType.float32](n)
    var bits = ctx.enqueue_create_buffer[DType.uint8](n)
    var out = ctx.enqueue_create_buffer[DType.float32](n)
    var ok = ctx.enqueue_create_buffer[DType.uint8](n)
    try:
        scope.enqueue_upload(ctx, x, values.unsafe_ptr())
        scope.enqueue_upload(ctx, bits, valid.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[weighted_rows](
            x,
            bits,
            out,
            ok,
            UInt32(n),
            plan.alpha,
            UInt32(plan.needed),
            UInt32(plan.kind == "sum"),
            UInt32(plan.kind == "var" or plan.kind == "std"),
            UInt32(plan.kind == "std"),
            UInt32(plan.bias),
            UInt32(plan.adjust),
            UInt32(plan.ignore),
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
    for i in range(n):
        live[i] = mask[i] != 0
    var series = Series(plan.output, Column[Float32](result^, live))
    _ = (values^, valid^, mask^, x^, bits^, out^, ok^, reservation^)
    times.finish_ns += Int(perf_counter_ns()) - started
    return series^


def execute_ewm(
    region: LazyFrame, plan: EwmPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal ewm requires an Apple compilation target")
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
        var result = _weighted(scope, source, plan, times)
        scope.mark_success()
        return (DataFrame([result^]), times^)
